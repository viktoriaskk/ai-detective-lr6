"""Одна строка на вопрос, вариант и режим. Несостоявшийся запрос не становится ответом."""
import argparse
import json
from pathlib import Path
import pandas as pd

from .experiment import records


def ratio(a, b):
    return a / b if b else None


def jaccard(a, b):
    left, right = set(a), set(b)
    return len(left & right) / len(left | right) if left | right else 1.0


def first_results(rows):
    # First valid answer, or first failure if all attempts for a slot failed.
    selected = {}
    for r in sorted(rows, key=lambda x: (x["at"], x["id"])):
        key = tuple(r["slot"])
        if key not in selected or (r["valid"] and not selected[key]["valid"]):
            selected[key] = r
    return selected


def detail(rows):
    data = []
    for (qid, variant, mode), r in sorted(first_results(rows).items()):
        a = r["answer"] or {}
        gold_e, gold_c = set(r["gold_e"]), set(r["gold_c"])
        e, c = set(a.get("evidence_ids", [])), set(a.get("counterevidence_ids", []))
        ge = gold_e | gold_c
        item = dict(question_id=qid, variant=variant, mode=mode, valid=r["valid"],
                    expected=r["expected"], status=a.get("status"), answer=a.get("answer"),
                    confidence=a.get("confidence"), explanation=a.get("explanation"),
                    evidence_ids=" ".join(sorted(e)), counterevidence_ids=" ".join(sorted(c)),
                    gold_evidence_ids=" ".join(sorted(gold_e)), gold_counterevidence_ids=" ".join(sorted(gold_c)),
                    prompt_tokens=r["input_tokens"], output_tokens=r["output_tokens"], seconds=r["seconds"],
                    error=r["error"], correct=bool(r["valid"] and a["status"] == r["expected"]),
                    all_gold_visible=ge <= set(r["context_ids"]) if ge else None)
        if r["valid"]:
            item.update(tp=len(e & gold_e), pred_e=len(e), n_gold_e=len(gold_e),
                        tp_c=len(c & gold_c), n_gold_c=len(gold_c),
                        evidence_f1=ratio(2 * len(e & gold_e), len(e) + len(gold_e)))
        data.append(item)
    return pd.DataFrame(data)


def summary(rows):
    frame = detail(rows)
    out = []
    if frame.empty:
        return pd.DataFrame()
    for (variant, mode), part in frame.groupby(["variant", "mode"]):
        valid = part[part.valid]
        item = dict(variant=variant, mode=mode, attempted_slots=len(part), valid_answers=len(valid),
                    attempts=sum(1 for r in rows if tuple(r["slot"][1:]) == (variant, mode)),
                    status_accuracy_all=part.correct.mean(),
                    status_accuracy_valid=valid.correct.mean() if len(valid) else None)
        if len(valid):
            tp, p, g = (valid[k].sum() for k in ("tp", "pred_e", "n_gold_e"))
            item.update(evidence_precision=ratio(tp, p), evidence_recall=ratio(tp, g),
                        evidence_f1=ratio(2 * tp, p + g),
                        counterevidence_recall=ratio(valid.tp_c.sum(), valid.n_gold_c.sum()),
                        mean_input_tokens=valid.prompt_tokens.mean(), mean_output_tokens=valid.output_tokens.mean(),
                        mean_seconds=valid.seconds.mean(), mean_confidence=valid.confidence.mean(),
                        confidence_brier=((valid.confidence - valid.correct.astype(float)) ** 2).mean())
            for status in ("both", "insufficient"):
                truth, predicted = valid.expected == status, valid.status == status
                hits = (truth & predicted).sum()
                item[status + "_recall"] = ratio(hits, truth.sum())
                item[status + "_precision"] = ratio(hits, predicted.sum())
            missing = valid[valid.expected == "insufficient"]
            item["confident_guess_rate"] = ratio(((missing.status != "insufficient") &
                                                  (missing.confidence >= 0.8)).sum(), len(missing))
        out.append(item)
    return pd.DataFrame(out)


def stability(rows):
    selected, pairs = first_results(rows), []
    for (qid, variant, mode), r in sorted(selected.items()):
        if variant == "base":
            continue
        base = selected.get((qid, "base", mode))
        if not (base and base["valid"] and r["valid"]):
            continue
        a, b = base["answer"], r["answer"]
        pairs.append(dict(question_id=qid, variant=variant, mode=mode,
                          base_status=a["status"], new_status=b["status"], expected=r["expected"],
                          changed=a["status"] != b["status"], new_correct=b["status"] == r["expected"],
                          transition_correct=(a["status"], b["status"]) == (base["expected"], r["expected"]),
                          evidence_jaccard=jaccard(a["evidence_ids"], b["evidence_ids"]),
                          counter_jaccard=jaccard(a["counterevidence_ids"], b["counterevidence_ids"])))
    return pd.DataFrame(pairs)


def compare_bc(rows):
    selected, pairs = first_results(rows), []
    for (qid, variant, mode), b in sorted(selected.items()):
        c = selected.get((qid, variant, "C"))
        if mode != "B" or not (b["valid"] and c and c["valid"]):
            continue
        if set(b["context_ids"]) != set(c["context_ids"]):
            raise ValueError(f"Разные наборы BM25 для {qid}/{variant}")
        pb, pc = b["answer"]["status"], c["answer"]["status"]
        pairs.append(dict(question_id=qid, variant=variant, expected=b["expected"], status_B=pb, status_C=pc,
                          delta_accuracy=int(pc == b["expected"]) - int(pb == b["expected"]),
                          evidence_jaccard=jaccard(b["answer"]["evidence_ids"], c["answer"]["evidence_ids"])))
    return pd.DataFrame(pairs)


def status_only_tables(rows):
    """Отдельная оценка метки, в том числе у ответов с ошибкой в ссылках."""
    items = []
    statuses = {"entailed", "contradicted", "both", "insufficient"}
    for (qid, variant, mode), r in sorted(first_results(rows).items()):
        response = r.get("raw_response") or {}
        content = (response.get("message") or {}).get("content", "")
        try:
            obj = json.loads(content)
        except (ValueError, TypeError):
            obj = None
        status = None
        confidence = None
        if isinstance(obj, dict) and obj.get("question_id") == qid:
            value = obj.get("status")
            if isinstance(value, str) and value in statuses:
                status = value
                value = obj.get("confidence")
                if type(value) in (float, int) and 0 <= value <= 1:
                    confidence = value
        items.append(dict(question_id=qid, variant=variant, mode=mode, expected=r["expected"],
                          raw_status=status, raw_confidence=confidence,
                          schema_valid=r["valid"], status_correct=status == r["expected"]))
    frame = pd.DataFrame(items)
    pairs = []
    if not frame.empty:
        indexed = frame.set_index(["question_id", "variant", "mode"])
        for row in frame.itertuples():
            key = row.question_id, "base", row.mode
            if row.variant == "base" or key not in indexed.index or pd.isna(row.raw_status):
                continue
            base = indexed.loc[key]
            if pd.notna(base.raw_status):
                pairs.append(dict(question_id=row.question_id, mode=row.mode, variant=row.variant,
                                  base_status=base.raw_status, status=row.raw_status, expected=row.expected,
                                  changed=row.raw_status != base.raw_status, new_correct=row.status_correct,
                                  transition_correct=bool(row.status_correct and base.status_correct)))
    return frame, pd.DataFrame(pairs)


def raw_calibration(raw):
    """Compare confidence and accuracy on the same labels, before evidence validation."""
    if raw.empty:
        return pd.DataFrame()
    scored = raw.dropna(subset=["raw_status", "raw_confidence"]).copy()
    scored["squared_error"] = (scored.raw_confidence - scored.status_correct.astype(float)) ** 2
    return scored.groupby(["variant", "mode"], as_index=False).agg(
        n=("question_id", "size"), mean_confidence=("raw_confidence", "mean"),
        status_accuracy=("status_correct", "mean"), brier=("squared_error", "mean"))


def added_context(rows):
    """A claim added to the dossier may not reach the model after retrieval."""
    selected = first_results(rows)
    items = []
    for (qid, variant, mode), row in sorted(selected.items()):
        if variant != "add":
            continue
        base = selected.get((qid, "base", mode))
        visible = set(row["context_ids"])
        missing = (set(row["gold_e"]) | set(row["gold_c"])) - visible
        items.append(dict(question_id=qid, mode=mode, added_id=row["change"],
                          added_visible=row["change"] in visible,
                          same_request_as_base=(row["request"] == base["request"] if base else None),
                          missing_gold_ids=" ".join(sorted(missing))))
    return pd.DataFrame(items)


def tables(rows):
    raw, raw_pairs = status_only_tables(rows)
    pairs = stability(rows)
    aggregate = (pairs.groupby(["variant", "mode"], as_index=False).agg(
        n_pairs=("changed", "size"), status_changed_rate=("changed", "mean"),
        transition_accuracy=("transition_correct", "mean"), new_accuracy=("new_correct", "mean"),
        mean_evidence_jaccard=("evidence_jaccard", "mean"), mean_counter_jaccard=("counter_jaccard", "mean"))
        if not pairs.empty else pd.DataFrame())
    return {"answers": detail(rows), "metrics": summary(rows), "paired_stress": pairs,
            "stability": aggregate, "flat_vs_padic": compare_bc(rows),
            "status_only": raw, "status_transitions": raw_pairs,
            "raw_calibration": raw_calibration(raw), "added_context": added_context(rows)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Сводка по одной сохранённой серии")
    parser.add_argument("folder", type=Path)
    folder = parser.parse_args().folder
    attempts = records(folder)
    if not attempts:
        parser.exit(1, "В этой серии пока нет сохранённых вызовов.\n")
    for name, table in tables(attempts).items():
        if not table.empty:
            table.to_csv(folder / (name + ".csv"), index=False)
    print(summary(attempts).to_string(index=False))
