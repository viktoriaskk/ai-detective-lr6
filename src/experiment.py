import argparse
import json
import platform
import sys
import time
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path
from uuid import uuid4

from . import llm
from .case import ROOT, VARIANTS, digest, load_case, prepare, schedule, word_count
from .context_builder import build
from .review import REVIEW, atomic_json, key, reviewers, sign
from .schemas import parse_answer

RESULTS = ROOT / "results"
PROMPT = ROOT / "prompts" / "system.txt"


def config(case, model_hash):
    from .schemas import Answer
    return {
        "dataset": case.signature, "model": llm.MODEL, "model_digest": model_hash,
        "options": llm.OPTIONS, "system": PROMPT.read_text(encoding="utf-8").strip(),
        "schema": Answer.model_json_schema(), "shuffle_seed": 42, "python": platform.python_version(),
        "packages": {name: version(name) for name in ("rank-bm25", "pydantic", "numpy")},
        "code_hash": digest({f.name: f.read_text(encoding="utf-8") for f in sorted((ROOT / "src").glob("*.py"))})
    }


def snapshot(state):
    return {"documents": [d.model_dump() for d in state.docs], "claims": [c.model_dump() for c in state.claims]}


def save_snapshot(folder, state):
    data = snapshot(state)
    name = digest(data) + ".json"
    path = folder / "snapshots" / name
    if not path.exists():
        atomic_json(path, data)
    return "snapshots/" + name


def records(folder):
    return [json.loads(p.read_text(encoding="utf-8")) for p in sorted((folder / "attempts").glob("*.json"))]


def run_one(case, qid, variant, mode, *, output=RESULTS, review_root=REVIEW):
    checked = reviewers(case, qid, variant, review_root)
    if len(checked) < 3:
        raise ValueError("Сначала все три участника проверяют базовые эталоны и выбранный вариант.")
    q = case.questions[qid]
    state = prepare(case, qid, variant)
    ctx = build(mode, q.question, state)
    cfg = config(case, llm.model_digest())
    folder = Path(output) / digest(cfg)[:20]
    slot = (qid, variant, mode)
    for row in sorted(records(folder), key=lambda r: (r["at"], r["id"])):
        if tuple(row["slot"]) == slot and row["valid"]:
            return row, folder
    atomic_json(folder / "config.json", cfg)
    request = llm.payload(cfg["system"], q, ctx)
    row = {
        "id": uuid4().hex, "at": datetime.now(timezone.utc).isoformat(), "slot": slot,
        "reviewers": checked, "question": q.question, "change": state.change,
        "original": save_snapshot(folder, prepare(case, qid, "base")), "modified": save_snapshot(folder, state),
        "document_order": [d.document_id for d in state.docs], "context_ids": ctx.ids, "request": request,
        "expected": state.status, "gold_e": state.evidence, "gold_c": state.counter,
        "valid": False, "raw_response": None, "answer": None, "error": None,
        "input_tokens": None, "output_tokens": None,
    }
    start = time.perf_counter()
    try:
        result = llm.call_api("/api/chat", request)
        row["raw_response"] = result
        row["input_tokens"], row["output_tokens"] = result.get("prompt_eval_count"), result.get("eval_count")
        if not result.get("done") or result.get("done_reason") == "length":
            raise ValueError("Генерация не завершена полностью")
        if (row["input_tokens"] or 0) >= llm.OPTIONS["num_ctx"] - llm.OPTIONS["num_predict"]:
            raise ValueError("Контекст приблизился к лимиту, проверьте полноту входа")
        answer = parse_answer(result["message"]["content"], qid, ctx.ids)
        row.update(valid=True, answer=answer.model_dump())
    except (ValueError, KeyError, TypeError, llm.Unavailable) as exc:
        row["error"] = str(exc)
        row["unavailable"] = isinstance(exc, llm.Unavailable)
    row["seconds"] = round(time.perf_counter() - start, 4)
    atomic_json(folder / "attempts" / (row["id"] + ".json"), row)
    return row, folder


def main():
    parser = argparse.ArgumentParser(description="Стенд ЛР6")
    actions = parser.add_subparsers(dest="action", required=True)
    actions.add_parser("check")
    preview = actions.add_parser("preview")
    preview.add_argument("qid")
    preview.add_argument("variant", choices=VARIANTS)
    approve = actions.add_parser("approve")
    approve.add_argument("--name", required=True)
    approve.add_argument("--only", nargs="+", help="Например Q03/remove Q05/add. По умолчанию весь план.")
    run = actions.add_parser("run")
    run.add_argument("--qid")
    run.add_argument("--variant", choices=VARIANTS)
    run.add_argument("--mode", choices=("A", "B", "C"))
    args = parser.parse_args()
    case = load_case()
    plan = schedule(case)
    if args.action == "check":
        print(f"{len(case.docs)} документов, {word_count(case.docs)} слов, {len(case.claims)} утверждений, "
              f"{len(case.questions)} вопросов, {len(plan)*3} запросов по полному плану.\nSHA-256 {case.signature}")
    elif args.action == "preview":
        q = case.questions[args.qid]
        s = prepare(case, args.qid, args.variant)
        print(q.question, s.status, s.evidence, s.counter, sep="\n")
        print("Изменение:", s.change, "Порядок:", [d.document_id for d in s.docs])
        print(build("A", q.question, s).text)
    elif args.action == "approve":
        selected = args.only or [key(*pair) for pair in plan]
        print("Отметка участника:", args.name, "\nВерсия данных:", case.signature, "\nПроверенные варианты:", *selected)
        if input("После личной сверки введите ПРОВЕРЕНО: ").strip() == "ПРОВЕРЕНО":
            sign(case, args.name, selected)
            print("Личная отметка сохранена.")
    else:
        todo = [(q, v) for q, v in plan if (not args.qid or args.qid == q)
                and (not args.variant or args.variant == v)]
        if not todo:
            parser.error("В плане нет такой пары вопроса и варианта")
        missing, failed = [], 0
        for qid, variant in todo:
            if len(reviewers(case, qid, variant)) < 3:
                missing.append(key(qid, variant))
                continue
            for mode in ([args.mode] if args.mode else "ABC"):
                row, folder = run_one(case, qid, variant, mode)
                print(qid, variant, mode, "OK" if row["valid"] else row["error"], folder, flush=True)
                failed += not row["valid"]
                if row.get("unavailable"):
                    return 2
        if missing:
            print("Ожидают сверки:", ", ".join(missing))
        return 2 if failed or missing else 0
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (ValueError, KeyError, llm.Unavailable) as error:
        sys.exit(str(error))
