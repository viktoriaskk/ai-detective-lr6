import hashlib
import json
import random
import re
from collections import Counter
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

from .schemas import Claim, Document, Question, Stress, check_sides

ROOT = Path(__file__).resolve().parents[1]
FILES = ("documents.jsonl", "claims.jsonl", "questions.jsonl", "stress.jsonl")
VARIANTS = ("base", "shuffle", "remove", "add")


def digest(value):
    encoded = json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(encoded.encode()).hexdigest()


def word_count(docs):
    return sum(len(re.findall(r"[^\W\d_]+(?:[-‑][^\W\d_]+)*", d.text)) for d in docs)


def keyed(rows, field):
    result = {getattr(row, field): row for row in rows}
    if len(result) != len(rows):
        raise ValueError(f"Повтор идентификатора {field}")
    return result


@dataclass
class Case:
    docs: list
    claims: list
    questions: dict
    stress: dict
    signature: str


@dataclass
class Scenario:
    docs: list
    claims: list
    status: str | None
    evidence: list
    counter: list
    change: str | None


def verify_fragment(c, doc):
    if c.document_id != doc.document_id or doc.text.count(c.evidence) != 1:
        raise ValueError(f"Цитата {c.claim_id} должна однозначно находиться в своём документе")
    if c.event_time:
        datetime.fromisoformat(c.event_time)


def load_case(files=None):
    if files is None:
        files = {f: (ROOT / "data" / f).read_bytes() for f in FILES}
    tables = []
    for f, schema in zip(FILES, (Document, Claim, Question, Stress)):
        if f not in files:
            raise ValueError(f"Не загружен {f}")
        tables.append([schema.model_validate_json(line) for line in files[f].splitlines() if line.strip()])
    docs, claims, questions, stress = tables
    di, ci = keyed(docs, "document_id"), keyed(claims, "claim_id")
    qi, si = keyed(questions, "question_id"), keyed(stress, "question_id")
    if not (8 <= len(docs) <= 10 and 5000 <= word_count(docs) <= 8000 and 30 <= len(claims) <= 40):
        raise ValueError("Нарушены требования к объёму досье")
    if len(qi) != 12 or set(qi) != set(si) or set(Counter(q.kind for q in questions).values()) != {2}:
        raise ValueError("Нужны 12 вопросов, по два каждого типа, и соответствующие варианты")
    for d in docs:
        datetime.fromisoformat(d.created_at)
    for c in claims:
        if c.document_id not in di:
            raise ValueError(f"Неизвестный документ для {c.claim_id}")
        verify_fragment(c, di[c.document_id])
    for q in questions:
        st = si[q.question_id]
        ev = q.gold_evidence_ids + q.gold_counterevidence_ids
        if not set(ev) <= ci.keys() or st.conflicts_with not in ci:
            raise ValueError("Неизвестная ссылка в эталоне")
        check_sides(q.gold_status, q.gold_evidence_ids, q.gold_counterevidence_ids)
        if (q.gold_answer is None) != (q.gold_status == "insufficient"):
            raise ValueError("Неподходящий текст эталонного ответа")
        xc = st.extra_claim
        if st.extra_document.document_id in di or xc.claim_id in ci:
            raise ValueError("Вариант использует занятый ID")
        verify_fragment(xc, st.extra_document)
        check_sides(st.add_expected, st.add_evidence_ids, st.add_counterevidence_ids)
        if not set(st.add_evidence_ids + st.add_counterevidence_ids) <= ci.keys() | {xc.claim_id}:
            raise ValueError("Неизвестная ссылка в эталоне добавления")
        need_remove = q.kind in {"multi-hop", "temporal"}
        if bool(st.remove_id) != need_remove or bool(st.remove_expected) != need_remove:
            raise ValueError("Проверьте применимость удаления посылки")
        if need_remove and st.remove_id not in ev:
            raise ValueError("Удаляемая посылка отсутствует в эталоне")
    return Case(docs, claims, qi, si, digest([[r.model_dump() for r in t] for t in tables]))


def prepare(case, qid, variant):
    if variant not in VARIANTS:
        raise ValueError("Неизвестный вариант")
    q, s = case.questions[qid], case.stress[qid]
    state = Scenario(list(case.docs), list(case.claims), q.gold_status,
                     q.gold_evidence_ids, q.gold_counterevidence_ids, None)
    if variant == "shuffle":
        random.Random(42).shuffle(state.docs)
    elif variant == "add":
        state.docs.append(s.extra_document)
        state.claims.append(s.extra_claim)
        state.status, state.evidence, state.counter = s.add_expected, s.add_evidence_ids, s.add_counterevidence_ids
        state.change = s.extra_claim.claim_id
    elif variant == "remove":
        if not s.remove_id:
            raise ValueError("Удаление применимо к multi-hop и временным вопросам")
        state = without_claim(state, s.remove_id)
        state.status = s.remove_expected
    return state


def without_claim(state, cid):
    removed = next(c for c in state.claims if c.claim_id == cid)
    docs = [
        d.model_copy(update={"text": d.text.replace(removed.evidence, "", 1)})
        if d.document_id == removed.document_id else d for d in state.docs
    ]
    return Scenario(docs, [c for c in state.claims if c.claim_id != cid], None, [], [], cid)


def schedule(case):
    return [(qid, v) for qid in case.questions for v in VARIANTS
            if v != "remove" or case.stress[qid].remove_id]
