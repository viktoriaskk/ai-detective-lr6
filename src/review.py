"""Командное подтверждение и индивидуальные отметки для версий досье."""
import json
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

from .case import ROOT, schedule

REVIEW = ROOT / "team" / "reviews"


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix("." + uuid4().hex + ".tmp")
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(path)


def key(qid, variant):
    return f"{qid}/{variant}"


def sign(case, name, selected, root=REVIEW):
    name = " ".join(name.split())
    allowed = {key(*pair) for pair in schedule(case)}
    if not name or not selected or not set(selected) <= allowed:
        raise ValueError("Нужно имя участника и применимые варианты")
    # Independent append-only files allow team members to review at different times.
    atomic_json(Path(root) / f"{uuid4().hex}.json", {
        "dataset": case.signature, "reviewer": name, "approved": sorted(selected),
        "time": datetime.now(timezone.utc).isoformat()
    })


def reviewers(case, qid, variant, root=REVIEW):
    checklist = {key(q, "base") for q in case.questions}
    checklist.add(key(qid, variant))
    by_name = {}
    for path in Path(root).glob("*.json"):
        entry = json.loads(path.read_text(encoding="utf-8"))
        if entry.get("kind") == "team_confirmation":
            continue
        if entry["dataset"] == case.signature:
            by_name.setdefault(entry["reviewer"].casefold(), set()).update(entry["approved"])
    return sorted(name for name, approved in by_name.items() if checklist <= approved)


def approval(case, qid, variant, root=REVIEW):
    if (qid, variant) not in schedule(case):
        return None
    record = Path(root) / "team-confirmation.json"
    if record.is_file():
        team = json.loads(record.read_text(encoding="utf-8"))
        if (team.get("kind") == "team_confirmation" and team.get("dataset") == case.signature
                and team.get("scope") == "all_scheduled_conditions"):
            return {"team_confirmation": team, "reviewers": []}
    individual = reviewers(case, qid, variant, root)
    return {"reviewers": individual} if len(individual) >= 3 else None
