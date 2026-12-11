"""Проверка воспроизводимости опубликованной таблицы на сырых вызовах модели."""
import json
import tarfile
from io import StringIO
from pathlib import Path

import pandas as pd
from pandas.testing import assert_frame_equal
from streamlit.testing.v1 import AppTest

from src.case import ROOT, load_case, schedule
from src.evaluation import tables


def test_published_results_match_raw_answers():
    case = load_case()
    plan = {(q, v, m) for q, v in schedule(case) for m in "ABC"}
    configs = [p for p in (ROOT / "experiments").glob("*/config.json")
               if json.loads(p.read_text(encoding="utf-8"))["dataset"] == case.signature]
    assert configs, "Нет опубликованной серии для текущего набора данных"
    for cfg in configs:
        folder = cfg.parent
        with tarfile.open(folder / "raw-run.tar.xz", "r:xz") as archive:
            members = archive.getmembers()
            entries = {item.name for item in members}
            rows = [json.load(archive.extractfile(item)) for item in members
                    if item.isfile() and Path(item.name).parent.name == "attempts"]
        assert len(rows) == len(plan)
        assert {tuple(row["slot"]) for row in rows} == plan
        messages = {m["attempt_id"]: m for m in
                    (json.loads(s) for s in (folder / "raw-messages.jsonl").read_text(encoding="utf-8").splitlines())}
        assert len(messages) == len(rows)
        for row in rows:
            assert f"{folder.name}/{row['original']}" in entries
            assert f"{folder.name}/{row['modified']}" in entries
            assert messages[row["id"]]["content"] == row["raw_response"]["message"]["content"]
        for name, actual in tables(rows).items():
            if actual.empty:
                continue
            # Round-trip both sides with the same CSV type inference.
            derived = pd.read_csv(StringIO(actual.to_csv(index=False)))
            published = pd.read_csv(folder / (name + ".csv"))
            assert_frame_equal(derived, published, rtol=1e-10, atol=1e-12)


def test_streamlit_displays_published_series():
    app = AppTest.from_file(str(ROOT / "app.py"), default_timeout=20).run()
    assert not app.exception
    results_tab = app.tabs[2]
    assert results_tab.selectbox[0].value.parent == ROOT / "experiments"
    assert len(results_tab.dataframe[0].value) == 120


def test_status_only_requires_recognizable_answer_to_same_question():
    from src.evaluation import status_only_tables

    record = {"id": "test", "at": "test", "slot": ["Q01", "base", "B"],
              "expected": "entailed", "valid": False}

    def evaluate(content):
        row = dict(record, raw_response={"message": {"content": content}})
        frame, pairs = status_only_tables([row])
        assert pairs.empty
        return frame.iloc[0]

    output = {"question_id": "Q01", "status": "entailed", "confidence": 0.9}
    label = evaluate(json.dumps(output))
    assert label.status_correct and not label.schema_valid and label.raw_confidence == 0.9
    for content in ("invalid JSON", json.dumps(output | {"question_id": "Q02"}),
                    json.dumps(output | {"status": "unknown"})):
        row = evaluate(content)
        assert not row.status_correct and pd.isna(row.raw_status)
