import itertools
import json
from unittest.mock import patch
from urllib.error import URLError

import pytest
from streamlit.testing.v1 import AppTest

from src import llm
from src.case import FILES, ROOT, load_case, prepare, schedule
from src.context_builder import build
from src.evaluation import summary, stability, compare_bc, first_results
from src.experiment import run_one, records
from src.padic import branches, code, distance
from src.retrieval import retrieve
from src.review import approval, sign
from src.schemas import parse_answer


@pytest.fixture(scope="module")
def case():
    return load_case()


@pytest.fixture
def dummy():
    # Synthetic contract fixture; never a model result.
    return dict(question_id="Q01", status="entailed", answer="Тест", evidence_ids=["C01"],
                counterevidence_ids=[], confidence=0.8, explanation="Служебная проверка контракта")


@pytest.mark.parametrize("right,want", [((0, 0, 0), 0), ((1, 0, 0), 1),
                                       ((0, 2, 0), 1/3), ((0, 0, 2), 1/9)])
def test_distance_levels(right, want):
    assert distance((0, 0, 0), right) == want


def test_encoding_and_ultrametric():
    paths = list(itertools.product(range(3), repeat=3))
    assert {code(p) for p in paths} == set(range(27))
    assert code((2, 1, 0)) == 5
    assert code((0, 0, 1)) == 9
    for a, b, c in itertools.product(paths, repeat=3):
        assert distance(a, c) <= max(distance(a, b), distance(b, c))


def test_negative_control_padic():
    # Intentionally faulty positional order, used only as a negative control.
    p, q = (0, 0, 1), (0, 0, 0)
    wrong_code = lambda digits: 9 * digits[0] + 3 * digits[1] + digits[2]
    assert wrong_code(p) != code(p)
    assert abs(code(p) - code(q)) != distance(p, q)


def test_invalid_json():
    with pytest.raises(ValueError):
        parse_answer("no JSON", "Q01", ["C01"])


@pytest.mark.parametrize("changes", [
    {"evidence_ids": ["C99"]}, {"status": "both"}, {"question_id": "Q02"},
    {"status": "insufficient", "evidence_ids": [], "answer": "Это сделал наборщик"},
    {"confidence": 1.1}, {"confidence": True}, {"evidence_ids": ["C01", "C01"]},
])
def test_bad_answer(dummy, changes):
    with pytest.raises(ValueError):
        parse_answer(json.dumps(dummy | changes), "Q01", ["C01"])


def test_unavailable_offline():
    with patch("src.llm.urlopen", side_effect=URLError("offline")), pytest.raises(llm.Unavailable):
        llm.call_api("/api/chat", {})


def test_data_and_every_context(case):
    assert len(schedule(case)) == 40
    assert len(case.docs) == 10 and len(case.claims) == 36
    for qid, v in schedule(case):
        q, s = case.questions[qid], prepare(case, qid, v)
        a, b, c = [build(mode, q.question, s) for mode in "ABC"]
        assert len(b.ids) == 15 and set(b.ids) == set(c.ids)
        assert len(a.ids) == len(s.claims)
        assert all(a.text.count(f"[{cid}]") == 1 for cid in a.ids)
        assert {line for line in b.text.splitlines()} == {line for line in c.text.splitlines() if line.startswith("[")}
        request = llm.payload("system", q, b)
        assert all(k not in request["messages"][1]["content"] for k in ("gold_", "review_note", "add_expected"))
    assert retrieve("заявка", []) == []
    assert len(retrieve("заявка", case.claims[:2])) == 2


def test_event_time_sort(case):
    c = case.claims[0]
    items = [c.model_copy(update={"claim_id": cid, "event_time": t})
             for cid, t in [("C01", None), ("C02", "2031-05-18T14:36"), ("C03", "2031-05-18T14:31")]]
    assert [x.claim_id for x in branches(items)[0][1]] == ["C03", "C02", "C01"]


def test_stress_one_factor(case):
    for qid, v in schedule(case):
        s = prepare(case, qid, v)
        if v == "shuffle":
            assert s.docs != case.docs
            assert set(d.document_id for d in s.docs) == set(d.document_id for d in case.docs)
            assert s.docs == prepare(case, qid, v).docs and s.claims == case.claims
        elif v == "remove":
            target = next(c for c in case.claims if c.claim_id == s.change)
            assert len(s.claims) == len(case.claims) - 1
            assert sum(a != b for a, b in zip(case.docs, s.docs)) == 1
            assert all(target.evidence not in d.text for d in s.docs)
            assert target.claim_id not in build("B", case.questions[qid].question, s).ids
            assert s.status == "insufficient"
        elif v == "add":
            assert s.docs[:-1] == case.docs and s.claims[:-1] == case.claims
            assert s.claims[-1].evidence in s.docs[-1].text


def test_input_validation():
    files = {f: (ROOT / "data" / f).read_bytes() for f in FILES}
    rows = files["claims.jsonl"].decode().splitlines()
    bad = json.loads(rows[0]) | {"evidence": "такой цитаты в документе нет"}
    files["claims.jsonl"] = ("\n".join([json.dumps(bad), *rows[1:]])).encode()
    with pytest.raises(ValueError, match="Цитата"):
        load_case(files)


def test_unreviewed_blocks_model(case, tmp_path):
    with patch("src.llm.model_digest") as model, pytest.raises(ValueError, match="участниками"):
        run_one(case, "Q01", "base", "A", output=tmp_path, review_root=tmp_path)
    model.assert_not_called()


def test_log_resume_score(case, dummy, tmp_path):
    reviews, output = tmp_path / "reviews", tmp_path / "output"
    # Synthetic signatures are isolated in pytest's temporary directory.
    for n in range(3):
        sign(case, f"test-{n}", {q + "/base" for q in case.questions} | {"Q01/shuffle"}, reviews)
    with pytest.raises(ValueError, match="участниками"):
        run_one(case, "Q01", "add", "B", output=output, review_root=reviews)
    malformed = {"done": True, "message": {"content": "not json"}}
    success = {"done": True, "prompt_eval_count": 123, "eval_count": 21, "message": {"content": json.dumps(dummy)}}
    with patch("src.llm.model_digest", return_value="test-digest"), patch("src.llm.call_api",
               side_effect=[malformed, success, success, success]) as mock:
        for mode, variant in [("B", "base"), ("B", "base"), ("B", "base"), ("C", "base"), ("B", "shuffle")]:
            row, folder = run_one(case, "Q01", variant, mode, output=output, review_root=reviews)
        assert mock.call_count == 4
    attempts = records(folder)
    assert len(attempts) == 4 and len(first_results(attempts)) == 3
    assert any(not r["valid"] and r["raw_response"] == malformed for r in attempts)
    assert (folder / row["modified"]).exists()
    score = summary(attempts).query("variant == 'base' and mode == 'B'").iloc[0]
    assert score.evidence_f1 == 1 and score.attempts == 2
    assert stability(attempts).iloc[0].transition_correct
    assert compare_bc(attempts).iloc[0].delta_accuracy == 0


def test_metrics_polarity_and_abstention(dummy):
    def row(q, gold, p, e, c):
        return {"slot": [q,"base","B"], "id": q, "at": "test", "expected": gold,
                "gold_e": e, "gold_c": c, "valid": True, "answer": p,
                "context_ids": ["C01","C02"], "input_tokens": 1, "output_tokens": 2, "seconds": .1, "error": None}
    good = dummy | {"status":"both", "counterevidence_ids":["C02"]}
    rows = [row("Q09","both",good,["C01"],["C02"]),row("Q11","insufficient",dummy,[],[])]
    m = summary(rows).iloc[0]
    assert m.status_accuracy_all == .5 and m.counterevidence_recall == 1
    assert m.evidence_precision == .5 and m.evidence_f1 == pytest.approx(2/3)
    assert m.confident_guess_rate == 1 and m.insufficient_recall == 0


def test_streamlit_without_model():
    app = AppTest.from_file(str(ROOT / "app.py"), default_timeout=20).run()
    assert not app.exception
    assert not app.button[0].disabled
    app.sidebar.selectbox[0].select("Q03").run()
    app.sidebar.radio[0].set_value("C").run()
    app.sidebar.selectbox[1].select("remove").run()
    assert not app.exception
    assert any("C03" in el.value for el in app.sidebar.caption)

    app.sidebar.selectbox[2].select("C05").run()
    assert not app.exception and app.button[0].disabled
    assert any("Свободный просмотр" in item.value for item in app.info)


def test_published_review_only_applies_to_its_dataset_and_plan(case, tmp_path):
    record = json.loads((ROOT / "team/reviews/team-confirmation.json").read_text(encoding="utf-8"))
    path = tmp_path / "team-confirmation.json"
    path.write_text(json.dumps(record), encoding="utf-8")
    assert approval(case, "Q03", "remove", tmp_path) == {"team_confirmation": record, "reviewers": []}
    assert approval(case, "Q01", "remove", tmp_path) is None
    path.write_text(json.dumps(record | {"dataset": "another-version"}), encoding="utf-8")
    assert approval(case, "Q03", "remove", tmp_path) is None
