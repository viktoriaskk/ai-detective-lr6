from pathlib import Path
import json
import streamlit as st

from src.case import FILES, load_case, prepare, without_claim, word_count
from src.context_builder import build
from src.evaluation import tables
from src.experiment import RESULTS, records, run_one
from src.llm import MODEL, Unavailable
from src.padic import branches, code
from src.review import approval

st.set_page_config(page_title="Бумажный прилив · AI-детектив", layout="wide")
st.title("Дело «Бумажный прилив»")
st.caption("ЛР6 · Ателье печати города Складня · 18 мая 2031 года")
uploads = st.sidebar.file_uploader("Загрузить комплект из четырёх JSONL", type="jsonl", accept_multiple_files=True,
                                   help=", ".join(FILES) + ". По умолчанию открыто досье проекта.")
try:
    case = load_case({f.name: f.getvalue() for f in uploads} if uploads else None)
except (ValueError, KeyError) as exc:
    st.error(str(exc))
    st.stop()

st.sidebar.write(f"{len(case.docs)} документов · {word_count(case.docs)} слов · {len(case.claims)} утверждений")
qid = st.sidebar.selectbox("Вопрос", list(case.questions), format_func=lambda k: f"{k} · {case.questions[k].question}")
q, stress = case.questions[qid], case.stress[qid]
mode = st.sidebar.radio("Режим", ("A", "B", "C"), horizontal=True)
names = {"base": "Исходное досье", "shuffle": "Перемешать документы (42)",
         "remove": "Удалить необходимую посылку", "add": "Добавить противоречие"}
variant = st.sidebar.selectbox("Версия досье", list(names), format_func=names.get)
manual = False
if variant == "remove":
    index = {c.claim_id: c for c in case.claims}
    ids = list(index)
    default = ids.index(stress.remove_id) if stress.remove_id else 0
    cid = st.sidebar.selectbox("Посылка для удаления", ids, index=default, key="remove_" + qid,
                               format_func=lambda k: f"{k} · {index[k].text}")
    manual = cid != stress.remove_id
    s = (without_claim(prepare(case, qid, "base"), cid) if manual else prepare(case, qid, variant))
    st.sidebar.caption(f"Из досье и индекса удалена {cid} · {index[cid].evidence}")
else:
    s = prepare(case, qid, variant)
if variant == "add":
    st.sidebar.caption(stress.extra_claim.claim_id + " · " + stress.extra_claim.text)
ctx = build(mode, q.question, s)
analyze, dossier, compare = st.tabs(["Исследование", "Источники и ветви", "Сохранённые результаты"])

with analyze:
    st.subheader(q.question)
    st.caption({"A": "Все документы с размеченными цитатами", "B": "15 утверждений BM25 по релевантности",
                "C": "Те же 15 утверждений по p-adic ветвям и времени"}[mode])
    review = approval(case, qid, variant)
    if manual:
        st.info("Свободный просмотр. Для этого удаления команда не задала эталон.")
    elif review is None:
        st.info("У выбранной версии досье нет подтверждения сверки.")
    else:
        st.caption("Эталон подтверждён командой.")
    if st.button("Получить и сохранить ответ", disabled=manual or review is None):
        try:
            with st.spinner(f"Ожидание {MODEL}"):
                row, folder = run_one(case, qid, variant, mode)
            st.session_state["last"] = (case.signature, (qid, variant, mode), row)
        except (ValueError, Unavailable, OSError) as exc:
            st.error(str(exc))
    last = st.session_state.get("last")
    if not manual and last and last[:2] == (case.signature, (qid, variant, mode)):
        row = last[2]
        if row["valid"]:
            a = row["answer"]
            left, right = st.columns(2)
            left.metric("Логический статус", a["status"])
            right.metric("Уверенность", f'{a["confidence"]:.0%}')
            if a["answer"]:
                st.write(a["answer"])
            st.write(a["explanation"])
            index = {c.claim_id: c for c in s.claims}
            for label, field in (("За тезис", "evidence_ids"), ("Против тезиса", "counterevidence_ids")):
                st.markdown(f"**{label}**")
                for cid in a[field]:
                    c = index[cid]
                    st.write(f"{cid} · {c.document_id} · {c.source} — {c.evidence}")
                if not a[field]:
                    st.caption("Пусто")
        else:
            st.error(row["error"])
    with st.expander("Контекст, который получит модель"):
        st.text(ctx.text)
    if not manual:
        with st.expander("Эталон и основания"):
            st.write(s.status, " · за:", ", ".join(s.evidence) or "∅", " · против:", ", ".join(s.counter) or "∅")
            if variant == "add":
                st.write(stress.note)
            elif variant == "remove":
                st.write(f"Для вывода не хватает посылки {stress.remove_id}.")
            else:
                st.write(q.gold_answer or q.review_note)

with dossier:
    doc = st.selectbox("Документ", s.docs, format_func=lambda d: f"{d.document_id} · {d.title}")
    st.caption(f"{doc.author} · {doc.created_at}")
    st.write(doc.text)
    st.subheader("Ветви утверждений в контексте")
    st.caption("Цифры пути задают тип источника, логический статус и период. Внутри ветви известное время идёт первым.")
    for path, group in branches([c for c in s.claims if c.claim_id in ctx.ids]):
        with st.expander(f"{list(path)} · код {code(path)} · утверждений {len(group)}"):
            for c in group:
                st.write(f"{c.claim_id} · {c.event_time or 'время не уточнено'} · {c.source} — {c.evidence}")

with compare:
    folders = sorted(p.parent for p in Path(RESULTS).glob("*/config.json") if
                     json.loads(p.read_text(encoding="utf-8"))["dataset"] == case.signature)
    if not folders:
        st.info("Здесь появятся ответы и метрики после первого запуска модели.")
    else:
        folder = st.selectbox("Серия эксперимента", folders, format_func=lambda p: p.name)
        rows = records(folder)
        if rows:
            data = tables(rows)
            st.write("Ответы, основания и стоимость вызовов")
            st.dataframe(data["answers"], hide_index=True)
            st.write("Метрики по режимам и вариантам")
            st.dataframe(data["metrics"], hide_index=True)
            for name, label in (("stability", "Устойчивость"), ("flat_vs_padic", "Сравнение B и C по вопросам")):
                if not data[name].empty:
                    st.write(label)
                    st.dataframe(data[name], hide_index=True)
            st.download_button("Скачать таблицу ответов", data["answers"].to_csv(index=False).encode("utf-8-sig"),
                               "answers.csv", "text/csv")
