import re
from rank_bm25 import BM25Okapi


def tokenize(text):
    return re.findall(r"[а-яa-z0-9]+", text.casefold().replace("ё", "е"))


def retrieve(question, claims):
    ordered = sorted(claims, key=lambda c: c.claim_id)
    if not ordered:
        return []
    index = BM25Okapi([tokenize(c.text) for c in ordered])
    scores = index.get_scores(tokenize(question))
    ranked = sorted(zip(scores, ordered), key=lambda item: (-item[0], item[1].claim_id))
    return [c for _, c in ranked[:15]]
