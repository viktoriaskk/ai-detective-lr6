from dataclasses import dataclass
from .padic import branches
from .retrieval import retrieve


@dataclass
class Context:
    text: str
    ids: list


def claim_line(c):
    path = ",".join(map(str, c.path))
    return (f"[{c.claim_id}] {c.text} | {c.document_id} | {c.source} | {c.status} | "
            f"путь [{path}] | время {c.event_time or 'не уточнено'}")


def build(mode, question, scenario):
    if mode == "A":
        parts, ids = [], []
        for doc in scenario.docs:
            body = doc.text
            for c in scenario.claims:
                if c.document_id == doc.document_id:
                    body = body.replace(c.evidence, f"[{c.claim_id}] {c.evidence}", 1)
                    ids.append(c.claim_id)
            parts.append(f"{doc.document_id} · {doc.title} · {doc.author} · {doc.created_at}\n{body}")
        return Context("\n\n".join(parts), ids)
    hits = retrieve(question, scenario.claims)
    if mode == "B":
        return Context("\n".join(map(claim_line, hits)), [c.claim_id for c in hits])
    if mode == "C":
        groups = branches(hits)
        blocks = [f"ВЕТВЬ [{','.join(map(str, path))}]\n" + "\n".join(map(claim_line, group))
                  for path, group in groups]
        return Context("\n\n".join(blocks), [c.claim_id for _, group in groups for c in group])
    raise ValueError("Режим должен быть A, B или C")
