from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

Status = Literal["entailed", "contradicted", "both", "insufficient"]
Digit = Annotated[int, Field(ge=0, le=2)]
Path3 = tuple[Digit, Digit, Digit]


class Record(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)


class Document(Record):
    document_id: str = Field(pattern=r"^[DV]\d{2}$")
    title: str = Field(min_length=1)
    source_type: str
    created_at: str
    author: str
    text: str = Field(min_length=1)


class Claim(Record):
    claim_id: str = Field(pattern=r"^[CX]\d{2}$")
    text: str = Field(min_length=1)
    document_id: str
    evidence: str = Field(min_length=1)
    status: Literal["direct", "reported", "inferred", "disputed"]
    source: str
    path: Path3
    event_time: str | None


class Question(Record):
    question_id: str
    kind: Literal["direct", "multi-hop", "temporal", "rule-exception", "conflict", "insufficient"]
    question: str = Field(min_length=1)
    gold_status: Status
    gold_answer: str | None
    gold_evidence_ids: list[str]
    gold_counterevidence_ids: list[str]
    review_note: str


class Stress(Record):
    question_id: str
    remove_id: str | None
    remove_expected: Literal["insufficient"] | None
    conflicts_with: str
    extra_document: Document
    extra_claim: Claim
    add_expected: Status
    add_evidence_ids: list[str]
    add_counterevidence_ids: list[str]
    note: str


def check_sides(status, evidence, counter):
    expected = {"entailed": (True, False), "contradicted": (False, True),
                "both": (True, True), "insufficient": (False, False)}
    if (bool(evidence), bool(counter)) != expected[status]:
        raise ValueError(f"Списки оснований не соответствуют статусу {status}")
    if len(set(evidence)) != len(evidence) or len(set(counter)) != len(counter):
        raise ValueError("ID повторяется внутри одного списка")


class Answer(Record):
    question_id: str
    status: Status
    answer: str | None
    evidence_ids: list[str]
    counterevidence_ids: list[str]
    confidence: float = Field(ge=0, le=1, strict=True)
    explanation: str = Field(min_length=1)

    @model_validator(mode="after")
    def consistent_answer(self):
        check_sides(self.status, self.evidence_ids, self.counterevidence_ids)
        if self.status == "insufficient" and self.answer is not None:
            raise ValueError("При insufficient ответ должен быть null")
        if self.status != "insufficient" and not self.answer:
            raise ValueError("Для этого статуса нужен ответ")
        return self


def parse_answer(raw, qid, available_ids):
    result = Answer.model_validate_json(raw)
    if result.question_id != qid:
        raise ValueError("Модель ответила на другой вопрос")
    unknown = set(result.evidence_ids + result.counterevidence_ids) - set(available_ids)
    if unknown:
        raise ValueError(f"В контексте нет ID {sorted(unknown)}")
    return result
