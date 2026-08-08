from __future__ import annotations

import json
from datetime import date
from pathlib import Path
from typing import Any

from quote_verifier.adjudicator import (
    DEFAULT_OLLAMA_MODEL,
    DEFAULT_OLLAMA_NUM_PREDICT,
    AdjudicationResolution,
    OllamaSemanticAdjudicator,
)
from quote_verifier.models import (
    AdjudicationDecision,
    CandidateMatch,
    CustomerQuote,
    DistributorQuote,
    Money,
    QuoteLine,
)


class FakeOllamaClient:
    def __init__(self, payload: dict[str, Any] | str | Exception) -> None:
        self.payload = payload
        self.calls: list[dict[str, Any]] = []

    def chat(self, **kwargs: Any) -> dict[str, Any]:
        self.calls.append(kwargs)
        if isinstance(self.payload, Exception):
            raise self.payload
        if isinstance(self.payload, str):
            return {"message": {"content": self.payload}}
        return {"message": {"content": json.dumps(self.payload)}}


def money(value: str) -> Money:
    return Money(amount=value)


def source_line(line_id: str = "d-1", *, sku: str = "RS-A") -> QuoteLine:
    return QuoteLine(
        id=line_id,
        source_record_id=f"source-record:{line_id}",
        sku=sku,
        description="Rubrik Premium Support",
        quantity="1",
        reseller_unit_price=money("80.00"),
        reseller_extended_price=money("80.00"),
        service_start_date=date(2026, 1, 1),
        service_end_date=date(2026, 12, 31),
        serial_number="SN1",
    )


def customer_line(line_id: str = "c-1", *, sku: str = "RS-A") -> QuoteLine:
    return QuoteLine(
        id=line_id,
        source_record_id=f"customer-record:{line_id}",
        sku=sku,
        description="Rubrik Premium Support",
        quantity="1",
        unit_price=money("100.00"),
        extended_price=money("100.00"),
        service_start_date=date(2026, 1, 1),
        service_end_date=date(2026, 12, 31),
        serial_number="SN1",
    )


def distributor_quote(lines: list[QuoteLine]) -> DistributorQuote:
    return DistributorQuote(document_path=Path("source.xls"), quote_number="D-1", lines=lines)


def customer_quote(lines: list[QuoteLine]) -> CustomerQuote:
    return CustomerQuote(document_path=Path("customer.pdf"), quote_number="C-1", lines=lines)


def candidate(
    *,
    source_ids: list[str] | None = None,
    customer_ids: list[str] | None = None,
    contradictions: list[str] | None = None,
) -> CandidateMatch:
    return CandidateMatch(
        id="candidate-1",
        customer_line_ids=customer_ids or ["c-1"],
        distributor_line_ids=source_ids or ["d-1"],
        requires_llm=True,
        contradictions=contradictions or [],
        reasons=["ambiguous duplicate SKU occurrence"],
    )


def valid_payload(confidence: float = 0.92) -> dict[str, Any]:
    return {
        "decision": "MATCH",
        "source_line_ids": ["d-1"],
        "customer_line_ids": ["c-1"],
        "customer_group_ids": [],
        "confidence": confidence,
        "reasoning_summary": "SKU, quantity, serial SN1, and 2026-01-01 dates align.",
        "supporting_evidence_ids": ["d-1", "c-1"],
        "material_differences": [],
        "assumptions": [],
        "recommended_action": "ACCEPT_MAPPING",
    }


def bundle_payload() -> dict[str, Any]:
    return {
        "decision": "BUNDLE_MATCH",
        "source_line_ids": ["d-1", "d-2"],
        "customer_line_ids": ["c-1", "c-2"],
        "customer_group_ids": [],
        "confidence": 0.91,
        "reasoning_summary": "Each bundle component has matching SKU, quantity, serial, and dates.",
        "supporting_evidence_ids": ["d-1", "d-2", "c-1", "c-2"],
        "material_differences": [],
        "assumptions": [],
        "recommended_action": "ACCEPT_MAPPING",
    }


def test_valid_ollama_adjudication_may_resolve_and_uses_structured_format() -> None:
    client = FakeOllamaClient(valid_payload())
    adjudicator = OllamaSemanticAdjudicator(client=client)

    outcome = adjudicator.adjudicate_candidate(
        candidate=candidate(),
        distributor_quote=distributor_quote([source_line()]),
        customer_quote=customer_quote([customer_line()]),
    )

    assert outcome.valid is True
    assert outcome.available is True
    assert outcome.resolution is AdjudicationResolution.MAY_RESOLVE
    assert outcome.effective_decision is AdjudicationDecision.MATCH
    assert outcome.model == DEFAULT_OLLAMA_MODEL
    assert client.calls[0]["options"] == {
        "temperature": 0,
        "num_predict": DEFAULT_OLLAMA_NUM_PREDICT,
    }
    assert client.calls[0]["think"] is False
    assert "properties" in client.calls[0]["format"]
    assert "source.xls" not in client.calls[0]["messages"][1]["content"]
    assert "/no_think" in client.calls[0]["messages"][1]["content"]


def test_ollama_model_can_be_overridden(monkeypatch: Any) -> None:
    monkeypatch.setenv("OLLAMA_MODEL", "test-model:latest")
    client = FakeOllamaClient(valid_payload())

    outcome = OllamaSemanticAdjudicator(client=client).adjudicate_candidate(
        candidate=candidate(),
        distributor_quote=distributor_quote([source_line()]),
        customer_quote=customer_quote([customer_line()]),
    )

    assert outcome.model == "test-model:latest"
    assert client.calls[0]["model"] == "test-model:latest"


def test_ollama_generation_limit_can_be_overridden(monkeypatch: Any) -> None:
    monkeypatch.setenv("OLLAMA_NUM_PREDICT", "123")
    client = FakeOllamaClient(valid_payload())

    OllamaSemanticAdjudicator(client=client).adjudicate_candidate(
        candidate=candidate(),
        distributor_quote=distributor_quote([source_line()]),
        customer_quote=customer_quote([customer_line()]),
    )

    assert client.calls[0]["options"]["num_predict"] == 123


def test_unavailable_ollama_returns_reviewable_outcome_without_crashing() -> None:
    client = FakeOllamaClient(RuntimeError("connection refused"))

    outcome = OllamaSemanticAdjudicator(client=client).adjudicate_candidate(
        candidate=candidate(),
        distributor_quote=distributor_quote([source_line()]),
        customer_quote=customer_quote([customer_line()]),
    )

    assert outcome.available is False
    assert outcome.valid is False
    assert outcome.resolution is AdjudicationResolution.UNAVAILABLE
    assert outcome.effective_decision is AdjudicationDecision.UNSURE
    assert outcome.semantic_adjudication_unavailable is True


def test_rejects_nonexistent_evidence_id() -> None:
    payload = valid_payload()
    payload["supporting_evidence_ids"] = ["not-present"]
    client = FakeOllamaClient(payload)

    outcome = OllamaSemanticAdjudicator(client=client).adjudicate_candidate(
        candidate=candidate(),
        distributor_quote=distributor_quote([source_line()]),
        customer_quote=customer_quote([customer_line()]),
    )

    assert outcome.valid is False
    assert outcome.resolution is AdjudicationResolution.INVALID
    assert "supporting_evidence_ids" in outcome.validation_errors[0]


def test_rejects_line_outside_candidate_set() -> None:
    payload = valid_payload()
    payload["source_line_ids"] = ["d-2"]
    client = FakeOllamaClient(payload)

    outcome = OllamaSemanticAdjudicator(client=client).adjudicate_candidate(
        candidate=candidate(),
        distributor_quote=distributor_quote([source_line(), source_line("d-2")]),
        customer_quote=customer_quote([customer_line()]),
    )

    assert outcome.valid is False
    assert "source_line_ids" in outcome.validation_errors[0]


def test_hard_contradiction_blocks_ollama_call() -> None:
    client = FakeOllamaClient(valid_payload())

    outcome = OllamaSemanticAdjudicator(client=client).adjudicate_candidate(
        candidate=candidate(contradictions=["serial_number_conflict"]),
        distributor_quote=distributor_quote([source_line()]),
        customer_quote=customer_quote([customer_line()]),
    )

    assert client.calls == []
    assert outcome.resolution is AdjudicationResolution.BLOCKED_BY_HARD_CONTRADICTION
    assert outcome.valid is False


def test_low_confidence_is_effectively_unsure() -> None:
    client = FakeOllamaClient(valid_payload(confidence=0.4))

    outcome = OllamaSemanticAdjudicator(client=client).adjudicate_candidate(
        candidate=candidate(),
        distributor_quote=distributor_quote([source_line()]),
        customer_quote=customer_quote([customer_line()]),
    )

    assert outcome.valid is True
    assert outcome.resolution is AdjudicationResolution.UNSURE
    assert outcome.effective_decision is AdjudicationDecision.UNSURE


def test_confidence_returned_as_percent_is_normalized() -> None:
    payload = valid_payload()
    payload["confidence"] = 92
    client = FakeOllamaClient(payload)

    outcome = OllamaSemanticAdjudicator(client=client).adjudicate_candidate(
        candidate=candidate(),
        distributor_quote=distributor_quote([source_line()]),
        customer_quote=customer_quote([customer_line()]),
    )

    assert outcome.valid is True
    assert outcome.adjudication is not None
    assert outcome.adjudication.confidence == 0.92


def test_rejects_line_level_bundle_overclaim() -> None:
    payload = valid_payload()
    payload["decision"] = "BUNDLE_MATCH"
    payload["source_line_ids"] = ["d-1", "d-2"]
    payload["customer_line_ids"] = ["c-1"]
    payload["supporting_evidence_ids"] = ["d-1", "d-2", "c-1"]
    client = FakeOllamaClient(payload)
    line_candidate = CandidateMatch(
        id="candidate-line",
        customer_line_id="c-1",
        customer_line_ids=["c-1"],
        distributor_line_ids=["d-1", "d-2"],
        requires_llm=True,
        reasons=["ambiguous duplicate SKU occurrence"],
    )

    outcome = OllamaSemanticAdjudicator(client=client).adjudicate_candidate(
        candidate=line_candidate,
        distributor_quote=distributor_quote(
            [source_line("d-1", sku="RS-A"), source_line("d-2", sku="RS-A")]
        ),
        customer_quote=customer_quote([customer_line("c-1", sku="RS-A")]),
    )

    assert outcome.valid is False
    assert "line-level candidate cannot be resolved as BUNDLE_MATCH" in outcome.validation_errors[0]


def test_rejects_unsupported_numeric_values_in_response_text() -> None:
    payload = valid_payload()
    payload["reasoning_summary"] = "Invented unsupported amount 999.99."
    client = FakeOllamaClient(payload)

    outcome = OllamaSemanticAdjudicator(client=client).adjudicate_candidate(
        candidate=candidate(),
        distributor_quote=distributor_quote([source_line()]),
        customer_quote=customer_quote([customer_line()]),
    )

    assert outcome.valid is False
    assert "unsupported numeric tokens" in outcome.validation_errors[0]


def test_rejects_schema_invalid_response() -> None:
    payload = valid_payload()
    payload.pop("decision")
    client = FakeOllamaClient(payload)

    outcome = OllamaSemanticAdjudicator(client=client).adjudicate_candidate(
        candidate=candidate(),
        distributor_quote=distributor_quote([source_line()]),
        customer_quote=customer_quote([customer_line()]),
    )

    assert outcome.valid is False
    assert outcome.resolution is AdjudicationResolution.INVALID


def test_accepts_bundle_match_with_multiple_skus_and_evidence() -> None:
    client = FakeOllamaClient(bundle_payload())

    outcome = OllamaSemanticAdjudicator(client=client).adjudicate_candidate(
        candidate=candidate(source_ids=["d-1", "d-2"], customer_ids=["c-1", "c-2"]),
        distributor_quote=distributor_quote(
            [source_line("d-1", sku="RS-A"), source_line("d-2", sku="RS-B")]
        ),
        customer_quote=customer_quote(
            [customer_line("c-1", sku="RS-A"), customer_line("c-2", sku="RS-B")]
        ),
    )

    assert outcome.valid is True
    assert outcome.resolution is AdjudicationResolution.MAY_RESOLVE
    assert outcome.effective_decision is AdjudicationDecision.BUNDLE_MATCH
    assert outcome.adjudication is not None
    assert outcome.adjudication.supporting_evidence_ids == ["d-1", "d-2", "c-1", "c-2"]


def test_malformed_json_response_is_invalid_not_crashing() -> None:
    client = FakeOllamaClient("{not valid json")

    outcome = OllamaSemanticAdjudicator(client=client).adjudicate_candidate(
        candidate=candidate(),
        distributor_quote=distributor_quote([source_line()]),
        customer_quote=customer_quote([customer_line()]),
    )

    assert outcome.valid is False
    assert outcome.resolution is AdjudicationResolution.INVALID
    assert outcome.effective_decision is AdjudicationDecision.UNSURE
