from __future__ import annotations

import json
import os
import re
from enum import StrEnum
from typing import Any

import ollama
from pydantic import Field, ValidationError, field_validator

from quote_verifier.matching import hard_contradictions
from quote_verifier.models import (
    AdjudicationDecision,
    CandidateMatch,
    CustomerGroup,
    CustomerQuote,
    DistributorQuote,
    QuoteLine,
    StrictModel,
)
from quote_verifier.normalization import normalize_line

DEFAULT_OLLAMA_MODEL = "qwen3:8b"
DEFAULT_OLLAMA_TIMEOUT_SECONDS = 15.0
DEFAULT_OLLAMA_NUM_PREDICT = 512
SYSTEM_PROMPT = "\n\n".join(
    [
        (
            "You are a quote reconciliation adjudicator. You receive structured fields that "
            "were extracted from a distributor quote and a customer quote. Determine whether "
            "the candidate records represent the same commercial items or whether source "
            "items were intentionally consolidated into a customer bundle."
        ),
        (
            "Only use the provided data. Never invent a SKU, quantity, price, date, serial "
            "number, term, or source record."
        ),
        "Your role is semantic matching, not arithmetic authority.",
        "Do not waive explicit business rules.",
        "If the evidence is insufficient or contradictory, return UNSURE.",
        "Every conclusion must cite one or more provided evidence IDs.",
        (
            "A matching conclusion should consider SKU identity, descriptions, quantities, "
            "serial numbers, coverage dates, grouping, and totals together."
        ),
        (
            "Deterministic amount relationship observations may be used as a supporting "
            "signal, but a matching total alone is not sufficient evidence."
        ),
        (
            "If multiple source lines are intentionally represented as one customer-facing "
            "bundle, return BUNDLE_MATCH and explicitly list every participating line."
        ),
        (
            "For a line-level candidate with exactly one customer record, return MATCH with "
            "exactly one source_line_id only when one source record is clearly best supported. "
            "If multiple source records remain interchangeable, return UNSURE."
        ),
        "Do not return BUNDLE_MATCH for a line-level duplicate SKU occurrence.",
        (
            "Use confidence as a decimal from 0.0 to 1.0, for example 0.92. "
            "Never use a percent such as 92 or 100."
        ),
        (
            "Use recommended_action ACCEPT_MAPPING only for MATCH or BUNDLE_MATCH, "
            "REJECT_MAPPING only for MISMATCH, and HUMAN_REVIEW for UNSURE."
        ),
        "If there is a material contradiction, return MISMATCH.",
        "Return one compact valid JSON object only. Do not include extra prose.",
        "Do not include chain-of-thought. If the model supports it, use no-think mode.",
    ]
)


class RecommendedAction(StrEnum):
    ACCEPT_MAPPING = "ACCEPT_MAPPING"
    REJECT_MAPPING = "REJECT_MAPPING"
    HUMAN_REVIEW = "HUMAN_REVIEW"


class AdjudicationResolution(StrEnum):
    MAY_RESOLVE = "MAY_RESOLVE"
    REVIEW_REQUIRED = "REVIEW_REQUIRED"
    UNSURE = "UNSURE"
    UNAVAILABLE = "UNAVAILABLE"
    INVALID = "INVALID"
    BLOCKED_BY_HARD_CONTRADICTION = "BLOCKED_BY_HARD_CONTRADICTION"


class LLMAdjudication(StrictModel):
    decision: AdjudicationDecision
    source_line_ids: list[str]
    customer_line_ids: list[str]
    customer_group_ids: list[str]
    confidence: float = Field(ge=0, le=1)
    reasoning_summary: str
    supporting_evidence_ids: list[str] = Field(min_length=1)
    material_differences: list[str] = Field(default_factory=list)
    assumptions: list[str] = Field(default_factory=list)
    recommended_action: RecommendedAction

    @field_validator("confidence", mode="before")
    @classmethod
    def normalize_percent_confidence(cls, value: Any) -> Any:
        try:
            numeric = float(value)
        except (TypeError, ValueError):
            return value
        if 1 < numeric <= 100:
            return numeric / 100
        return value

    @field_validator("reasoning_summary")
    @classmethod
    def require_reasoning(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("reasoning_summary cannot be empty")
        return value


class CandidateAdjudicationContext(StrictModel):
    candidate_id: str
    source_records: list[dict[str, Any]]
    customer_records: list[dict[str, Any]]
    customer_groups: list[dict[str, Any]]
    deterministic_observations: dict[str, Any]
    allowed_source_line_ids: list[str]
    allowed_customer_line_ids: list[str]
    allowed_customer_group_ids: list[str]
    allowed_evidence_ids: list[str]
    allowed_numeric_tokens: list[str]


class AdjudicationOutcome(StrictModel):
    available: bool
    valid: bool
    resolution: AdjudicationResolution
    effective_decision: AdjudicationDecision | None = None
    adjudication: LLMAdjudication | None = None
    validation_errors: list[str] = Field(default_factory=list)
    error_message: str | None = None
    model: str
    semantic_adjudication_unavailable: bool = False


class AdjudicationValidationError(ValueError):
    pass


class OllamaSemanticAdjudicator:
    def __init__(
        self,
        *,
        client: Any | None = None,
        model: str | None = None,
    ) -> None:
        self.client = client or ollama_client()
        self.model = model or os.environ.get("OLLAMA_MODEL", DEFAULT_OLLAMA_MODEL)
        self.num_predict = ollama_num_predict()

    def adjudicate_candidate(
        self,
        *,
        candidate: CandidateMatch,
        distributor_quote: DistributorQuote,
        customer_quote: CustomerQuote,
    ) -> AdjudicationOutcome:
        context = build_candidate_context(candidate, distributor_quote, customer_quote)
        if candidate.contradictions:
            return AdjudicationOutcome(
                available=True,
                valid=False,
                resolution=AdjudicationResolution.BLOCKED_BY_HARD_CONTRADICTION,
                effective_decision=AdjudicationDecision.MISMATCH,
                validation_errors=[
                    "Candidate contains hard identifier contradictions; Ollama was not invoked.",
                    *candidate.contradictions,
                ],
                model=self.model,
            )

        try:
            response = self.client.chat(
                model=self.model,
                messages=[
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {
                        "role": "user",
                        "content": (
                            "/no_think\n"
                            f"{candidate_task_instruction(candidate)}\n"
                            "Adjudicate this candidate and return JSON only:\n"
                            f"{json.dumps(context.model_dump(mode='json'))}"
                        ),
                    },
                ],
                format=LLMAdjudication.model_json_schema(),
                options={"temperature": 0, "num_predict": self.num_predict},
                think=False,
            )
        except Exception as exc:  # pragma: no cover - concrete client errors vary.
            return unavailable_outcome(self.model, exc)

        try:
            adjudication = LLMAdjudication.model_validate_json(response_content(response))
            validate_candidate_adjudication(
                adjudication,
                candidate,
                context,
                customer_quote,
                distributor_quote,
            )
        except (
            AdjudicationValidationError,
            ValidationError,
            ValueError,
            json.JSONDecodeError,
        ) as exc:
            return AdjudicationOutcome(
                available=True,
                valid=False,
                resolution=AdjudicationResolution.INVALID,
                effective_decision=AdjudicationDecision.UNSURE,
                validation_errors=[str(exc)],
                model=self.model,
            )

        resolution, effective_decision = confidence_resolution(adjudication)
        return AdjudicationOutcome(
            available=True,
            valid=True,
            resolution=resolution,
            effective_decision=effective_decision,
            adjudication=adjudication,
            model=self.model,
        )


def candidate_task_instruction(candidate: CandidateMatch) -> str:
    if candidate.customer_line_id:
        return (
            "Candidate type: LINE_LEVEL_DUPLICATE_SKU. You are adjudicating exactly one "
            "customer line against several possible source line occurrences. BUNDLE_MATCH is "
            "invalid for this candidate. Return MATCH only with exactly one source_line_id and "
            "exactly one customer_line_id. If the evidence does not identify one best source "
            "line, return UNSURE with recommended_action HUMAN_REVIEW."
        )
    return (
        "Candidate type: CUSTOMER_GROUP_OR_BUNDLE. Return BUNDLE_MATCH only if the provided "
        "customer group intentionally represents multiple provided source lines. Otherwise "
        "return MATCH, MISMATCH, or UNSURE as supported by the evidence."
    )


def ollama_client() -> ollama.Client:
    return ollama.Client(timeout=ollama_timeout_seconds())


def ollama_timeout_seconds() -> float:
    return env_float("OLLAMA_TIMEOUT_SECONDS", DEFAULT_OLLAMA_TIMEOUT_SECONDS)


def ollama_num_predict() -> int:
    return env_int("OLLAMA_NUM_PREDICT", DEFAULT_OLLAMA_NUM_PREDICT)


def env_float(name: str, default: float) -> float:
    value = os.environ.get(name)
    if value is None:
        return default
    try:
        parsed = float(value)
    except ValueError:
        return default
    return parsed if parsed > 0 else default


def env_int(name: str, default: int) -> int:
    value = os.environ.get(name)
    if value is None:
        return default
    try:
        parsed = int(value)
    except ValueError:
        return default
    return parsed if parsed > 0 else default


def unavailable_outcome(model: str, exc: Exception) -> AdjudicationOutcome:
    return AdjudicationOutcome(
        available=False,
        valid=False,
        resolution=AdjudicationResolution.UNAVAILABLE,
        effective_decision=AdjudicationDecision.UNSURE,
        error_message=f"Semantic adjudication unavailable: {exc}",
        model=model,
        semantic_adjudication_unavailable=True,
    )


def build_candidate_context(
    candidate: CandidateMatch,
    distributor_quote: DistributorQuote,
    customer_quote: CustomerQuote,
) -> CandidateAdjudicationContext:
    source_by_id = {line.id: line for line in distributor_quote.lines}
    customer_by_id = {line.id: line for line in customer_quote.lines}
    group_by_id = {group.id: group for group in customer_quote.groups}
    allowed_source_line_ids = [
        line_id for line_id in candidate.distributor_line_ids if line_id in source_by_id
    ]

    source_records = [
        line_payload(source_by_id[line_id], role="source")
        for line_id in allowed_source_line_ids
    ]
    customer_line_ids = candidate.customer_line_ids.copy()
    if candidate.customer_line_id and candidate.customer_line_id not in customer_line_ids:
        customer_line_ids.append(candidate.customer_line_id)
    allowed_customer_line_ids = [
        line_id for line_id in customer_line_ids if line_id in customer_by_id
    ]
    customer_records = [
        line_payload(customer_by_id[line_id], role="customer")
        for line_id in allowed_customer_line_ids
    ]
    group_ids = []
    if candidate.customer_group_id:
        group_ids.append(candidate.customer_group_id)
    allowed_group_ids = [group_id for group_id in group_ids if group_id in group_by_id]
    customer_groups = [
        group_payload(group_by_id[group_id])
        for group_id in allowed_group_ids
    ]
    evidence_ids = sorted(
        {
            *candidate_evidence_ids(candidate),
            *[evidence_id for record in source_records for evidence_id in record["evidence_ids"]],
            *[evidence_id for record in customer_records for evidence_id in record["evidence_ids"]],
            *[evidence_id for group in customer_groups for evidence_id in group["evidence_ids"]],
        }
    )
    payload = {
        "candidate_id": candidate.id,
        "source_records": source_records,
        "customer_records": customer_records,
        "customer_groups": customer_groups,
        "deterministic_observations": {
            "candidate_type": "line" if candidate.customer_line_id else "group_or_bundle",
            "reasons": candidate.reasons,
            "deterministic_reason": candidate.deterministic_reason,
            "confidence_band": candidate.confidence_band,
            "serial_relationships": candidate.serial_relationships,
            "date_relationships": candidate.date_relationships,
            "description_similarities": candidate.description_similarities,
            "candidate_source_total": money_payload(candidate.candidate_source_total),
            "candidate_customer_total": money_payload(candidate.candidate_customer_total),
            "metadata": candidate.metadata,
        },
    }
    return CandidateAdjudicationContext(
        **payload,
        allowed_source_line_ids=allowed_source_line_ids,
        allowed_customer_line_ids=allowed_customer_line_ids,
        allowed_customer_group_ids=allowed_group_ids,
        allowed_evidence_ids=evidence_ids,
        allowed_numeric_tokens=sorted(numeric_tokens_from_payload(payload)),
    )


def line_payload(line: QuoteLine, *, role: str) -> dict[str, Any]:
    if role == "source":
        unit_price = money_payload(line.reseller_unit_price or line.list_unit_price)
        extended_price = money_payload(line.reseller_extended_price or line.list_extended_price)
    else:
        unit_price = money_payload(line.unit_price)
        extended_price = money_payload(line.extended_price)
    return {
        "line_id": line.id,
        "source_record_id": line.source_record_id,
        "sku": line.sku,
        "description": line.description,
        "quantity": str(line.quantity) if line.quantity is not None else None,
        "serial_number": line.serial_number,
        "coverage_start_date": line.service_start_date.isoformat()
        if line.service_start_date
        else None,
        "coverage_end_date": line.service_end_date.isoformat() if line.service_end_date else None,
        "customer_group_id": line.customer_group_id,
        "unit_price": unit_price,
        "extended_price": extended_price,
        "evidence_ids": sorted(line_evidence_ids(line)),
    }


def group_payload(group: CustomerGroup) -> dict[str, Any]:
    return {
        "group_id": group.id,
        "source_record_id": group.source_record_id,
        "name": group.name,
        "description": group.description,
        "serial_number": group.serial_number,
        "coverage_start_date": group.coverage_start_date.isoformat()
        if group.coverage_start_date
        else None,
        "coverage_end_date": group.coverage_end_date.isoformat()
        if group.coverage_end_date
        else None,
        "total": money_payload(group.extended_price),
        "customer_line_ids": [line.id for line in group.product_lines],
        "evidence_ids": sorted(group_evidence_ids(group)),
    }


def money_payload(value: Any | None) -> dict[str, str] | None:
    if value is None:
        return None
    return {"amount": str(value.amount), "currency": value.currency}


def line_evidence_ids(line: QuoteLine) -> set[str]:
    ids = {line.id, line.source_record_id}
    ids.update(evidence.source_record_id for evidence in line.evidence if evidence.source_record_id)
    return ids


def group_evidence_ids(group: CustomerGroup) -> set[str]:
    ids = {group.id, group.source_record_id}
    ids.update(
        evidence.source_record_id for evidence in group.evidence if evidence.source_record_id
    )
    return ids


def candidate_evidence_ids(candidate: CandidateMatch) -> set[str]:
    ids = {candidate.id}
    ids.update(
        evidence.source_record_id for evidence in candidate.evidence if evidence.source_record_id
    )
    return {evidence_id for evidence_id in ids if evidence_id}


def validate_candidate_adjudication(
    adjudication: LLMAdjudication,
    candidate: CandidateMatch,
    context: CandidateAdjudicationContext,
    customer_quote: CustomerQuote,
    distributor_quote: DistributorQuote,
) -> None:
    errors: list[str] = []
    errors.extend(
        missing_references(
            "source_line_ids",
            adjudication.source_line_ids,
            context.allowed_source_line_ids,
        )
    )
    errors.extend(
        missing_references(
            "customer_line_ids",
            adjudication.customer_line_ids,
            context.allowed_customer_line_ids,
        )
    )
    errors.extend(
        missing_references(
            "customer_group_ids",
            adjudication.customer_group_ids,
            context.allowed_customer_group_ids,
        )
    )
    errors.extend(
        missing_references(
            "supporting_evidence_ids",
            adjudication.supporting_evidence_ids,
            context.allowed_evidence_ids,
        )
    )
    if candidate.contradictions and adjudication.decision in matching_decisions():
        errors.append("adjudication attempts to resolve a candidate with hard contradictions")

    errors.extend(mapping_shape_errors(adjudication, candidate))
    errors.extend(recommended_action_errors(adjudication))

    hard_conflicts = returned_mapping_contradictions(
        adjudication,
        customer_quote,
        distributor_quote,
    )
    if hard_conflicts and adjudication.decision in matching_decisions():
        errors.extend(hard_conflicts)

    unknown_numeric_tokens = returned_unknown_numeric_tokens(adjudication, context)
    if unknown_numeric_tokens:
        errors.append(
            f"adjudication referenced unsupported numeric tokens: {unknown_numeric_tokens}"
        )

    if errors:
        raise AdjudicationValidationError("; ".join(errors))


def mapping_shape_errors(
    adjudication: LLMAdjudication,
    candidate: CandidateMatch,
) -> list[str]:
    errors: list[str] = []
    is_line_candidate = candidate.customer_line_id is not None
    if is_line_candidate and adjudication.decision is AdjudicationDecision.BUNDLE_MATCH:
        errors.append("line-level candidate cannot be resolved as BUNDLE_MATCH")
    if adjudication.decision is AdjudicationDecision.MATCH and (
        len(adjudication.customer_line_ids) != 1 or len(adjudication.source_line_ids) != 1
    ):
        errors.append("MATCH must reference exactly one customer line and one source line")
    return errors


def recommended_action_errors(adjudication: LLMAdjudication) -> list[str]:
    expected_by_decision = {
        AdjudicationDecision.MATCH: RecommendedAction.ACCEPT_MAPPING,
        AdjudicationDecision.BUNDLE_MATCH: RecommendedAction.ACCEPT_MAPPING,
        AdjudicationDecision.MISMATCH: RecommendedAction.REJECT_MAPPING,
        AdjudicationDecision.UNSURE: RecommendedAction.HUMAN_REVIEW,
    }
    expected = expected_by_decision.get(adjudication.decision)
    if expected is None:
        return []
    if adjudication.recommended_action is not expected:
        return [
            (
                f"recommended_action {adjudication.recommended_action} is inconsistent "
                f"with decision {adjudication.decision}; expected {expected}"
            )
        ]
    return []


def missing_references(name: str, returned: list[str], allowed: list[str]) -> list[str]:
    allowed_set = set(allowed)
    return [
        f"{name} contains value outside candidate context: {value}"
        for value in returned
        if value not in allowed_set
    ]


def returned_mapping_contradictions(
    adjudication: LLMAdjudication,
    customer_quote: CustomerQuote,
    distributor_quote: DistributorQuote,
) -> list[str]:
    source_by_id = {line.id: line for line in distributor_quote.lines}
    customer_by_id = {line.id: line for line in customer_quote.lines}
    if adjudication.decision is AdjudicationDecision.BUNDLE_MATCH:
        return returned_bundle_contradictions(adjudication, customer_by_id, source_by_id)
    errors: list[str] = []
    for customer_id in adjudication.customer_line_ids:
        customer_line = customer_by_id.get(customer_id)
        if customer_line is None:
            continue
        normalized_customer = normalize_line(customer_line, "customer")
        for source_id in adjudication.source_line_ids:
            source_line = source_by_id.get(source_id)
            if source_line is None:
                continue
            conflicts = hard_contradictions(
                normalized_customer,
                normalize_line(source_line, "distributor"),
            )
            if conflicts:
                errors.append(
                    f"returned mapping {customer_id}->{source_id} violates hard "
                    f"identifier checks: {conflicts}"
                )
    return errors


def returned_bundle_contradictions(
    adjudication: LLMAdjudication,
    customer_by_id: dict[str, QuoteLine],
    source_by_id: dict[str, QuoteLine],
) -> list[str]:
    errors: list[str] = []
    source_lines = [
        source_by_id[source_id]
        for source_id in adjudication.source_line_ids
        if source_id in source_by_id
    ]
    for customer_id in adjudication.customer_line_ids:
        customer_line = customer_by_id.get(customer_id)
        if customer_line is None:
            continue
        normalized_customer = normalize_line(customer_line, "customer")
        compatible = [
            source_line
            for source_line in source_lines
            if not hard_contradictions(
                normalized_customer,
                normalize_line(source_line, "distributor"),
            )
        ]
        if not compatible:
            errors.append(
                f"bundle mapping has no compatible source line for customer line {customer_id}"
            )
    return errors


def returned_unknown_numeric_tokens(
    adjudication: LLMAdjudication,
    context: CandidateAdjudicationContext,
) -> list[str]:
    returned_text = " ".join(
        [
            adjudication.reasoning_summary,
            *adjudication.material_differences,
            *adjudication.assumptions,
        ]
    )
    allowed = set(context.allowed_numeric_tokens)
    allowed.update(
        {
            str(len(context.allowed_source_line_ids)),
            str(len(context.allowed_customer_line_ids)),
            str(len(context.allowed_customer_group_ids)),
        }
    )
    return sorted(token for token in extract_numeric_tokens(returned_text) if token not in allowed)


def numeric_tokens_from_payload(payload: Any) -> set[str]:
    return extract_numeric_tokens(json.dumps(payload, default=str))


def extract_numeric_tokens(text: str) -> set[str]:
    tokens: set[str] = set()
    tokens.update(re.findall(r"\b\d{4}-\d{2}-\d{2}\b", text))
    tokens.update(re.findall(r"\b\d+\.\d{1,4}\b", text))
    tokens.update(re.findall(r"\b\d{2,}\b", text))
    return {token.replace(",", "") for token in tokens}


def matching_decisions() -> set[AdjudicationDecision]:
    return {
        AdjudicationDecision.MATCH,
        AdjudicationDecision.BUNDLE_MATCH,
        AdjudicationDecision.PARTIAL_MATCH,
    }


def confidence_resolution(
    adjudication: LLMAdjudication,
) -> tuple[AdjudicationResolution, AdjudicationDecision]:
    if adjudication.decision is AdjudicationDecision.UNSURE or adjudication.confidence < 0.65:
        return AdjudicationResolution.UNSURE, AdjudicationDecision.UNSURE
    if adjudication.confidence < 0.85:
        return AdjudicationResolution.REVIEW_REQUIRED, adjudication.decision
    return AdjudicationResolution.MAY_RESOLVE, adjudication.decision


def response_content(response: Any) -> str:
    if isinstance(response, dict):
        message = response.get("message", {})
        if isinstance(message, dict):
            return str(message.get("content", ""))
    message = getattr(response, "message", None)
    if isinstance(message, dict):
        return str(message.get("content", ""))
    content = getattr(message, "content", None)
    if content is not None:
        return str(content)
    return str(response)
