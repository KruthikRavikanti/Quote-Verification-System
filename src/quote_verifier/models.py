from __future__ import annotations

from datetime import date, datetime
from decimal import Decimal
from enum import StrEnum
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator


class StrictModel(BaseModel):
    """Shared Pydantic settings for source-controlled verifier models."""

    model_config = ConfigDict(extra="forbid", validate_assignment=True)


class Verdict(StrEnum):
    SAFE_TO_SEND = "SAFE_TO_SEND"
    REVIEW_REQUIRED = "REVIEW_REQUIRED"
    DO_NOT_SEND = "DO_NOT_SEND"


class RuleStatus(StrEnum):
    PASS = "PASS"
    WARNING = "WARNING"
    FAIL = "FAIL"


class AdjudicationDecision(StrEnum):
    MATCH = "MATCH"
    BUNDLE_MATCH = "BUNDLE_MATCH"
    PARTIAL_MATCH = "PARTIAL_MATCH"
    MISMATCH = "MISMATCH"
    UNSURE = "UNSURE"


class ConfidenceBand(StrEnum):
    HIGH = "HIGH"
    MEDIUM = "MEDIUM"
    LOW = "LOW"


SourceKind = Literal["pdf", "excel", "derived", "llm", "unknown"]
AdjudicatorKind = Literal["deterministic", "ollama", "manual"]


def parse_decimal(value: Any) -> Decimal:
    """Convert parser-normalized numeric input to Decimal without accepting floats."""

    if isinstance(value, Decimal):
        return value
    if isinstance(value, float):
        raise ValueError("float inputs are not allowed; convert through a string first")
    if isinstance(value, int):
        return Decimal(value)
    if isinstance(value, str):
        normalized = value.strip().replace(",", "")
        if normalized.startswith("$"):
            normalized = normalized[1:]
        if not normalized:
            raise ValueError("empty string cannot be converted to Decimal")
        return Decimal(normalized)
    raise ValueError(f"unsupported Decimal input type: {type(value).__name__}")


class Money(StrictModel):
    amount: Decimal
    currency: str = Field(default="USD", min_length=3, max_length=3)

    @field_validator("amount", mode="before")
    @classmethod
    def validate_amount(cls, value: Any) -> Decimal:
        return parse_decimal(value)

    @field_validator("currency")
    @classmethod
    def normalize_currency(cls, value: str) -> str:
        return value.upper()


class SourceEvidence(StrictModel):
    source_kind: SourceKind
    document_path: Path | None = None
    page_number: int | None = Field(default=None, ge=1)
    original_text: str | None = None
    pdf_bbox: tuple[float, float, float, float] | None = None
    excel_sheet: str | None = None
    excel_row: int | None = Field(default=None, ge=1)
    excel_column: int | None = Field(default=None, ge=1)
    excel_cell: str | None = None
    excel_range: str | None = None
    excel_header: str | None = None
    source_record_id: str | None = None
    notes: str | None = None


class QuoteTerm(StrictModel):
    id: str
    name: str
    value: str
    normalized_value: str | None = None
    evidence: list[SourceEvidence] = Field(default_factory=list)


class PaymentScheduleEntry(StrictModel):
    id: str
    period: str
    amount: Money
    due_date: date | None = None
    evidence: list[SourceEvidence] = Field(default_factory=list)


class QuoteLine(StrictModel):
    id: str
    source_record_id: str
    customer_group_id: str | None = None
    line_number: str | None = None
    sku: str | None = None
    description: str
    quantity: Decimal | None = None
    unit_price: Money | None = None
    extended_price: Money | None = None
    list_unit_price: Money | None = None
    list_extended_price: Money | None = None
    reseller_unit_price: Money | None = None
    reseller_extended_price: Money | None = None
    discount_percent: Decimal | None = None
    service_start_date: date | None = None
    service_end_date: date | None = None
    serial_number: str | None = None
    covered_sku: str | None = None
    covered_sku_description: str | None = None
    subscription: str | None = None
    supplier: str | None = None
    product_class: str | None = None
    product_type: str | None = None
    product_category: str | None = None
    current_item_status: str | None = None
    months_of_service: Decimal | None = None
    evidence: list[SourceEvidence] = Field(default_factory=list)

    @field_validator("quantity", "discount_percent", "months_of_service", mode="before")
    @classmethod
    def validate_decimal_fields(cls, value: Any) -> Decimal | None:
        if value is None:
            return None
        return parse_decimal(value)


class CustomerGroup(StrictModel):
    id: str
    source_record_id: str
    name: str
    ordering: int | None = Field(default=None, ge=1)
    item_number: str | None = None
    description: str | None = None
    quantity: Decimal | None = None
    unit_price: Money | None = None
    extended_price: Money | None = None
    coverage_start_date: date | None = None
    coverage_end_date: date | None = None
    serial_number: str | None = None
    period_months: int | None = Field(default=None, ge=0)
    payment_frequency: str | None = None
    renewal_behavior: str | None = None
    payment_schedule: list[PaymentScheduleEntry] = Field(default_factory=list)
    product_lines: list[QuoteLine] = Field(default_factory=list)
    evidence: list[SourceEvidence] = Field(default_factory=list)

    @field_validator("quantity", mode="before")
    @classmethod
    def validate_quantity(cls, value: Any) -> Decimal | None:
        if value is None:
            return None
        return parse_decimal(value)


class DistributorQuote(StrictModel):
    document_path: Path
    quote_number: str
    supplier_quote_number: str | None = None
    supplier_opportunity_number: str | None = None
    quote_name: str | None = None
    reseller: str | None = None
    end_user: str | None = None
    currency: str = "USD"
    quote_generation_date: date | None = None
    quote_expiration_date: date | None = None
    contract_start_date: date | None = None
    contract_end_date: date | None = None
    lines: list[QuoteLine] = Field(default_factory=list)
    payment_schedule: list[PaymentScheduleEntry] = Field(default_factory=list)
    terms: list[QuoteTerm] = Field(default_factory=list)
    total_list_price: Money | None = None
    total_reseller_price: Money | None = None
    evidence: list[SourceEvidence] = Field(default_factory=list)


class CustomerQuote(StrictModel):
    document_path: Path
    quote_number: str
    revision: str | None = None
    customer_name: str | None = None
    prepared_by: str | None = None
    project: str | None = None
    agreement: str | None = None
    quote_date: date | None = None
    printed_at: datetime | None = None
    price_valid_until: date | None = None
    groups: list[CustomerGroup] = Field(default_factory=list)
    lines: list[QuoteLine] = Field(default_factory=list)
    payment_schedule: list[PaymentScheduleEntry] = Field(default_factory=list)
    terms: list[QuoteTerm] = Field(default_factory=list)
    grand_total: Money | None = None
    evidence: list[SourceEvidence] = Field(default_factory=list)


class CandidateMatch(StrictModel):
    id: str
    customer_group_id: str | None = None
    customer_line_id: str | None = None
    customer_line_ids: list[str] = Field(default_factory=list)
    distributor_line_ids: list[str] = Field(default_factory=list)
    candidate_source_total: Money | None = None
    candidate_customer_total: Money | None = None
    confidence_band: ConfidenceBand | None = None
    similarity_score: Decimal | None = Field(default=None, ge=Decimal("0"), le=Decimal("100"))
    deterministic_reason: str | None = None
    requires_llm: bool = False
    reasons: list[str] = Field(default_factory=list)
    contradictions: list[str] = Field(default_factory=list)
    serial_relationships: list[str] = Field(default_factory=list)
    date_relationships: list[str] = Field(default_factory=list)
    description_similarities: dict[str, Decimal] = Field(default_factory=dict)
    metadata: dict[str, Any] = Field(default_factory=dict)
    evidence: list[SourceEvidence] = Field(default_factory=list)

    @field_validator("similarity_score", mode="before")
    @classmethod
    def validate_similarity_score(cls, value: Any) -> Decimal | None:
        if value is None:
            return None
        return parse_decimal(value)


class MatchFieldCheck(StrictModel):
    status: RuleStatus
    customer_value: str | None = None
    distributor_value: str | None = None
    evidence_ids: list[str] = Field(default_factory=list)
    message: str


class MatchResult(StrictModel):
    id: str
    decision: AdjudicationDecision
    adjudicated_by: AdjudicatorKind
    candidate_id: str | None = None
    customer_group_id: str | None = None
    customer_line_id: str | None = None
    distributor_line_ids: list[str] = Field(default_factory=list)
    confidence_band: ConfidenceBand | None = None
    confidence: Decimal | None = Field(default=None, ge=Decimal("0"), le=Decimal("1"))
    rationale: str
    evidence: list[SourceEvidence] = Field(default_factory=list)
    sku_check: MatchFieldCheck | None = None
    quantity_check: MatchFieldCheck | None = None
    coverage_start_check: MatchFieldCheck | None = None
    coverage_end_check: MatchFieldCheck | None = None
    serial_number_check: MatchFieldCheck | None = None
    msrp_check: MatchFieldCheck | None = None

    @field_validator("confidence", mode="before")
    @classmethod
    def validate_confidence(cls, value: Any) -> Decimal | None:
        if value is None:
            return None
        return parse_decimal(value)


class RuleResult(StrictModel):
    id: str
    name: str
    status: RuleStatus
    message: str
    evidence: list[SourceEvidence] = Field(default_factory=list)
    affected_record_ids: list[str] = Field(default_factory=list)
    metadata: dict[str, str | int | Decimal] = Field(default_factory=dict)


class VerificationReport(StrictModel):
    id: str
    verdict: Verdict
    distributor_quote: DistributorQuote
    customer_quote: CustomerQuote
    candidate_matches: list[CandidateMatch] = Field(default_factory=list)
    match_results: list[MatchResult] = Field(default_factory=list)
    rule_results: list[RuleResult] = Field(default_factory=list)
    summary: str
    recommended_next_action: str | None = None
    distributor_cost: Money | None = None
    customer_sell: Money | None = None
    gross_profit: Money | None = None
    overall_gross_margin: Decimal | None = None
    overall_markup: Decimal | None = None
    source_customer_validity: dict[str, Any] = Field(default_factory=dict)
    match_coverage: dict[str, int | Decimal] = Field(default_factory=dict)
    deterministic_match_ids: list[str] = Field(default_factory=list)
    llm_adjudicated_match_ids: list[str] = Field(default_factory=list)
    unresolved_match_ids: list[str] = Field(default_factory=list)
    date_basis: Literal["document_dates_only"] = "document_dates_only"

    @model_validator(mode="after")
    def validate_safe_report_has_no_failures(self) -> VerificationReport:
        if self.verdict is Verdict.SAFE_TO_SEND:
            failures = [rule for rule in self.rule_results if rule.status is RuleStatus.FAIL]
            if failures:
                raise ValueError("SAFE_TO_SEND reports cannot contain FAIL rule results")
        return self
