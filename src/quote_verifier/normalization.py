from __future__ import annotations

import re
from datetime import date
from decimal import Decimal
from typing import Literal

from pydantic import Field

from quote_verifier.models import (
    CustomerGroup,
    Money,
    QuoteLine,
    SourceEvidence,
    StrictModel,
)

NormalizedRole = Literal["customer", "distributor"]


class NormalizedLine(StrictModel):
    role: NormalizedRole
    line_id: str
    source_record_id: str
    customer_group_id: str | None = None
    sku: str | None = None
    quantity: Decimal | None = None
    description: str
    normalized_description: str
    serial_number: str | None = None
    coverage_start_date: date | None = None
    coverage_end_date: date | None = None
    unit_price: Money | None = None
    extended_price: Money | None = None
    list_unit_price: Money | None = None
    list_extended_price: Money | None = None
    reseller_unit_price: Money | None = None
    reseller_extended_price: Money | None = None
    group_key: str | None = None
    evidence: list[SourceEvidence] = Field(default_factory=list)

    @property
    def id(self) -> str:
        return self.line_id


class NormalizedGroup(StrictModel):
    group_id: str
    source_record_id: str
    ordering: int | None = None
    name: str
    normalized_name: str
    description: str | None = None
    normalized_description: str | None = None
    serial_number: str | None = None
    coverage_start_date: date | None = None
    coverage_end_date: date | None = None
    total: Money | None = None
    line_ids: list[str] = Field(default_factory=list)
    evidence: list[SourceEvidence] = Field(default_factory=list)


def normalize_sku(value: str | None) -> str | None:
    if value is None:
        return None
    normalized = normalize_whitespace(value).upper()
    return normalized or None


def normalize_serial(value: str | None) -> str | None:
    if value is None:
        return None
    normalized = normalize_whitespace(value).upper()
    return normalized or None


def normalize_whitespace(value: str) -> str:
    return re.sub(r"\s+", " ", value).strip()


def normalize_description(value: str | None) -> str:
    if not value:
        return ""
    normalized = normalize_whitespace(value).lower()
    normalized = re.sub(r"[^a-z0-9]+", " ", normalized)
    return normalize_whitespace(normalized)


def normalize_line(line: QuoteLine, role: NormalizedRole) -> NormalizedLine:
    return NormalizedLine(
        role=role,
        line_id=line.id,
        source_record_id=line.source_record_id,
        customer_group_id=line.customer_group_id,
        sku=normalize_sku(line.sku),
        quantity=line.quantity,
        description=normalize_whitespace(line.description),
        normalized_description=normalize_description(line.description),
        serial_number=normalize_serial(line.serial_number),
        coverage_start_date=line.service_start_date,
        coverage_end_date=line.service_end_date,
        unit_price=line.unit_price or line.list_unit_price or line.reseller_unit_price,
        extended_price=(
            line.extended_price or line.list_extended_price or line.reseller_extended_price
        ),
        list_unit_price=line.list_unit_price,
        list_extended_price=line.list_extended_price,
        reseller_unit_price=line.reseller_unit_price,
        reseller_extended_price=line.reseller_extended_price,
        group_key=group_key(
            customer_group_id=line.customer_group_id,
            serial_number=line.serial_number,
            coverage_start=line.service_start_date,
            coverage_end=line.service_end_date,
        ),
        evidence=line.evidence,
    )


def normalize_customer_group(group: CustomerGroup) -> NormalizedGroup:
    return NormalizedGroup(
        group_id=group.id,
        source_record_id=group.source_record_id,
        ordering=group.ordering,
        name=normalize_whitespace(group.name),
        normalized_name=normalize_description(group.name),
        description=normalize_whitespace(group.description) if group.description else None,
        normalized_description=normalize_description(group.description),
        serial_number=normalize_serial(group.serial_number),
        coverage_start_date=group.coverage_start_date,
        coverage_end_date=group.coverage_end_date,
        total=group.extended_price,
        line_ids=[line.id for line in group.product_lines],
        evidence=group.evidence,
    )


def group_key(
    *,
    customer_group_id: str | None = None,
    serial_number: str | None = None,
    coverage_start: date | None = None,
    coverage_end: date | None = None,
) -> str | None:
    parts = [
        customer_group_id or "",
        normalize_serial(serial_number) or "",
        coverage_start.isoformat() if coverage_start else "",
        coverage_end.isoformat() if coverage_end else "",
    ]
    if not any(parts):
        return None
    return "|".join(parts)


def money_amount(value: Money | None) -> Decimal | None:
    return value.amount if value is not None else None


def line_source_total(line: QuoteLine | NormalizedLine) -> Money | None:
    if isinstance(line, NormalizedLine):
        return line.reseller_extended_price or line.list_extended_price or line.extended_price
    return line.reseller_extended_price or line.list_extended_price or line.extended_price


def line_customer_total(line: QuoteLine | NormalizedLine) -> Money | None:
    if isinstance(line, NormalizedLine):
        return line.extended_price
    return line.extended_price
