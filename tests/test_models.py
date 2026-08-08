from __future__ import annotations

from datetime import date
from decimal import Decimal
from pathlib import Path

import pytest
from pydantic import ValidationError

from quote_verifier.models import (
    CustomerQuote,
    DistributorQuote,
    Money,
    QuoteLine,
    RuleResult,
    RuleStatus,
    SourceEvidence,
    Verdict,
    VerificationReport,
)


def test_money_uses_decimal_and_rejects_float() -> None:
    money = Money(amount="$1,234.56")

    assert money.amount == Decimal("1234.56")
    assert money.currency == "USD"

    with pytest.raises(ValidationError):
        Money(amount=1.23)


def test_quote_line_numeric_fields_reject_float_inputs() -> None:
    evidence = SourceEvidence(
        source_kind="excel",
        document_path=Path("data/raw/distributor.xls"),
        excel_sheet="RUBRIK INC.",
        excel_row=7,
        excel_column=6,
        excel_cell="F7",
        excel_header="Qty Quoted",
    )

    line = QuoteLine(
        id="distributor-line-1",
        source_record_id="RUBRIK INC.!7",
        sku="RS-HW-SVC-PE-S1",
        description="Support for R6000S-1 hardware, prepay; Premium support",
        quantity="1",
        reseller_extended_price=Money(amount="4687.31"),
        service_start_date=date(2026, 4, 27),
        service_end_date=date(2029, 4, 26),
        evidence=[evidence],
    )

    assert line.quantity == Decimal("1")
    assert line.evidence[0].excel_cell == "F7"

    with pytest.raises(ValidationError):
        QuoteLine(
            id="bad-line",
            source_record_id="RUBRIK INC.!7",
            description="Bad numeric source",
            quantity=1.0,
        )


def test_safe_report_cannot_contain_failures_but_can_contain_warnings() -> None:
    distributor = DistributorQuote(
        document_path=Path("data/raw/distributor.xls"),
        quote_number="SWS16504843-V4",
    )
    customer = CustomerQuote(
        document_path=Path("data/raw/customer.pdf"),
        quote_number="20260318.1316 Rev 03",
    )
    warning = RuleResult(
        id="date-validity",
        name="Date validity",
        status=RuleStatus.WARNING,
        message="Example warning",
    )

    safe_with_warning = VerificationReport(
        id="report-1",
        verdict=Verdict.SAFE_TO_SEND,
        distributor_quote=distributor,
        customer_quote=customer,
        rule_results=[warning],
        summary="Safe with non-blocking warning.",
    )
    assert safe_with_warning.verdict is Verdict.SAFE_TO_SEND

    failure = RuleResult(
        id="hard-failure",
        name="Hard failure",
        status=RuleStatus.FAIL,
        message="Example failure",
    )
    with pytest.raises(ValidationError):
        VerificationReport(
            id="report-bad",
            verdict=Verdict.SAFE_TO_SEND,
            distributor_quote=distributor,
            customer_quote=customer,
            rule_results=[failure],
            summary="Invalid safe report.",
        )

    report = VerificationReport(
        id="report-2",
        verdict=Verdict.REVIEW_REQUIRED,
        distributor_quote=distributor,
        customer_quote=customer,
        rule_results=[warning],
        summary="Review required.",
    )

    assert report.date_basis == "document_dates_only"
