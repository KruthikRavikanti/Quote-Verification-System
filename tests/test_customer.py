from __future__ import annotations

from datetime import date
from decimal import Decimal
from pathlib import Path

import pymupdf
import pytest

from quote_verifier.parsers import ParseError
from quote_verifier.parsers.customer import CustomerPdfParser, normalized_summary

FIXTURE_PATH = Path("data/raw/SAMPLE - Customer Quote Rev 03.pdf")


def test_customer_fixture_metadata_and_totals() -> None:
    quote = CustomerPdfParser().parse(FIXTURE_PATH)

    assert quote.quote_number == "20260318.1316"
    assert quote.revision == "03"
    assert quote.quote_date == date(2026, 4, 10)
    assert quote.price_valid_until == date(2026, 4, 30)
    assert quote.project == "Rubrik Renewal coterm 10/28/2029"
    assert quote.agreement == "15-590-5628"
    assert quote.grand_total is not None
    assert quote.grand_total.amount == Decimal("462830.98")
    assert quote.grand_total.currency == "USD"
    assert quote.customer_name == "Customer A"
    assert quote.prepared_by == "Dynamix Group"


def test_customer_fixture_extracts_groups_and_reconciles_totals() -> None:
    quote = CustomerPdfParser().parse(FIXTURE_PATH)

    assert len(quote.groups) == 3
    assert [group.id for group in quote.groups] == ["group-1", "group-2", "group-3"]
    assert [group.extended_price.amount for group in quote.groups if group.extended_price] == [
        Decimal("75619.00"),
        Decimal("159223.98"),
        Decimal("227988.00"),
    ]
    group_total = sum(group.extended_price.amount for group in quote.groups if group.extended_price)
    assert group_total == Decimal("462830.98")
    assert [group.period_months for group in quote.groups] == [36, 30, 30]
    assert [group.serial_number for group in quote.groups] == [
        "AA211564160057",
        "AA202564160017",
        None,
    ]
    assert all(
        sum(entry.amount.amount for entry in group.payment_schedule) == group.extended_price.amount
        for group in quote.groups
        if group.extended_price
    )


def test_customer_fixture_extracts_underlying_sku_occurrences() -> None:
    quote = CustomerPdfParser().parse(FIXTURE_PATH)

    assert len(quote.lines) == 12

    first = quote.lines[0]
    assert first.customer_group_id == "group-1"
    assert first.sku == "RS-HW-SVC-PE-S1"
    assert first.quantity == Decimal("1")
    assert first.unit_price is not None
    assert first.unit_price.amount == Decimal("5209.00")
    assert first.extended_price is not None
    assert first.extended_price.amount == Decimal("5209.00")
    assert first.serial_number == "AA211564160057"
    assert first.service_start_date == date(2026, 4, 27)
    assert first.service_end_date == date(2029, 4, 26)
    assert first.evidence
    assert first.evidence[0].source_kind == "pdf"
    assert first.evidence[0].page_number == 3
    assert first.evidence[0].pdf_bbox is not None

    repeated_hw = [
        line
        for line in quote.lines
        if line.customer_group_id == "group-3" and line.sku == "RS-HW-SVC-PE-S2"
    ]
    assert len(repeated_hw) == 3
    assert [line.extended_price.amount for line in repeated_hw if line.extended_price] == [
        Decimal("3573.00"),
        Decimal("3573.00"),
        Decimal("3422.00"),
    ]

    repeated_bt = [line for line in quote.lines if line.sku == "RS-BT-FE-PE-PA"]
    assert len(repeated_bt) == 4
    assert [line.customer_group_id for line in repeated_bt] == [
        "group-1",
        "group-2",
        "group-3",
        "group-3",
    ]


def test_customer_child_lines_have_inherited_group_coverage_and_serial_evidence() -> None:
    quote = CustomerPdfParser().parse(FIXTURE_PATH)

    first = quote.lines[0]
    assert first.service_start_date == date(2026, 4, 27)
    assert first.service_end_date == date(2029, 4, 26)
    assert first.serial_number == "AA211564160057"
    assert any(
        evidence.source_record_id == "customer:group-1:line-1:page-3:inherited-coverage"
        and "Inherited coverage" in (evidence.notes or "")
        for evidence in first.evidence
    )
    assert any(
        evidence.source_record_id == "customer:group-1:line-1:page-3:inherited-serial"
        and "Inherited serial" in (evidence.notes or "")
        for evidence in first.evidence
    )

    third_group_line = next(
        line for line in quote.lines if line.id == "customer:group-3:line-1:page-5"
    )
    assert third_group_line.service_start_date == date(2026, 10, 29)
    assert third_group_line.service_end_date == date(2029, 4, 26)
    assert third_group_line.serial_number is None
    assert any(
        evidence.source_record_id == "customer:group-3:line-1:page-5:inherited-coverage"
        for evidence in third_group_line.evidence
    )
    assert not any(
        evidence.source_record_id == "customer:group-3:line-1:page-5:inherited-serial"
        for evidence in third_group_line.evidence
    )


def test_customer_fixture_extracts_terms_with_pdf_evidence() -> None:
    quote = CustomerPdfParser().parse(FIXTURE_PATH)

    assert len(quote.terms) >= 4
    assert any("rubrik.com/legal" in term.value for term in quote.terms)
    assert any("If Customer consumes in excess" in term.value for term in quote.terms)
    assert all(term.evidence for term in quote.terms)
    assert {term.evidence[0].source_kind for term in quote.terms} == {"pdf"}


def test_customer_normalized_summary_is_json_ready() -> None:
    summary = normalized_summary(CustomerPdfParser().parse(FIXTURE_PATH))

    assert summary["quote_number"] == "20260318.1316"
    assert summary["revision"] == "03"
    assert summary["grand_total"] == "462830.98"
    assert summary["group_count"] == 3
    assert summary["line_count"] == 12
    assert [group["group_total"] for group in summary["groups"]] == [
        "75619.00",
        "159223.98",
        "227988.00",
    ]


def test_non_pdf_input_raises_parse_error(tmp_path: Path) -> None:
    bad_path = tmp_path / "not-a-pdf.pdf"
    bad_path.write_text("not actually a PDF")

    with pytest.raises(ParseError, match="Could not open customer PDF document"):
        CustomerPdfParser().parse(bad_path)


def test_pdf_missing_quote_metadata_raises_parse_error(tmp_path: Path) -> None:
    pdf_path = tmp_path / "missing-metadata.pdf"
    document = pymupdf.open()
    page = document.new_page()
    page.insert_text((72, 72), "Sales Quote without recognizable metadata")
    document.save(pdf_path)
    document.close()

    with pytest.raises(ParseError, match="Customer quote number and revision were not found"):
        CustomerPdfParser().parse(pdf_path)


def test_pdf_missing_grand_total_raises_parse_error(tmp_path: Path) -> None:
    pdf_path = tmp_path / "missing-grand-total.pdf"
    document = pymupdf.open()
    page = document.new_page()
    page.insert_text(
        (72, 72),
        (
            "Quote #: 20260318.1316 Rev 03\n"
            "Date: Friday, April 10, 2026\n"
            "Prices are NOT valid after Thursday, April 30, 2026"
        ),
    )
    document.save(pdf_path)
    document.close()

    with pytest.raises(ParseError, match="Customer quote grand total was not found"):
        CustomerPdfParser().parse(pdf_path)
