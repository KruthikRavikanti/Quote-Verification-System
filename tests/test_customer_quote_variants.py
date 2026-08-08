from __future__ import annotations

from copy import deepcopy
from datetime import date
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path

import pytest

from quote_verifier.models import (
    CustomerQuote,
    DistributorQuote,
    Money,
    QuoteLine,
    Verdict,
)
from quote_verifier.parsers.customer import CustomerPdfParser
from quote_verifier.parsers.distributor import DistributorXlsParser
from quote_verifier.report import failures_for, warnings_for
from quote_verifier.verifier import QuoteVerifier

DISTRIBUTOR_FIXTURE = Path(
    "data/raw/SWS16504843-V4-DYNAMIX GROUP INC_Customer A_RUBRIK_Q-846785_032026 - "
    "coterm 10.28.2029.xls"
)
CUSTOMER_FIXTURE = Path("data/raw/SAMPLE - Customer Quote Rev 03.pdf")
CENT = Decimal("0.01")


@pytest.fixture(scope="module")
def parsed_fixture() -> tuple[DistributorQuote, CustomerQuote]:
    return (
        DistributorXlsParser().parse(DISTRIBUTOR_FIXTURE),
        CustomerPdfParser().parse(CUSTOMER_FIXTURE),
    )


def fixture_variant(
    parsed_fixture: tuple[DistributorQuote, CustomerQuote],
) -> tuple[DistributorQuote, CustomerQuote]:
    distributor, customer = parsed_fixture
    return deepcopy(distributor), deepcopy(customer)


def verify(distributor: DistributorQuote, customer: CustomerQuote):
    return QuoteVerifier().verify(distributor_quote=distributor, customer_quote=customer)


def money(amount: Decimal | str) -> Money:
    return Money(amount=quantize(amount))


def quantize(amount: Decimal | str) -> Decimal:
    return Decimal(amount).quantize(CENT, rounding=ROUND_HALF_UP)


def line_by_id(customer: CustomerQuote, line_id: str) -> QuoteLine:
    return next(line for line in customer.lines if line.id == line_id)


def matched_source_by_customer_id(
    distributor: DistributorQuote,
    customer: CustomerQuote,
) -> dict[str, QuoteLine]:
    report = verify(distributor, customer)
    source_by_id = {line.id: line for line in distributor.lines}
    return {
        match.customer_line_id: source_by_id[match.distributor_line_ids[0]]
        for match in report.match_results
        if match.customer_line_id and len(match.distributor_line_ids) == 1
    }


def set_customer_unit_price(line: QuoteLine, unit_price: Decimal | str) -> None:
    amount = quantize(unit_price)
    quantity = line.quantity or Decimal("0")
    line.unit_price = money(amount)
    line.extended_price = money(quantity * amount)


def sync_group_lines(customer: CustomerQuote) -> None:
    current_lines = {line.id: line for line in customer.lines}
    for group in customer.groups:
        group.product_lines = [
            current_lines[line.id]
            for line in group.product_lines
            if line.id in current_lines
        ]


def recalculate_customer_totals(customer: CustomerQuote) -> None:
    sync_group_lines(customer)
    for group in customer.groups:
        detail_total = sum(
            (
                line.extended_price.amount
                for line in group.product_lines
                if line.extended_price is not None
            ),
            Decimal("0.00"),
        ).quantize(CENT, rounding=ROUND_HALF_UP)
        group.extended_price = money(detail_total)
        if group.payment_schedule:
            group.payment_schedule[0].amount = money(detail_total)
            for entry in group.payment_schedule[1:]:
                entry.amount = money("0.00")
    customer.payment_schedule = [
        entry for group in customer.groups for entry in group.payment_schedule
    ]
    grand_total = sum(
        (
            group.extended_price.amount
            for group in customer.groups
            if group.extended_price is not None
        ),
        Decimal("0.00"),
    ).quantize(CENT, rounding=ROUND_HALF_UP)
    customer.grand_total = money(grand_total)


def test_baseline_fixture_variant_is_safe(
    parsed_fixture: tuple[DistributorQuote, CustomerQuote],
) -> None:
    distributor, customer = fixture_variant(parsed_fixture)

    report = verify(distributor, customer)

    assert report.verdict is Verdict.SAFE_TO_SEND
    assert failures_for(report) == []
    assert report.match_coverage["mapped_line_count"] == 12


def test_customer_unit_price_equal_to_msrp_is_allowed(
    parsed_fixture: tuple[DistributorQuote, CustomerQuote],
) -> None:
    distributor, customer = fixture_variant(parsed_fixture)
    source_by_customer_id = matched_source_by_customer_id(distributor, customer)
    target = line_by_id(customer, "customer:group-1:line-1:page-3")
    source = source_by_customer_id[target.id]

    set_customer_unit_price(target, source.list_unit_price.amount)
    recalculate_customer_totals(customer)

    report = verify(distributor, customer)

    assert report.verdict is Verdict.SAFE_TO_SEND
    assert not any(rule.id == "pricing.msrp" for rule in failures_for(report))


def test_customer_unit_price_one_cent_above_msrp_fails(
    parsed_fixture: tuple[DistributorQuote, CustomerQuote],
) -> None:
    distributor, customer = fixture_variant(parsed_fixture)
    source_by_customer_id = matched_source_by_customer_id(distributor, customer)
    target = line_by_id(customer, "customer:group-1:line-1:page-3")
    source = source_by_customer_id[target.id]

    set_customer_unit_price(target, source.list_unit_price.amount + Decimal("0.01"))
    recalculate_customer_totals(customer)

    report = verify(distributor, customer)

    assert report.verdict is Verdict.DO_NOT_SEND
    assert any(rule.id == "pricing.msrp" for rule in failures_for(report))


def test_all_customer_lines_at_msrp_fails_overall_margin_even_without_msrp_overage(
    parsed_fixture: tuple[DistributorQuote, CustomerQuote],
) -> None:
    distributor, customer = fixture_variant(parsed_fixture)
    source_by_customer_id = matched_source_by_customer_id(distributor, customer)
    for customer_line in customer.lines:
        source = source_by_customer_id[customer_line.id]
        set_customer_unit_price(customer_line, source.list_unit_price.amount)
    recalculate_customer_totals(customer)

    report = verify(distributor, customer)

    assert report.verdict is Verdict.DO_NOT_SEND
    assert any(rule.id == "margin.overall" for rule in failures_for(report))
    assert not any(rule.id == "pricing.msrp" for rule in failures_for(report))


def test_discounted_customer_quote_below_five_percent_margin_fails(
    parsed_fixture: tuple[DistributorQuote, CustomerQuote],
) -> None:
    distributor, customer = fixture_variant(parsed_fixture)
    for customer_line in customer.lines:
        assert customer_line.unit_price is not None
        set_customer_unit_price(customer_line, customer_line.unit_price.amount * Decimal("0.94"))
    recalculate_customer_totals(customer)

    report = verify(distributor, customer)

    assert report.verdict is Verdict.DO_NOT_SEND
    assert any(rule.id == "margin.overall" for rule in failures_for(report))


def test_customer_line_arithmetic_one_cent_off_fails(
    parsed_fixture: tuple[DistributorQuote, CustomerQuote],
) -> None:
    distributor, customer = fixture_variant(parsed_fixture)
    target = line_by_id(customer, "customer:group-1:line-1:page-3")
    assert target.extended_price is not None

    target.extended_price = money(target.extended_price.amount + Decimal("0.01"))

    report = verify(distributor, customer)

    assert report.verdict is Verdict.DO_NOT_SEND
    assert any(
        rule.id.startswith(f"arithmetic.customer.{target.id}.customer")
        for rule in failures_for(report)
    )


def test_customer_group_total_one_cent_off_fails(
    parsed_fixture: tuple[DistributorQuote, CustomerQuote],
) -> None:
    distributor, customer = fixture_variant(parsed_fixture)
    group = customer.groups[0]
    assert group.extended_price is not None

    group.extended_price = money(group.extended_price.amount + Decimal("0.01"))

    report = verify(distributor, customer)

    assert report.verdict is Verdict.DO_NOT_SEND
    assert any(
        rule.id == f"arithmetic.customer.group.{group.id}.detail"
        for rule in failures_for(report)
    )


def test_customer_billing_schedule_one_cent_off_fails(
    parsed_fixture: tuple[DistributorQuote, CustomerQuote],
) -> None:
    distributor, customer = fixture_variant(parsed_fixture)
    group = customer.groups[0]
    group.payment_schedule[0].amount = money(
        group.payment_schedule[0].amount.amount + Decimal("0.01")
    )

    report = verify(distributor, customer)

    assert report.verdict is Verdict.DO_NOT_SEND
    assert any(
        rule.id == f"arithmetic.customer.group.{group.id}.billing"
        for rule in failures_for(report)
    )


def test_customer_grand_total_one_cent_off_fails(
    parsed_fixture: tuple[DistributorQuote, CustomerQuote],
) -> None:
    distributor, customer = fixture_variant(parsed_fixture)
    assert customer.grand_total is not None

    customer.grand_total = money(customer.grand_total.amount + Decimal("0.01"))

    report = verify(distributor, customer)

    assert report.verdict is Verdict.DO_NOT_SEND
    assert any(rule.id == "arithmetic.customer.grand_total" for rule in failures_for(report))


def test_customer_quote_date_after_distributor_expiration_fails(
    parsed_fixture: tuple[DistributorQuote, CustomerQuote],
) -> None:
    distributor, customer = fixture_variant(parsed_fixture)
    customer.quote_date = date(2026, 5, 1)

    report = verify(distributor, customer)

    assert report.verdict is Verdict.DO_NOT_SEND
    assert any(
        rule.id == "date.customer_created_within_source_validity"
        for rule in failures_for(report)
    )


def test_customer_valid_through_after_distributor_expiration_fails(
    parsed_fixture: tuple[DistributorQuote, CustomerQuote],
) -> None:
    distributor, customer = fixture_variant(parsed_fixture)
    customer.price_valid_until = date(2026, 5, 1)

    report = verify(distributor, customer)

    assert report.verdict is Verdict.DO_NOT_SEND
    assert any(rule.id == "date.customer_validity_window" for rule in failures_for(report))


def test_customer_coverage_start_mismatch_fails(
    parsed_fixture: tuple[DistributorQuote, CustomerQuote],
) -> None:
    distributor, customer = fixture_variant(parsed_fixture)
    target = line_by_id(customer, "customer:group-1:line-1:page-3")
    target.service_start_date = date(2026, 4, 28)

    report = verify(distributor, customer)

    assert report.verdict is Verdict.DO_NOT_SEND
    assert any(rule.id == "coverage_dates.matched" for rule in failures_for(report))


def test_customer_coverage_end_mismatch_fails(
    parsed_fixture: tuple[DistributorQuote, CustomerQuote],
) -> None:
    distributor, customer = fixture_variant(parsed_fixture)
    target = line_by_id(customer, "customer:group-1:line-1:page-3")
    target.service_end_date = date(2029, 4, 27)

    report = verify(distributor, customer)

    assert report.verdict is Verdict.DO_NOT_SEND
    assert any(rule.id == "coverage_dates.matched" for rule in failures_for(report))


def test_customer_serial_mismatch_fails(
    parsed_fixture: tuple[DistributorQuote, CustomerQuote],
) -> None:
    distributor, customer = fixture_variant(parsed_fixture)
    target = line_by_id(customer, "customer:group-1:line-1:page-3")
    target.serial_number = "DIFFERENT-SERIAL"

    report = verify(distributor, customer)

    assert report.verdict is Verdict.DO_NOT_SEND
    assert any(rule.id == "serial_numbers.compatible" for rule in failures_for(report))


def test_customer_quantity_mismatch_fails(
    parsed_fixture: tuple[DistributorQuote, CustomerQuote],
) -> None:
    distributor, customer = fixture_variant(parsed_fixture)
    target = line_by_id(customer, "customer:group-1:line-1:page-3")
    target.quantity = Decimal("2")
    assert target.unit_price is not None
    target.extended_price = money(target.unit_price.amount * target.quantity)
    recalculate_customer_totals(customer)

    report = verify(distributor, customer)

    assert report.verdict is Verdict.DO_NOT_SEND
    assert any(
        "quantity_conflict" in rule.message or rule.id == "sku_quantity.matched"
        for rule in failures_for(report)
    )


def test_missing_customer_line_produces_review_required(
    parsed_fixture: tuple[DistributorQuote, CustomerQuote],
) -> None:
    distributor, customer = fixture_variant(parsed_fixture)
    removed_id = "customer:group-1:line-1:page-3"
    customer.lines = [line for line in customer.lines if line.id != removed_id]
    recalculate_customer_totals(customer)

    report = verify(distributor, customer)

    assert report.verdict is Verdict.REVIEW_REQUIRED
    assert report.match_coverage["unresolved_distributor_line_count"] == 1
    assert any(rule.id == "mapping.coverage" for rule in warnings_for(report))


def test_extra_unknown_customer_line_produces_review_required(
    parsed_fixture: tuple[DistributorQuote, CustomerQuote],
) -> None:
    distributor, customer = fixture_variant(parsed_fixture)
    extra = deepcopy(customer.lines[0])
    extra.id = "customer:extra:unknown-line"
    extra.source_record_id = "customer:extra:unknown-line"
    extra.line_number = "EXTRA"
    extra.sku = "RS-NOT-IN-DISTRIBUTOR"
    extra.description = "Unexpected customer-only SKU"
    extra.quantity = Decimal("1")
    extra.unit_price = money("100.00")
    extra.extended_price = money("100.00")
    extra.customer_group_id = customer.groups[0].id
    customer.lines.append(extra)
    customer.groups[0].product_lines.append(extra)
    recalculate_customer_totals(customer)

    report = verify(distributor, customer)

    assert report.verdict is Verdict.REVIEW_REQUIRED
    assert report.match_coverage["unresolved_customer_line_count"] == 1
    assert any(rule.id == "mapping.coverage" for rule in warnings_for(report))


def test_sku_and_serial_normalization_tolerates_case_and_spacing(
    parsed_fixture: tuple[DistributorQuote, CustomerQuote],
) -> None:
    distributor, customer = fixture_variant(parsed_fixture)
    target = line_by_id(customer, "customer:group-1:line-1:page-3")
    target.sku = f"  {target.sku.lower()}  "
    assert target.serial_number is not None
    target.serial_number = f"  {target.serial_number.lower()}  "

    report = verify(distributor, customer)

    assert report.verdict is Verdict.SAFE_TO_SEND
    assert report.match_coverage["mapped_line_count"] == 12


def test_large_description_change_does_not_block_strong_identifier_match(
    parsed_fixture: tuple[DistributorQuote, CustomerQuote],
) -> None:
    distributor, customer = fixture_variant(parsed_fixture)
    target = line_by_id(customer, "customer:group-1:line-1:page-3")
    target.description = "Customer-facing bundled renewal wording with very different prose"

    report = verify(distributor, customer)

    assert report.verdict is Verdict.SAFE_TO_SEND
    assert report.match_coverage["mapped_line_count"] == 12


def test_duplicate_sku_occurrences_remain_independent_in_real_fixture(
    parsed_fixture: tuple[DistributorQuote, CustomerQuote],
) -> None:
    distributor, customer = fixture_variant(parsed_fixture)

    report = verify(distributor, customer)

    bt_matches = [
        match
        for match in report.match_results
        if line_by_id(customer, match.customer_line_id).sku == "RS-BT-FE-PE-PA"
    ]
    assert len(bt_matches) == 4
    assert len({match.customer_line_id for match in bt_matches}) == 4
    assert len({match.distributor_line_ids[0] for match in bt_matches}) == 4
