from __future__ import annotations

from datetime import date
from decimal import Decimal
from pathlib import Path

from quote_verifier.matching import build_match_plan
from quote_verifier.models import (
    ConfidenceBand,
    CustomerGroup,
    CustomerQuote,
    DistributorQuote,
    Money,
    QuoteLine,
    SourceEvidence,
)


def money(value: str) -> Money:
    return Money(amount=value)


def evidence(record_id: str, kind: str) -> SourceEvidence:
    return SourceEvidence(source_kind="derived", source_record_id=f"{kind}:{record_id}")


def distributor_line(
    line_id: str,
    *,
    sku: str,
    description: str = "Rubrik Premium Support",
    quantity: str = "1",
    start: date = date(2026, 1, 1),
    end: date = date(2026, 12, 31),
    serial: str | None = None,
    list_unit: str = "100.00",
    list_ext: str = "100.00",
    reseller_unit: str = "80.00",
    reseller_ext: str = "80.00",
) -> QuoteLine:
    return QuoteLine(
        id=f"d-{line_id}",
        source_record_id=f"dist-{line_id}",
        line_number=line_id,
        sku=sku,
        description=description,
        quantity=quantity,
        list_unit_price=money(list_unit),
        list_extended_price=money(list_ext),
        reseller_unit_price=money(reseller_unit),
        reseller_extended_price=money(reseller_ext),
        service_start_date=start,
        service_end_date=end,
        serial_number=serial,
        evidence=[evidence(line_id, "dist")],
    )


def customer_line(
    line_id: str,
    *,
    sku: str,
    description: str = "Rubrik Premium Support",
    quantity: str = "1",
    start: date = date(2026, 1, 1),
    end: date = date(2026, 12, 31),
    serial: str | None = None,
    group_id: str | None = None,
    unit: str = "100.00",
    ext: str = "100.00",
) -> QuoteLine:
    return QuoteLine(
        id=f"c-{line_id}",
        source_record_id=f"cust-{line_id}",
        customer_group_id=group_id,
        line_number=line_id,
        sku=sku,
        description=description,
        quantity=quantity,
        unit_price=money(unit),
        extended_price=money(ext),
        service_start_date=start,
        service_end_date=end,
        serial_number=serial,
        evidence=[evidence(line_id, "cust")],
    )


def distributor_quote(lines: list[QuoteLine]) -> DistributorQuote:
    return DistributorQuote(
        document_path=Path("distributor.xls"),
        quote_number="D-1",
        lines=lines,
    )


def customer_quote(
    lines: list[QuoteLine],
    groups: list[CustomerGroup] | None = None,
) -> CustomerQuote:
    return CustomerQuote(
        document_path=Path("customer.pdf"),
        quote_number="C-1",
        lines=lines,
        groups=groups or [],
        grand_total=money(str(sum(line.extended_price.amount for line in lines))),
    )


def group(group_id: str, lines: list[QuoteLine], total: str = "200.00") -> CustomerGroup:
    return CustomerGroup(
        id=group_id,
        source_record_id=f"customer:{group_id}",
        name=f"Coverage dates 1/1/2026 - 12/31/2026 {group_id}",
        ordering=1,
        extended_price=money(total),
        coverage_start_date=date(2026, 1, 1),
        coverage_end_date=date(2026, 12, 31),
        product_lines=lines,
        evidence=[evidence(group_id, "group")],
    )


def test_simple_exact_match_is_high_confidence_deterministic() -> None:
    source = distributor_line("1", sku="RS-A", serial="SN1")
    customer = customer_line("1", sku="RS-A", serial="SN1")

    plan = build_match_plan(distributor_quote([source]), customer_quote([customer]))

    assert len(plan.match_results) == 1
    assert plan.match_results[0].confidence_band is ConfidenceBand.HIGH
    assert plan.match_results[0].customer_line_id == "c-1"
    assert plan.match_results[0].distributor_line_ids == ["d-1"]
    assert plan.candidate_matches[0].requires_llm is False


def test_repeated_identical_sku_occurrences_remain_ambiguous_multiset_members() -> None:
    sources = [distributor_line("1", sku="RS-A"), distributor_line("2", sku="RS-A")]
    customers = [customer_line("1", sku="RS-A"), customer_line("2", sku="RS-A")]

    plan = build_match_plan(distributor_quote(sources), customer_quote(customers))

    assert plan.match_results == []
    ambiguous = [candidate for candidate in plan.candidate_matches if candidate.requires_llm]
    assert len(ambiguous) == 2
    assert all(candidate.confidence_band is ConfidenceBand.MEDIUM for candidate in ambiguous)
    assert all(candidate.distributor_line_ids == ["d-1", "d-2"] for candidate in ambiguous)
    assert sorted(plan.unmatched_customer_line_ids) == ["c-1", "c-2"]


def test_same_sku_different_dates_matches_compatible_occurrence_and_marks_conflict() -> None:
    old_source = distributor_line("old", sku="RS-A", start=date(2025, 1, 1))
    current_source = distributor_line("current", sku="RS-A", start=date(2026, 1, 1))
    customer = customer_line("1", sku="RS-A", start=date(2026, 1, 1))

    plan = build_match_plan(
        distributor_quote([old_source, current_source]),
        customer_quote([customer]),
    )

    assert len(plan.match_results) == 1
    assert plan.match_results[0].distributor_line_ids == ["d-current"]
    assert any(
        "coverage_start_date_conflict" in candidate.contradictions
        for candidate in plan.contradictions
    )
    assert all(candidate.requires_llm is False for candidate in plan.contradictions)


def test_same_sku_different_serial_number_is_hard_contradiction() -> None:
    wrong_source = distributor_line("wrong", sku="RS-A", serial="SN-WRONG")
    right_source = distributor_line("right", sku="RS-A", serial="SN-RIGHT")
    customer = customer_line("1", sku="RS-A", serial="SN-RIGHT")

    plan = build_match_plan(
        distributor_quote([wrong_source, right_source]),
        customer_quote([customer]),
    )

    assert len(plan.match_results) == 1
    assert plan.match_results[0].distributor_line_ids == ["d-right"]
    assert any(
        "serial_number_conflict" in candidate.contradictions
        for candidate in plan.contradictions
    )
    assert all(candidate.requires_llm is False for candidate in plan.contradictions)


def test_bundle_candidate_describes_group_totals_and_source_set() -> None:
    source_a = distributor_line("1", sku="RS-A", reseller_ext="80.00")
    source_b = distributor_line("2", sku="RS-B", reseller_ext="70.00")
    customer_a = customer_line("1", sku="RS-A", group_id="group-1", ext="100.00")
    customer_b = customer_line("2", sku="RS-B", group_id="group-1", ext="100.00")
    customer_group = group("group-1", [customer_a, customer_b], total="200.00")

    plan = build_match_plan(
        distributor_quote([source_a, source_b]),
        customer_quote([customer_a, customer_b], groups=[customer_group]),
    )

    bundle = next(
        candidate
        for candidate in plan.candidate_matches
        if candidate.id.startswith("candidate:bundle:group-1")
    )
    assert bundle.requires_llm is True
    assert bundle.confidence_band is ConfidenceBand.MEDIUM
    assert bundle.customer_line_ids == ["c-1", "c-2"]
    assert bundle.distributor_line_ids == ["d-1", "d-2"]
    assert bundle.candidate_source_total is not None
    assert bundle.candidate_source_total.amount == Decimal("150.00")
    assert bundle.candidate_customer_total is not None
    assert bundle.candidate_customer_total.amount == Decimal("200.00")
    assert bundle.description_similarities


def test_missing_source_line_leaves_customer_line_unmatched() -> None:
    customer = customer_line("1", sku="RS-MISSING")

    plan = build_match_plan(distributor_quote([]), customer_quote([customer]))

    assert plan.match_results == []
    assert plan.candidate_matches == []
    assert plan.unmatched_customer_line_ids == ["c-1"]


def test_extra_customer_line_is_not_hidden_by_other_exact_match() -> None:
    source = distributor_line("1", sku="RS-A")
    customer_a = customer_line("1", sku="RS-A")
    customer_extra = customer_line("2", sku="RS-EXTRA")

    plan = build_match_plan(
        distributor_quote([source]),
        customer_quote([customer_a, customer_extra]),
    )

    assert len(plan.match_results) == 1
    assert plan.unmatched_customer_line_ids == ["c-2"]


def test_fuzzy_description_with_incompatible_sku_is_blocked_from_llm() -> None:
    source = distributor_line("1", sku="RS-A", description="Rubrik Foundation Premium Support")
    customer = customer_line("1", sku="RS-B", description="Rubrik Foundation Premium Support")

    plan = build_match_plan(distributor_quote([source]), customer_quote([customer]))

    assert plan.match_results == []
    assert len(plan.contradictions) == 1
    assert plan.contradictions[0].requires_llm is False
    assert plan.contradictions[0].contradictions == ["incompatible_sku"]


def test_identical_totals_alone_do_not_create_match_candidate() -> None:
    source = distributor_line("1", sku="RS-A", description="Alpha product", reseller_ext="100.00")
    customer = customer_line("1", sku="RS-B", description="Unrelated beta service", ext="100.00")

    plan = build_match_plan(distributor_quote([source]), customer_quote([customer]))

    assert plan.match_results == []
    assert plan.candidate_matches == []
    assert plan.unmatched_customer_line_ids == ["c-1"]
