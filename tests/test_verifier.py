from __future__ import annotations

from copy import deepcopy
from datetime import date
from decimal import Decimal
from pathlib import Path

from quote_verifier.adjudicator import (
    AdjudicationOutcome,
    AdjudicationResolution,
    LLMAdjudication,
    RecommendedAction,
)
from quote_verifier.models import (
    AdjudicationDecision,
    CustomerGroup,
    CustomerQuote,
    DistributorQuote,
    Money,
    QuoteLine,
    RuleStatus,
    SourceEvidence,
    Verdict,
)
from quote_verifier.report import failures_for, normalized_report_summary, warnings_for
from quote_verifier.verifier import QuoteVerifier

DISTRIBUTOR_FIXTURE = Path(
    "data/raw/SWS16504843-V4-DYNAMIX GROUP INC_Customer A_RUBRIK_Q-846785_032026 - "
    "coterm 10.28.2029.xls"
)
CUSTOMER_FIXTURE = Path("data/raw/SAMPLE - Customer Quote Rev 03.pdf")


def rule_by_id(rules: list[object], rule_id: str):
    return next(rule for rule in rules if rule.id == rule_id)


def money(value: str) -> Money:
    return Money(amount=value)


def evidence(record_id: str) -> SourceEvidence:
    return SourceEvidence(
        source_kind="derived",
        source_record_id=record_id,
        original_text=record_id,
    )


def distributor_line(
    line_id: str,
    *,
    sku: str | None = "RS-A",
    description: str | None = None,
    quantity: str = "1",
    list_unit: str = "120.00",
    list_ext: str | None = None,
    reseller_unit: str = "90.00",
    reseller_ext: str | None = None,
    start: date = date(2026, 5, 1),
    end: date = date(2027, 4, 30),
    serial: str | None = "SN-1",
) -> QuoteLine:
    list_ext = list_ext or str((Decimal(quantity) * Decimal(list_unit)).quantize(Decimal("0.01")))
    reseller_ext = reseller_ext or str(
        (Decimal(quantity) * Decimal(reseller_unit)).quantize(Decimal("0.01"))
    )
    return QuoteLine(
        id=f"d-{line_id}",
        source_record_id=f"dist-{line_id}",
        line_number=line_id,
        sku=sku,
        description=description or f"{sku} distributor subscription",
        quantity=quantity,
        list_unit_price=money(list_unit),
        list_extended_price=money(list_ext),
        reseller_unit_price=money(reseller_unit),
        reseller_extended_price=money(reseller_ext),
        service_start_date=start,
        service_end_date=end,
        serial_number=serial,
        evidence=[evidence(f"dist:{line_id}")],
    )


def customer_line(
    line_id: str,
    *,
    sku: str | None = "RS-A",
    description: str | None = None,
    quantity: str = "1",
    unit: str = "100.00",
    ext: str | None = None,
    start: date = date(2026, 5, 1),
    end: date = date(2027, 4, 30),
    serial: str | None = "SN-1",
    group_id: str = "g-1",
) -> QuoteLine:
    ext = ext or str((Decimal(quantity) * Decimal(unit)).quantize(Decimal("0.01")))
    return QuoteLine(
        id=f"c-{line_id}",
        source_record_id=f"cust-{line_id}",
        customer_group_id=group_id,
        line_number=line_id,
        sku=sku,
        description=description or f"{sku} customer subscription",
        quantity=quantity,
        unit_price=money(unit),
        extended_price=money(ext),
        service_start_date=start,
        service_end_date=end,
        serial_number=serial,
        evidence=[evidence(f"cust:{line_id}")],
    )


def distributor_quote(
    lines: list[QuoteLine],
    *,
    generated: date = date(2026, 4, 1),
    expires: date = date(2026, 4, 30),
) -> DistributorQuote:
    list_total = sum(line.list_extended_price.amount for line in lines if line.list_extended_price)
    reseller_total = sum(
        line.reseller_extended_price.amount for line in lines if line.reseller_extended_price
    )
    return DistributorQuote(
        document_path=Path("distributor.xls"),
        quote_number="D-1",
        quote_generation_date=generated,
        quote_expiration_date=expires,
        contract_start_date=date(2026, 5, 1),
        contract_end_date=date(2027, 4, 30),
        lines=lines,
        total_list_price=money(str(list_total)),
        total_reseller_price=money(str(reseller_total)),
        evidence=[evidence("dist:quote")],
    )


def customer_group(group_id: str, lines: list[QuoteLine]) -> CustomerGroup:
    total = sum(line.extended_price.amount for line in lines if line.extended_price)
    return CustomerGroup(
        id=group_id,
        source_record_id=f"cust:{group_id}",
        name=f"Customer group {group_id}",
        ordering=1,
        extended_price=money(str(total)),
        coverage_start_date=date(2026, 5, 1),
        coverage_end_date=date(2027, 4, 30),
        product_lines=lines,
        evidence=[evidence(f"cust:{group_id}")],
    )


def customer_quote(
    lines: list[QuoteLine],
    *,
    quote_date: date = date(2026, 4, 10),
    valid_until: date = date(2026, 4, 30),
    grand_total: str | None = None,
) -> CustomerQuote:
    total = sum(line.extended_price.amount for line in lines if line.extended_price)
    return CustomerQuote(
        document_path=Path("customer.pdf"),
        quote_number="C-1",
        revision="01",
        quote_date=quote_date,
        price_valid_until=valid_until,
        groups=[customer_group("g-1", lines)],
        lines=lines,
        grand_total=money(grand_total or str(total)),
        evidence=[evidence("cust:quote")],
    )


def verify(
    source_lines: list[QuoteLine],
    customer_lines: list[QuoteLine],
    *,
    source_quote_date: date = date(2026, 4, 1),
    source_expiration: date = date(2026, 4, 30),
    customer_quote_date: date = date(2026, 4, 10),
    customer_valid_until: date = date(2026, 4, 30),
):
    return QuoteVerifier().verify(
        distributor_quote=distributor_quote(
            source_lines,
            generated=source_quote_date,
            expires=source_expiration,
        ),
        customer_quote=customer_quote(
            customer_lines,
            quote_date=customer_quote_date,
            valid_until=customer_valid_until,
        ),
    )


def test_fixture_verifies_safe_to_send_with_expected_financials() -> None:
    report = QuoteVerifier().verify_files(
        distributor_path=DISTRIBUTOR_FIXTURE,
        customer_path=CUSTOMER_FIXTURE,
    )

    assert report.verdict is Verdict.SAFE_TO_SEND
    assert report.customer_sell is not None
    assert report.customer_sell.amount == Decimal("462830.98")
    assert report.distributor_cost is not None
    assert report.distributor_cost.amount == Decimal("416456.46")
    assert report.gross_profit is not None
    assert report.gross_profit.amount == Decimal("46374.52")
    assert report.overall_gross_margin == Decimal("0.1002")
    assert report.match_coverage["source_line_count"] == 12
    assert report.match_coverage["customer_line_count"] == 12
    assert report.match_coverage["customer_group_count"] == 3
    assert report.match_coverage["mapped_line_count"] == 12
    assert report.match_coverage["unresolved_customer_line_count"] == 0
    assert report.match_coverage["unresolved_distributor_line_count"] == 0
    assert report.match_coverage["coverage_checked_count"] == 12
    assert report.match_coverage["coverage_matched_count"] == 12
    assert report.match_coverage["serial_applicable_count"] == 4
    assert report.match_coverage["serial_matched_count"] == 4
    coverage_rule = rule_by_id(report.rule_results, "coverage_dates.matched")
    serial_rule = rule_by_id(report.rule_results, "serial_numbers.compatible")
    sku_rule = rule_by_id(report.rule_results, "sku_quantity.matched")
    assert coverage_rule.status is RuleStatus.PASS
    assert coverage_rule.metadata == {"matched": 12, "total": 12}
    assert serial_rule.status is RuleStatus.PASS
    assert serial_rule.metadata == {"matched": 4, "total": 4}
    assert sku_rule.status is RuleStatus.PASS
    assert all(match.coverage_start_check is not None for match in report.match_results)
    assert all(match.coverage_end_check is not None for match in report.match_results)
    assert failures_for(report) == []
    warnings = warnings_for(report)
    assert len(warnings) == 1
    assert "RS-HW-SVC-PE-S3" in warnings[0].id or "0.00%" in warnings[0].message
    assert warnings[0].evidence


def test_overall_margin_below_five_percent_is_do_not_send() -> None:
    report = verify(
        [distributor_line("1", reseller_unit="98.00")],
        [customer_line("1", unit="100.00")],
    )

    assert report.verdict is Verdict.DO_NOT_SEND
    failures = failures_for(report)
    assert any(rule.id == "margin.overall" for rule in failures)
    assert all(rule.evidence for rule in failures)


def test_overall_margin_above_twenty_percent_is_do_not_send() -> None:
    report = verify(
        [distributor_line("1", reseller_unit="70.00")],
        [customer_line("1", unit="100.00")],
    )

    assert report.verdict is Verdict.DO_NOT_SEND
    assert any(rule.id == "margin.overall" for rule in failures_for(report))


def test_customer_unit_price_above_source_msrp_fails() -> None:
    report = verify(
        [distributor_line("1", list_unit="100.00", reseller_unit="90.00")],
        [customer_line("1", unit="110.00")],
    )

    assert report.verdict is Verdict.DO_NOT_SEND
    assert any(rule.id == "pricing.msrp" for rule in failures_for(report))


def test_customer_unit_price_exceeds_msrp_by_one_cent_is_do_not_send() -> None:
    report = verify(
        [distributor_line("1", list_unit="100.00", reseller_unit="90.00")],
        [customer_line("1", unit="100.01")],
    )

    assert report.verdict is Verdict.DO_NOT_SEND
    assert any(rule.id == "pricing.msrp" for rule in failures_for(report))


def test_overall_margin_just_below_five_percent_is_do_not_send() -> None:
    report = verify(
        [distributor_line("1", list_unit="20000.00", reseller_unit="9501.00")],
        [customer_line("1", unit="10000.00")],
    )

    assert report.verdict is Verdict.DO_NOT_SEND
    margin_rule = next(rule for rule in failures_for(report) if rule.id == "margin.overall")
    assert "4.99%" in margin_rule.message


def test_overall_margin_just_above_twenty_percent_is_do_not_send() -> None:
    report = verify(
        [distributor_line("1", list_unit="20000.00", reseller_unit="7999.00")],
        [customer_line("1", unit="10000.00")],
    )

    assert report.verdict is Verdict.DO_NOT_SEND
    margin_rule = next(rule for rule in failures_for(report) if rule.id == "margin.overall")
    assert "20.01%" in margin_rule.message


def test_customer_quote_created_after_source_expiration_fails_without_runtime_date() -> None:
    report = verify(
        [distributor_line("1")],
        [customer_line("1")],
        customer_quote_date=date(2026, 5, 1),
        customer_valid_until=date(2026, 4, 30),
    )

    assert report.verdict is Verdict.DO_NOT_SEND
    assert any(
        rule.id == "date.customer_created_within_source_validity"
        for rule in failures_for(report)
    )


def test_customer_validity_beyond_source_expiration_fails() -> None:
    report = verify(
        [distributor_line("1")],
        [customer_line("1")],
        customer_valid_until=date(2026, 5, 15),
    )

    assert report.verdict is Verdict.DO_NOT_SEND
    assert any(rule.id == "date.customer_validity_window" for rule in failures_for(report))


def test_customer_grand_total_differs_by_one_cent_is_do_not_send() -> None:
    source = [distributor_line("1", reseller_unit="90.00")]
    customer = [customer_line("1", unit="100.00")]
    report = QuoteVerifier().verify(
        distributor_quote=distributor_quote(source),
        customer_quote=customer_quote(customer, grand_total="100.01"),
    )

    assert report.verdict is Verdict.DO_NOT_SEND
    assert any(rule.id == "arithmetic.customer.grand_total" for rule in failures_for(report))
    assert any(rule.id == "arithmetic.customer.detail_total" for rule in failures_for(report))


def test_unresolved_mapping_is_review_required_not_financial_failure() -> None:
    report = verify(
        [distributor_line("1", sku="RS-A")],
        [customer_line("1", sku="RS-MISSING")],
    )

    assert report.verdict is Verdict.REVIEW_REQUIRED
    assert failures_for(report) == []
    assert any(rule.id == "mapping.coverage" for rule in warnings_for(report))


def test_missing_customer_sku_is_review_required_when_identity_is_unresolved() -> None:
    report = verify(
        [distributor_line("1", sku="RS-A")],
        [customer_line("1", sku=None)],
    )

    assert report.verdict is Verdict.REVIEW_REQUIRED
    assert failures_for(report) == []
    assert report.unresolved_match_ids


def test_duplicate_sku_occurrences_are_preserved_as_independent_matches() -> None:
    source_a = distributor_line("1", sku="RS-A", serial="SN-A")
    source_b = distributor_line("2", sku="RS-A", serial="SN-B")
    customer_a = customer_line("1", sku="RS-A", serial="SN-A")
    customer_b = customer_line("2", sku="RS-A", serial="SN-B")

    report = verify([source_a, source_b], [customer_a, customer_b])

    assert report.verdict is Verdict.SAFE_TO_SEND
    assert report.match_coverage["mapped_line_count"] == 2
    assert len(report.match_results) == 2
    assert {result.customer_line_id for result in report.match_results} == {"c-1", "c-2"}


def test_unavailable_llm_adjudication_is_displayed_as_review_warning() -> None:
    report = QuoteVerifier().verify(
        distributor_quote=distributor_quote([distributor_line("1", sku="RS-A")]),
        customer_quote=customer_quote([customer_line("1", sku="RS-MISSING")]),
        llm_outcomes=[
            AdjudicationOutcome(
                available=False,
                valid=False,
                resolution=AdjudicationResolution.UNAVAILABLE,
                model="qwen3:8b",
                semantic_adjudication_unavailable=True,
            )
        ],
    )

    assert report.verdict is Verdict.REVIEW_REQUIRED
    assert any(rule.id == "llm.semantic_unavailable" for rule in warnings_for(report))


def test_llm_cannot_approve_customer_line_above_msrp() -> None:
    source_a = distributor_line("1", sku="RS-A", list_unit="100.00", reseller_unit="90.00")
    source_b = distributor_line("2", sku="RS-A", list_unit="100.00", reseller_unit="90.00")
    customer = customer_line("1", sku="RS-A", unit="100.01")
    outcome = AdjudicationOutcome(
        available=True,
        valid=True,
        resolution=AdjudicationResolution.MAY_RESOLVE,
        effective_decision=AdjudicationDecision.MATCH,
        adjudication=LLMAdjudication(
            decision=AdjudicationDecision.MATCH,
            source_line_ids=["d-1"],
            customer_line_ids=["c-1"],
            customer_group_ids=[],
            confidence=0.95,
            reasoning_summary="The LLM says this ambiguous SKU occurrence is acceptable.",
            supporting_evidence_ids=["dist:1", "cust:1"],
            material_differences=[],
            assumptions=[],
            recommended_action=RecommendedAction.ACCEPT_MAPPING,
        ),
        model="qwen3:8b",
    )

    report = QuoteVerifier().verify(
        distributor_quote=distributor_quote([source_a, source_b]),
        customer_quote=customer_quote([customer]),
        llm_outcomes=[outcome],
    )

    assert report.verdict is Verdict.DO_NOT_SEND
    assert any(rule.id == "pricing.msrp" for rule in failures_for(report))


def test_individual_margin_outlier_warns_while_overall_margin_can_still_pass() -> None:
    source_a = distributor_line("1", sku="RS-A", reseller_unit="100.00", serial="SN-A")
    source_b = distributor_line("2", sku="RS-B", reseller_unit="80.00", serial="SN-B")
    customer_a = customer_line("1", sku="RS-A", unit="100.00", serial="SN-A")
    customer_b = customer_line("2", sku="RS-B", unit="100.00", serial="SN-B")

    report = verify([source_a, source_b], [customer_a, customer_b])

    assert report.verdict is Verdict.SAFE_TO_SEND
    assert any(rule.status is RuleStatus.WARNING for rule in warnings_for(report))
    assert any("0.00%" in rule.message for rule in warnings_for(report))
    assert not any(rule.status is RuleStatus.FAIL for rule in report.rule_results)


def test_coverage_date_conflict_is_material_mismatch() -> None:
    report = verify(
        [distributor_line("1", sku="RS-A", start=date(2026, 5, 1))],
        [customer_line("1", sku="RS-A", start=date(2026, 6, 1))],
    )

    assert report.verdict is Verdict.DO_NOT_SEND
    assert any(rule.id.startswith("mapping.contradiction") for rule in failures_for(report))
    coverage_rule = rule_by_id(failures_for(report), "coverage_dates.matched")
    assert coverage_rule.metadata == {"matched": 0, "total": 1}


def test_coverage_end_date_conflict_is_material_mismatch() -> None:
    report = verify(
        [distributor_line("1", sku="RS-A", end=date(2027, 4, 30))],
        [customer_line("1", sku="RS-A", end=date(2027, 5, 1))],
    )

    assert report.verdict is Verdict.DO_NOT_SEND
    coverage_rule = rule_by_id(failures_for(report), "coverage_dates.matched")
    assert coverage_rule.metadata == {"matched": 0, "total": 1}


def test_different_non_empty_serial_numbers_fail() -> None:
    report = verify(
        [distributor_line("1", sku="RS-A", serial="SOURCE-SN")],
        [customer_line("1", sku="RS-A", serial="CUSTOMER-SN")],
    )

    assert report.verdict is Verdict.DO_NOT_SEND
    serial_rule = rule_by_id(failures_for(report), "serial_numbers.compatible")
    assert serial_rule.metadata == {"matched": 0, "total": 1}


def test_identical_serial_numbers_pass() -> None:
    report = verify(
        [distributor_line("1", sku="RS-A", serial="same-sn")],
        [customer_line("1", sku="RS-A", serial=" SAME-SN ")],
    )

    assert report.verdict is Verdict.SAFE_TO_SEND
    serial_rule = rule_by_id(report.rule_results, "serial_numbers.compatible")
    assert serial_rule.status is RuleStatus.PASS
    assert serial_rule.metadata == {"matched": 1, "total": 1}


def test_missing_serial_number_is_warning_not_conflict() -> None:
    report = verify(
        [distributor_line("1", sku="RS-A", serial="SN-1")],
        [customer_line("1", sku="RS-A", serial=None)],
    )

    assert report.verdict is Verdict.REVIEW_REQUIRED
    serial_rule = rule_by_id(warnings_for(report), "serial_numbers.compatible")
    assert serial_rule.metadata["matched"] == 0
    assert serial_rule.metadata["total"] == 1
    assert not any(rule.id.startswith("mapping.contradiction") for rule in failures_for(report))


def test_repeated_skus_with_different_coverage_match_correct_source_occurrence() -> None:
    source_old = distributor_line(
        "1",
        sku="RS-A",
        list_unit="250.00",
        reseller_unit="90.00",
        start=date(2026, 5, 1),
        serial=None,
    )
    source_new = distributor_line(
        "2",
        sku="RS-A",
        list_unit="250.00",
        reseller_unit="90.00",
        start=date(2026, 6, 1),
        serial=None,
    )
    customer = customer_line("1", sku="RS-A", unit="200.00", start=date(2026, 6, 1), serial=None)

    report = verify([source_old, source_new], [customer])

    assert report.verdict is Verdict.REVIEW_REQUIRED
    matched = next(match for match in report.match_results if match.customer_line_id == "c-1")
    assert matched.distributor_line_ids == ["d-2"]
    assert matched.coverage_start_check is not None
    assert matched.coverage_start_check.status is RuleStatus.PASS


def test_ollama_cannot_override_proven_coverage_mismatch() -> None:
    source = distributor_line("1", sku="RS-A", start=date(2026, 5, 1))
    customer = customer_line("1", sku="RS-A", start=date(2026, 6, 1))
    outcome = AdjudicationOutcome(
        available=True,
        valid=True,
        resolution=AdjudicationResolution.MAY_RESOLVE,
        effective_decision=AdjudicationDecision.MATCH,
        adjudication=LLMAdjudication(
            decision=AdjudicationDecision.MATCH,
            source_line_ids=["d-1"],
            customer_line_ids=["c-1"],
            customer_group_ids=[],
            confidence=0.95,
            reasoning_summary="The LLM says the coverage date mismatch is acceptable.",
            supporting_evidence_ids=["dist:1", "cust:1"],
            material_differences=[],
            assumptions=[],
            recommended_action=RecommendedAction.ACCEPT_MAPPING,
        ),
        model="qwen3:8b",
    )

    report = QuoteVerifier().verify(
        distributor_quote=distributor_quote([source]),
        customer_quote=customer_quote([customer]),
        llm_outcomes=[outcome],
    )

    assert report.verdict is Verdict.DO_NOT_SEND
    assert report.match_results == []
    assert any(rule.id == "coverage_dates.matched" for rule in failures_for(report))


def test_bundle_adjudication_still_checks_each_source_line_dates() -> None:
    source_a = distributor_line("1", sku="RS-A", start=date(2026, 5, 1), serial=None)
    source_b = distributor_line("2", sku="RS-B", start=date(2026, 5, 1), serial=None)
    customer_a = customer_line("1", sku="RS-A", start=date(2026, 5, 1), serial=None)
    customer_b = customer_line("2", sku="RS-B", start=date(2026, 6, 1), serial=None)
    outcome = AdjudicationOutcome(
        available=True,
        valid=True,
        resolution=AdjudicationResolution.MAY_RESOLVE,
        effective_decision=AdjudicationDecision.BUNDLE_MATCH,
        adjudication=LLMAdjudication(
            decision=AdjudicationDecision.BUNDLE_MATCH,
            source_line_ids=["d-1", "d-2"],
            customer_line_ids=["c-1", "c-2"],
            customer_group_ids=["g-1"],
            confidence=0.95,
            reasoning_summary="The LLM says this is a bundle.",
            supporting_evidence_ids=["dist:1", "dist:2", "cust:1", "cust:2"],
            material_differences=[],
            assumptions=[],
            recommended_action=RecommendedAction.ACCEPT_MAPPING,
        ),
        model="qwen3:8b",
    )

    report = QuoteVerifier().verify(
        distributor_quote=distributor_quote([source_a, source_b]),
        customer_quote=customer_quote([customer_a, customer_b]),
        llm_outcomes=[outcome],
    )

    assert report.verdict is Verdict.DO_NOT_SEND
    coverage_rule = rule_by_id(failures_for(report), "coverage_dates.matched")
    assert coverage_rule.metadata == {"matched": 1, "total": 2}


def test_fixture_one_wrong_coverage_start_fails_with_coverage_count() -> None:
    distributor = QuoteVerifier().verify_files(
        distributor_path=DISTRIBUTOR_FIXTURE,
        customer_path=CUSTOMER_FIXTURE,
    ).distributor_quote
    customer = deepcopy(
        QuoteVerifier().verify_files(
            distributor_path=DISTRIBUTOR_FIXTURE,
            customer_path=CUSTOMER_FIXTURE,
        ).customer_quote
    )
    target_line = next(
        line for line in customer.lines if line.id == "customer:group-1:line-1:page-3"
    )
    target_line.service_start_date = date(2026, 4, 28)
    for group in customer.groups:
        for index, line in enumerate(group.product_lines):
            if line.id == target_line.id:
                group.product_lines[index] = target_line

    report = QuoteVerifier().verify(distributor_quote=distributor, customer_quote=customer)

    assert report.verdict is Verdict.DO_NOT_SEND
    coverage_rule = rule_by_id(failures_for(report), "coverage_dates.matched")
    assert coverage_rule.metadata == {"matched": 11, "total": 12}


def test_fixture_correct_coverage_dates_pass_with_full_count() -> None:
    report = QuoteVerifier().verify_files(
        distributor_path=DISTRIBUTOR_FIXTURE,
        customer_path=CUSTOMER_FIXTURE,
    )

    coverage_rule = rule_by_id(report.rule_results, "coverage_dates.matched")
    assert report.verdict is Verdict.SAFE_TO_SEND
    assert coverage_rule.status is RuleStatus.PASS
    assert coverage_rule.metadata == {"matched": 12, "total": 12}


def test_description_difference_does_not_block_strong_identifier_match() -> None:
    report = verify(
        [
            distributor_line(
                "1",
                sku="RS-A",
                description="Distributor wording for Rubrik subscription",
            )
        ],
        [
            customer_line(
                "1",
                sku="RS-A",
                description="Customer-facing renewal description with different wording",
            )
        ],
    )

    assert report.verdict is Verdict.SAFE_TO_SEND
    assert report.match_coverage["mapped_line_count"] == 1


def test_verifier_source_does_not_use_runtime_date_for_validity() -> None:
    source_text = "\n".join(
        [
            Path("src/quote_verifier/rules.py").read_text(),
            Path("src/quote_verifier/verifier.py").read_text(),
        ]
    )

    assert "datetime.now" not in source_text
    assert "date.today" not in source_text


def test_normalized_report_summary_exposes_warning_and_failure_sections() -> None:
    report = verify(
        [distributor_line("1", list_unit="100.00", reseller_unit="90.00")],
        [customer_line("1", unit="110.00")],
    )

    summary = normalized_report_summary(report)

    assert summary["verdict"] == Verdict.DO_NOT_SEND
    assert summary["warnings"] == []
    assert any(failure["id"] == "pricing.msrp" for failure in summary["failures"])
