from __future__ import annotations

from dataclasses import dataclass, field
from decimal import ROUND_HALF_UP, Decimal
from typing import Any

from quote_verifier.models import (
    CandidateMatch,
    CustomerQuote,
    DistributorQuote,
    MatchFieldCheck,
    Money,
    QuoteLine,
    RuleResult,
    RuleStatus,
    SourceEvidence,
)

CENT = Decimal("0.01")
BASIS_POINT = Decimal("0.0001")
MONEY_TOLERANCE = Decimal("0.00")
TOTAL_TOLERANCE = Decimal("0.00")
MIN_GROSS_MARGIN = Decimal("0.05")
MAX_GROSS_MARGIN = Decimal("0.20")
MATERIAL_CONTRADICTIONS = {
    "serial_number_conflict",
    "coverage_start_date_conflict",
    "coverage_end_date_conflict",
    "quantity_conflict",
}


@dataclass(frozen=True)
class LineMapping:
    customer_line_id: str
    distributor_line_id: str
    source: str
    confidence: str
    evidence: list[SourceEvidence] = field(default_factory=list)


@dataclass(frozen=True)
class FinancialSummary:
    customer_sell: Money
    distributor_cost: Money
    gross_profit: Money
    gross_margin: Decimal
    markup: Decimal | None


@dataclass(frozen=True)
class VerificationContext:
    distributor_quote: DistributorQuote
    customer_quote: CustomerQuote
    line_mappings: list[LineMapping]
    unresolved_customer_line_ids: list[str]
    unresolved_distributor_line_ids: list[str]
    match_contradictions: list[CandidateMatch] = field(default_factory=list)
    llm_unavailable: bool = False

    @property
    def distributor_by_id(self) -> dict[str, QuoteLine]:
        return {line.id: line for line in self.distributor_quote.lines}

    @property
    def customer_by_id(self) -> dict[str, QuoteLine]:
        return {line.id: line for line in self.customer_quote.lines}

    @property
    def mappings_by_customer_id(self) -> dict[str, LineMapping]:
        return {mapping.customer_line_id: mapping for mapping in self.line_mappings}


def evaluate_all_rules(context: VerificationContext) -> tuple[list[RuleResult], FinancialSummary]:
    financials = calculate_financial_summary(context.distributor_quote, context.customer_quote)
    rule_results: list[RuleResult] = []
    rule_results.extend(check_document_date_validity(context))
    rule_results.extend(check_internal_date_coherence(context))
    rule_results.extend(check_arithmetic_reconciliation(context))
    rule_results.extend(check_mapping_coverage(context))
    rule_results.extend(check_material_match_contradictions(context))
    rule_results.extend(check_semantic_adjudication_availability(context))
    rule_results.extend(check_match_field_validations(context))
    rule_results.extend(check_msrp(context))
    rule_results.extend(check_margins(context, financials))
    return rule_results, financials


def calculate_financial_summary(
    distributor_quote: DistributorQuote,
    customer_quote: CustomerQuote,
) -> FinancialSummary:
    customer_sell = required_money(
        customer_quote.grand_total or sum_customer_total(customer_quote),
        "customer grand total",
    )
    distributor_cost = required_money(
        distributor_quote.total_reseller_price or sum_distributor_cost(distributor_quote),
        "distributor reseller total",
    )
    gross_profit_amount = (customer_sell.amount - distributor_cost.amount).quantize(
        CENT,
        rounding=ROUND_HALF_UP,
    )
    gross_profit = Money(amount=gross_profit_amount, currency=customer_sell.currency)
    gross_margin = (
        (gross_profit.amount / customer_sell.amount).quantize(BASIS_POINT, rounding=ROUND_HALF_UP)
        if customer_sell.amount != 0
        else Decimal("0")
    )
    markup = (
        (gross_profit.amount / distributor_cost.amount).quantize(
            BASIS_POINT,
            rounding=ROUND_HALF_UP,
        )
        if distributor_cost.amount != 0
        else None
    )
    return FinancialSummary(
        customer_sell=customer_sell,
        distributor_cost=distributor_cost,
        gross_profit=gross_profit,
        gross_margin=gross_margin,
        markup=markup,
    )


def check_document_date_validity(context: VerificationContext) -> list[RuleResult]:
    distributor = context.distributor_quote
    customer = context.customer_quote
    results: list[RuleResult] = []
    evidence = [*distributor.evidence, *customer.evidence]

    if distributor.quote_generation_date and customer.quote_date:
        if distributor.quote_generation_date <= customer.quote_date:
            results.append(
                rule_pass(
                    "date.quote_generation",
                    "Distributor quote generated before customer quote",
                    (
                        f"Distributor quote generation date {distributor.quote_generation_date} "
                        f"is on or before customer quote date {customer.quote_date}."
                    ),
                    evidence,
                )
            )
        else:
            results.append(
                rule_fail(
                    "date.quote_generation",
                    "Distributor quote generated before customer quote",
                    (
                        f"Distributor quote generation date {distributor.quote_generation_date} "
                        f"is after customer quote date {customer.quote_date}."
                    ),
                    evidence,
                )
            )
    else:
        results.append(
            rule_warning(
                "date.quote_generation",
                "Distributor quote generated before customer quote",
                "Quote generation/date evidence is incomplete.",
                evidence,
                review_required=True,
            )
        )

    if distributor.quote_expiration_date and customer.quote_date:
        if customer.quote_date <= distributor.quote_expiration_date:
            results.append(
                rule_pass(
                    "date.customer_created_within_source_validity",
                    "Customer quote created within source validity",
                    (
                        f"Customer quote date {customer.quote_date} is on or before "
                        f"distributor expiration {distributor.quote_expiration_date}."
                    ),
                    evidence,
                )
            )
        else:
            results.append(
                rule_fail(
                    "date.customer_created_within_source_validity",
                    "Customer quote created within source validity",
                    (
                        f"Customer quote date {customer.quote_date} is after distributor "
                        f"expiration {distributor.quote_expiration_date}."
                    ),
                    evidence,
                )
            )
    else:
        results.append(
            rule_warning(
                "date.customer_created_within_source_validity",
                "Customer quote created within source validity",
                "Customer quote date or distributor expiration date is missing.",
                evidence,
                review_required=True,
            )
        )

    if distributor.quote_expiration_date and customer.price_valid_until:
        if customer.price_valid_until <= distributor.quote_expiration_date:
            results.append(
                rule_pass(
                    "date.customer_validity_window",
                    "Customer validity does not exceed source validity",
                    (
                        f"Customer price-valid-through date {customer.price_valid_until} "
                        "does not exceed distributor expiration "
                        f"{distributor.quote_expiration_date}."
                    ),
                    evidence,
                )
            )
        else:
            results.append(
                rule_fail(
                    "date.customer_validity_window",
                    "Customer validity does not exceed source validity",
                    (
                        f"Customer price-valid-through date {customer.price_valid_until} "
                        f"exceeds distributor expiration {distributor.quote_expiration_date}."
                    ),
                    evidence,
                )
            )
    else:
        results.append(
            rule_warning(
                "date.customer_validity_window",
                "Customer validity does not exceed source validity",
                "Customer valid-through date or distributor expiration date is missing.",
                evidence,
                review_required=True,
            )
        )

    return results


def check_internal_date_coherence(context: VerificationContext) -> list[RuleResult]:
    results: list[RuleResult] = []
    dated_records: list[tuple[str, Any, Any, list[SourceEvidence]]] = [
        (
            "distributor contract",
            context.distributor_quote.contract_start_date,
            context.distributor_quote.contract_end_date,
            context.distributor_quote.evidence,
        )
    ]
    dated_records.extend(
        (
            f"customer group {group.id}",
            group.coverage_start_date,
            group.coverage_end_date,
            group.evidence,
        )
        for group in context.customer_quote.groups
    )
    dated_records.extend(
        (
            f"customer line {line.id}",
            line.service_start_date,
            line.service_end_date,
            line.evidence,
        )
        for line in context.customer_quote.lines
    )
    dated_records.extend(
        (
            f"distributor line {line.id}",
            line.service_start_date,
            line.service_end_date,
            line.evidence,
        )
        for line in context.distributor_quote.lines
    )

    failures = [
        (label, start, end, evidence)
        for label, start, end, evidence in dated_records
        if start and end and start > end
    ]
    if failures:
        for label, start, end, evidence in failures:
            results.append(
                rule_fail(
                    f"date.internal.{label}",
                    "Start date is not after end date",
                    f"{label} has start date {start} after end date {end}.",
                    evidence,
                )
            )
    else:
        results.append(
            rule_pass(
                "date.internal",
                "Start date is not after end date",
                "All extracted start/end date pairs are internally coherent.",
                [*context.distributor_quote.evidence, *context.customer_quote.evidence],
            )
        )
    return results


def check_arithmetic_reconciliation(context: VerificationContext) -> list[RuleResult]:
    results: list[RuleResult] = []
    failures: list[RuleResult] = []

    for line in context.distributor_quote.lines:
        failures.extend(validate_line_money_product(line, source="distributor"))
    for line in context.customer_quote.lines:
        failures.extend(validate_line_money_product(line, source="customer"))
    failures.extend(validate_distributor_totals(context.distributor_quote))
    failures.extend(validate_customer_totals(context.customer_quote))

    if failures:
        return failures
    results.append(
        rule_pass(
            "arithmetic.reconciliation",
            "Arithmetic and totals reconcile",
            "Distributor lines, customer lines, customer groups, and quote totals reconcile.",
            [*context.distributor_quote.evidence, *context.customer_quote.evidence],
        )
    )
    return results


def check_mapping_coverage(context: VerificationContext) -> list[RuleResult]:
    evidence = [
        *[
            evidence
            for line_id in context.unresolved_customer_line_ids
            for evidence in context.customer_by_id.get(line_id, empty_line()).evidence
        ],
        *[
            evidence
            for line_id in context.unresolved_distributor_line_ids
            for evidence in context.distributor_by_id.get(line_id, empty_line()).evidence
        ],
    ]
    if context.unresolved_customer_line_ids or context.unresolved_distributor_line_ids:
        return [
            rule_warning(
                "mapping.coverage",
                "All source and customer lines have supported mappings",
                (
                    f"Unresolved customer lines: {context.unresolved_customer_line_ids}; "
                    f"unresolved distributor lines: {context.unresolved_distributor_line_ids}."
                ),
                evidence or [*context.customer_quote.evidence, *context.distributor_quote.evidence],
                review_required=True,
                affected=[
                    *context.unresolved_customer_line_ids,
                    *context.unresolved_distributor_line_ids,
                ],
            )
        ]
    return [
        rule_pass(
            "mapping.coverage",
            "All source and customer lines have supported mappings",
            "All customer SKU occurrences and distributor source lines are covered by mappings.",
            [*context.customer_quote.evidence, *context.distributor_quote.evidence],
        )
    ]


def check_material_match_contradictions(context: VerificationContext) -> list[RuleResult]:
    failures: list[RuleResult] = []
    unresolved_customer_ids = set(context.unresolved_customer_line_ids)
    unresolved_source_ids = set(context.unresolved_distributor_line_ids)
    for candidate in context.match_contradictions:
        material = sorted(set(candidate.contradictions) & MATERIAL_CONTRADICTIONS)
        if not material:
            continue
        customer_ids = set(candidate.customer_line_ids)
        if candidate.customer_line_id:
            customer_ids.add(candidate.customer_line_id)
        source_ids = set(candidate.distributor_line_ids)
        if not (customer_ids & unresolved_customer_ids and source_ids & unresolved_source_ids):
            continue
        failures.append(
            rule_fail(
                f"mapping.contradiction.{candidate.id}",
                "Material mapped identifiers do not conflict",
                (
                    "A same-SKU candidate has unresolved hard identifier contradiction(s): "
                    f"{', '.join(material)}."
                ),
                candidate.evidence
                or [*context.customer_quote.evidence, *context.distributor_quote.evidence],
                affected=[*sorted(customer_ids), *sorted(source_ids)],
            )
        )
    return failures


def check_semantic_adjudication_availability(context: VerificationContext) -> list[RuleResult]:
    if not context.llm_unavailable:
        return []
    unresolved = [
        *context.unresolved_customer_line_ids,
        *context.unresolved_distributor_line_ids,
    ]
    return [
        rule_warning(
            "llm.semantic_unavailable",
            "Semantic adjudication availability is reported",
            (
                "Semantic adjudication was unavailable. Deterministic checks still ran, "
                "but unresolved ambiguous mappings require review."
            ),
            [*context.customer_quote.evidence, *context.distributor_quote.evidence],
            review_required=bool(unresolved),
            affected=unresolved,
        )
    ]


def check_match_field_validations(context: VerificationContext) -> list[RuleResult]:
    match_checks = [
        build_match_field_checks(
            context.customer_by_id[mapping.customer_line_id],
            context.distributor_by_id[mapping.distributor_line_id],
        )
        for mapping in context.line_mappings
    ]
    results = [
        sku_quantity_rule(context, match_checks),
        coverage_dates_rule(context, match_checks),
        serial_numbers_rule(context, match_checks),
    ]
    return results


def sku_quantity_rule(
    context: VerificationContext,
    match_checks: list[dict[str, MatchFieldCheck]],
) -> RuleResult:
    total = len(match_checks)
    pass_count = sum(
        1
        for checks in match_checks
        if checks["sku_check"].status is RuleStatus.PASS
        and checks["quantity_check"].status is RuleStatus.PASS
    )
    failures = [
        check
        for checks in match_checks
        for check in (checks["sku_check"], checks["quantity_check"])
        if check.status is RuleStatus.FAIL
    ]
    warnings = [
        check
        for checks in match_checks
        for check in (checks["sku_check"], checks["quantity_check"])
        if check.status is RuleStatus.WARNING
    ]
    metadata = {"matched": pass_count, "total": total}
    evidence = check_evidence(context, failures or warnings)
    if failures:
        return rule_fail(
            "sku_quantity.matched",
            "SKU and quantity matches are validated per matched item",
            f"SKU and quantity matched for {pass_count}/{total} mapped line(s).",
            evidence,
            metadata=metadata,
        )
    if warnings:
        return rule_warning(
            "sku_quantity.matched",
            "SKU and quantity matches are validated per matched item",
            f"SKU and quantity could not be fully established for {total - pass_count} line(s).",
            evidence,
            review_required=True,
            metadata=metadata,
        )
    return rule_pass(
        "sku_quantity.matched",
        "SKU and quantity matches are validated per matched item",
        f"SKU and quantity matched for {pass_count}/{total} mapped line(s).",
        [*context.customer_quote.evidence, *context.distributor_quote.evidence],
        metadata=metadata,
    )


def coverage_dates_rule(
    context: VerificationContext,
    match_checks: list[dict[str, MatchFieldCheck]],
) -> RuleResult:
    contradiction_failures = material_contradiction_checks(
        context,
        {"coverage_start_date_conflict", "coverage_end_date_conflict"},
        "Coverage dates",
    )
    total = len(match_checks) + len(contradiction_failures)
    pass_count = sum(
        1
        for checks in match_checks
        if checks["coverage_start_check"].status is RuleStatus.PASS
        and checks["coverage_end_check"].status is RuleStatus.PASS
    )
    failures = [
        check
        for checks in match_checks
        for check in (checks["coverage_start_check"], checks["coverage_end_check"])
        if check.status is RuleStatus.FAIL
    ]
    failures.extend(contradiction_failures)
    warnings = [
        check
        for checks in match_checks
        for check in (checks["coverage_start_check"], checks["coverage_end_check"])
        if check.status is RuleStatus.WARNING
    ]
    metadata = {"matched": pass_count, "total": total}
    evidence = check_evidence(context, failures or warnings)
    if failures:
        return rule_fail(
            "coverage_dates.matched",
            "Coverage/service dates are validated per matched item",
            f"Coverage dates matched for {pass_count}/{total} mapped line(s).",
            evidence,
            metadata=metadata,
        )
    if warnings:
        return rule_warning(
            "coverage_dates.matched",
            "Coverage/service dates are validated per matched item",
            (
                f"Coverage dates were missing or incomplete for {total - pass_count} "
                "mapped line(s)."
            ),
            evidence,
            review_required=True,
            metadata=metadata,
        )
    return rule_pass(
        "coverage_dates.matched",
        "Coverage/service dates are validated per matched item",
        f"Coverage dates matched for {pass_count}/{total} mapped line(s).",
        [*context.customer_quote.evidence, *context.distributor_quote.evidence],
        metadata=metadata,
    )


def serial_numbers_rule(
    context: VerificationContext,
    match_checks: list[dict[str, MatchFieldCheck]],
) -> RuleResult:
    contradiction_failures = material_contradiction_checks(
        context,
        {"serial_number_conflict"},
        "Serial number",
    )
    applicable_checks = [
        checks["serial_number_check"]
        for checks in match_checks
        if checks["serial_number_check"].customer_value
        or checks["serial_number_check"].distributor_value
    ]
    total = len(applicable_checks) + len(contradiction_failures)
    pass_count = sum(1 for check in applicable_checks if check.status is RuleStatus.PASS)
    failures = [
        check for check in applicable_checks if check.status is RuleStatus.FAIL
    ] + contradiction_failures
    warnings = [check for check in applicable_checks if check.status is RuleStatus.WARNING]
    metadata = {"matched": pass_count, "total": total}
    evidence = check_evidence(context, failures or warnings)
    if failures:
        return rule_fail(
            "serial_numbers.compatible",
            "Serial numbers are validated per applicable matched item",
            f"Serial numbers matched for {pass_count}/{total} applicable line(s).",
            evidence,
            metadata=metadata,
        )
    if warnings:
        return rule_warning(
            "serial_numbers.compatible",
            "Serial numbers are validated per applicable matched item",
            (
                f"Serial numbers were missing on one side for {total - pass_count} "
                "applicable line(s)."
            ),
            evidence,
            review_required=True,
            metadata=metadata,
        )
    return rule_pass(
        "serial_numbers.compatible",
        "Serial numbers are validated per applicable matched item",
        f"Serial numbers matched for {pass_count}/{total} applicable line(s).",
        [*context.customer_quote.evidence, *context.distributor_quote.evidence],
        metadata=metadata,
    )


def material_contradiction_checks(
    context: VerificationContext,
    contradiction_names: set[str],
    label: str,
) -> list[MatchFieldCheck]:
    checks: list[MatchFieldCheck] = []
    unresolved_customer_ids = set(context.unresolved_customer_line_ids)
    unresolved_source_ids = set(context.unresolved_distributor_line_ids)
    seen_customer_ids: set[str] = set()
    for candidate in context.match_contradictions:
        if not (set(candidate.contradictions) & contradiction_names):
            continue
        customer_ids = set(candidate.customer_line_ids)
        if candidate.customer_line_id:
            customer_ids.add(candidate.customer_line_id)
        source_ids = set(candidate.distributor_line_ids)
        if not (customer_ids & unresolved_customer_ids and source_ids & unresolved_source_ids):
            continue
        new_customer_ids = sorted((customer_ids & unresolved_customer_ids) - seen_customer_ids)
        if not new_customer_ids:
            continue
        seen_customer_ids.update(new_customer_ids)
        evidence_ids = evidence_ids_for(candidate.evidence)
        checks.append(
            MatchFieldCheck(
                status=RuleStatus.FAIL,
                customer_value=", ".join(new_customer_ids),
                distributor_value=", ".join(sorted(source_ids & unresolved_source_ids)),
                evidence_ids=evidence_ids,
                message=(
                    f"{label} contradiction for unresolved same-SKU candidate "
                    f"{candidate.id}."
                ),
            )
        )
    return checks


def check_msrp(context: VerificationContext) -> list[RuleResult]:
    failures: list[RuleResult] = []
    warnings: list[RuleResult] = []
    for mapping in context.line_mappings:
        customer = context.customer_by_id[mapping.customer_line_id]
        source = context.distributor_by_id[mapping.distributor_line_id]
        if customer.unit_price is None or source.list_unit_price is None:
            warnings.append(
                rule_warning(
                    "pricing.msrp.missing",
                    "Customer unit price does not exceed source MSRP",
                    f"Missing customer or source MSRP unit price for mapping {mapping}.",
                    [*customer.evidence, *source.evidence],
                    review_required=True,
                    affected=[customer.id, source.id],
                )
            )
            continue
        if customer.unit_price.amount > source.list_unit_price.amount:
            failures.append(
                rule_fail(
                    "pricing.msrp",
                    "Customer unit price does not exceed source MSRP",
                    (
                        f"Customer line {customer.id} unit price {customer.unit_price.amount} "
                        f"exceeds source line {source.id} MSRP {source.list_unit_price.amount}."
                    ),
                    [*customer.evidence, *source.evidence],
                    affected=[customer.id, source.id],
                )
            )
    if failures:
        return failures
    if warnings:
        return warnings
    return [
        rule_pass(
            "pricing.msrp",
            "Customer unit price does not exceed source MSRP",
            "No confidently mapped customer SKU unit price exceeds source list/MSRP unit price.",
            [*context.customer_quote.evidence, *context.distributor_quote.evidence],
        )
    ]


def check_margins(
    context: VerificationContext,
    financials: FinancialSummary,
) -> list[RuleResult]:
    results: list[RuleResult] = []
    evidence = [*context.customer_quote.evidence, *context.distributor_quote.evidence]
    if financials.customer_sell.amount <= 0:
        return [
            rule_fail(
                "margin.overall",
                "Overall gross margin is within 5%-20%",
                "Customer sell total is zero or negative, so gross margin cannot be computed.",
                evidence,
            )
        ]

    if not (MIN_GROSS_MARGIN <= financials.gross_margin <= MAX_GROSS_MARGIN):
        results.append(
            rule_fail(
                "margin.overall",
                "Overall gross margin is within 5%-20%",
                (
                    f"Overall gross margin {percent(financials.gross_margin)} is outside "
                    "the required 5%-20% range."
                ),
                evidence,
                metadata={"gross_margin": financials.gross_margin},
            )
        )
    else:
        results.append(
            rule_pass(
                "margin.overall",
                "Overall gross margin is within 5%-20%",
                (
                    f"Overall gross margin is {percent(financials.gross_margin)} "
                    "using gross margin, not markup."
                ),
                evidence,
                metadata={
                    "customer_sell": financials.customer_sell.amount,
                    "distributor_cost": financials.distributor_cost.amount,
                    "gross_profit": financials.gross_profit.amount,
                    "gross_margin": financials.gross_margin,
                    "markup": financials.markup or Decimal("0"),
                },
            )
        )

    results.extend(individual_margin_warnings(context))
    results.extend(group_margin_warnings(context))
    return results


def individual_margin_warnings(context: VerificationContext) -> list[RuleResult]:
    warnings: list[RuleResult] = []
    for mapping in context.line_mappings:
        customer = context.customer_by_id[mapping.customer_line_id]
        source = context.distributor_by_id[mapping.distributor_line_id]
        if customer.extended_price is None or source.reseller_extended_price is None:
            continue
        if customer.extended_price.amount <= 0:
            continue
        margin = gross_margin(customer.extended_price.amount, source.reseller_extended_price.amount)
        if MIN_GROSS_MARGIN <= margin <= MAX_GROSS_MARGIN:
            continue
        warnings.append(
            rule_warning(
                f"margin.individual.{customer.id}.{source.id}",
                "Individual line margin is reviewed",
                (
                    f"Mapped line {customer.id}->{source.id} has individual gross margin "
                    f"{percent(margin)}. This is a warning only because margin allocation "
                    "does not need to be uniform at each SKU."
                ),
                [*customer.evidence, *source.evidence],
                affected=[customer.id, source.id],
                metadata={"gross_margin": margin},
            )
        )
    if not warnings:
        return [
            rule_pass(
                "margin.individual",
                "Individual line margin is reviewed",
                "No mapped individual line margins fall outside the 5%-20% review band.",
                [*context.customer_quote.evidence, *context.distributor_quote.evidence],
            )
        ]
    return warnings


def group_margin_warnings(context: VerificationContext) -> list[RuleResult]:
    warnings: list[RuleResult] = []
    mappings = context.mappings_by_customer_id
    distributor_by_id = context.distributor_by_id
    for group in context.customer_quote.groups:
        if group.extended_price is None or group.extended_price.amount <= 0:
            continue
        source_cost = Decimal("0.00")
        missing = []
        for line in group.product_lines:
            mapping = mappings.get(line.id)
            if mapping is None:
                missing.append(line.id)
                continue
            source = distributor_by_id[mapping.distributor_line_id]
            if source.reseller_extended_price is None:
                missing.append(line.id)
                continue
            source_cost += source.reseller_extended_price.amount
        if missing:
            continue
        margin = gross_margin(group.extended_price.amount, source_cost)
        if MIN_GROSS_MARGIN <= margin <= MAX_GROSS_MARGIN:
            continue
        warnings.append(
            rule_warning(
                f"margin.group.{group.id}",
                "Group margin is reviewed",
                (
                    f"Customer group {group.id} has gross margin {percent(margin)}. "
                    "The overall margin remains authoritative."
                ),
                group.evidence,
                affected=[group.id],
                metadata={"gross_margin": margin},
            )
        )
    if not warnings:
        return [
            rule_pass(
                "margin.group",
                "Group margin is reviewed",
                "No customer subscription group margins fall outside the 5%-20% review band.",
                [*context.customer_quote.evidence, *context.distributor_quote.evidence],
            )
        ]
    return warnings


def validate_line_money_product(line: QuoteLine, *, source: str) -> list[RuleResult]:
    failures: list[RuleResult] = []
    if line.quantity is None:
        return [
            rule_fail(
                f"arithmetic.{source}.{line.id}.quantity",
                "Line arithmetic reconciles",
                f"{source.title()} line {line.id} has no quantity.",
                line.evidence,
                affected=[line.id],
            )
        ]

    pairs = []
    if source == "distributor":
        pairs.extend(
            [
                ("list/MSRP", line.list_unit_price, line.list_extended_price),
                ("reseller", line.reseller_unit_price, line.reseller_extended_price),
            ]
        )
    else:
        pairs.append(("customer", line.unit_price, line.extended_price))

    for label, unit_price, extended_price in pairs:
        if unit_price is None or extended_price is None:
            failures.append(
                rule_fail(
                    f"arithmetic.{source}.{line.id}.{label}.missing",
                    "Line arithmetic reconciles",
                    f"{source.title()} line {line.id} is missing {label} price values.",
                    line.evidence,
                    affected=[line.id],
                )
            )
            continue
        expected = (line.quantity * unit_price.amount).quantize(CENT, rounding=ROUND_HALF_UP)
        if abs(expected - extended_price.amount) > MONEY_TOLERANCE:
            failures.append(
                rule_fail(
                    f"arithmetic.{source}.{line.id}.{label}",
                    "Line arithmetic reconciles",
                    (
                        f"{source.title()} line {line.id} {label} arithmetic mismatch: "
                        f"{line.quantity} * {unit_price.amount} = {expected}, "
                        f"found {extended_price.amount}."
                    ),
                    line.evidence,
                    affected=[line.id],
                )
            )
    return failures


def validate_distributor_totals(distributor_quote: DistributorQuote) -> list[RuleResult]:
    failures: list[RuleResult] = []
    list_total = sum(
        (
            line.list_extended_price.amount
            for line in distributor_quote.lines
            if line.list_extended_price is not None
        ),
        Decimal("0.00"),
    ).quantize(CENT, rounding=ROUND_HALF_UP)
    reseller_total = sum(
        (
            line.reseller_extended_price.amount
            for line in distributor_quote.lines
            if line.reseller_extended_price is not None
        ),
        Decimal("0.00"),
    ).quantize(CENT, rounding=ROUND_HALF_UP)
    if distributor_quote.total_list_price and abs(
        list_total - distributor_quote.total_list_price.amount
    ) > TOTAL_TOLERANCE:
        failures.append(
            rule_fail(
                "arithmetic.distributor.list_total",
                "Distributor source totals reconcile",
                (
                    f"Parsed distributor list total {list_total} does not match source "
                    f"total {distributor_quote.total_list_price.amount}."
                ),
                distributor_quote.evidence,
            )
        )
    if distributor_quote.total_reseller_price and abs(
        reseller_total - distributor_quote.total_reseller_price.amount
    ) > TOTAL_TOLERANCE:
        failures.append(
            rule_fail(
                "arithmetic.distributor.reseller_total",
                "Distributor source totals reconcile",
                (
                    f"Parsed distributor reseller total {reseller_total} does not match "
                    f"source total {distributor_quote.total_reseller_price.amount}."
                ),
                distributor_quote.evidence,
            )
        )
    return failures


def validate_customer_totals(customer_quote: CustomerQuote) -> list[RuleResult]:
    failures: list[RuleResult] = []
    group_total = sum(
        (
            group.extended_price.amount
            for group in customer_quote.groups
            if group.extended_price is not None
        ),
        Decimal("0.00"),
    ).quantize(CENT, rounding=ROUND_HALF_UP)
    line_total = sum(
        (
            line.extended_price.amount
            for line in customer_quote.lines
            if line.extended_price is not None
        ),
        Decimal("0.00"),
    ).quantize(CENT, rounding=ROUND_HALF_UP)
    if (
        customer_quote.grand_total
        and abs(group_total - customer_quote.grand_total.amount) > TOTAL_TOLERANCE
    ):
        failures.append(
            rule_fail(
                "arithmetic.customer.grand_total",
                "Customer grand total reconciles",
                (
                    f"Customer group total {group_total} does not match grand total "
                    f"{customer_quote.grand_total.amount}."
                ),
                customer_quote.evidence,
            )
        )
    if (
        customer_quote.grand_total
        and abs(line_total - customer_quote.grand_total.amount) > TOTAL_TOLERANCE
    ):
        failures.append(
            rule_fail(
                "arithmetic.customer.detail_total",
                "Customer detail line total reconciles",
                (
                    f"Customer detail line total {line_total} does not match grand total "
                    f"{customer_quote.grand_total.amount}."
                ),
                customer_quote.evidence,
            )
        )
    for group in customer_quote.groups:
        detail_total = sum(
            (
                line.extended_price.amount
                for line in group.product_lines
                if line.extended_price is not None
            ),
            Decimal("0.00"),
        ).quantize(CENT, rounding=ROUND_HALF_UP)
        billing_total = sum(
            (entry.amount.amount for entry in group.payment_schedule),
            Decimal("0.00"),
        ).quantize(
            CENT,
            rounding=ROUND_HALF_UP,
        )
        if (
            group.extended_price
            and abs(detail_total - group.extended_price.amount) > TOTAL_TOLERANCE
        ):
            failures.append(
                rule_fail(
                    f"arithmetic.customer.group.{group.id}.detail",
                    "Customer group detail total reconciles",
                    (
                        f"Customer group {group.id} detail total {detail_total} does not "
                        f"match group total {group.extended_price.amount}."
                    ),
                    group.evidence,
                    affected=[group.id],
                )
            )
        if (
            group.payment_schedule
            and group.extended_price
            and abs(billing_total - group.extended_price.amount) > TOTAL_TOLERANCE
        ):
            failures.append(
                rule_fail(
                    f"arithmetic.customer.group.{group.id}.billing",
                    "Customer group billing schedule reconciles",
                    (
                        f"Customer group {group.id} billing total {billing_total} does "
                        f"not match group total {group.extended_price.amount}."
                    ),
                    group.evidence,
                    affected=[group.id],
                )
            )
    return failures


def sum_customer_total(customer_quote: CustomerQuote) -> Money:
    total = sum(
        (
            line.extended_price.amount
            for line in customer_quote.lines
            if line.extended_price is not None
        ),
        Decimal("0.00"),
    ).quantize(CENT, rounding=ROUND_HALF_UP)
    return Money(amount=total, currency="USD")


def sum_distributor_cost(distributor_quote: DistributorQuote) -> Money:
    total = sum(
        (
            line.reseller_extended_price.amount
            for line in distributor_quote.lines
            if line.reseller_extended_price is not None
        ),
        Decimal("0.00"),
    ).quantize(CENT, rounding=ROUND_HALF_UP)
    return Money(amount=total, currency=distributor_quote.currency)


def build_match_field_checks(
    customer: QuoteLine,
    source: QuoteLine,
) -> dict[str, MatchFieldCheck]:
    return {
        "sku_check": identifier_check(
            label="SKU",
            customer_value=customer.sku,
            distributor_value=source.sku,
            customer_evidence=customer.evidence,
            distributor_evidence=source.evidence,
            normalize=normalize_identifier_value,
        ),
        "quantity_check": identifier_check(
            label="Quantity",
            customer_value=decimal_value(customer.quantity),
            distributor_value=decimal_value(source.quantity),
            customer_evidence=customer.evidence,
            distributor_evidence=source.evidence,
            normalize=lambda value: value,
        ),
        "coverage_start_check": identifier_check(
            label="Coverage start date",
            customer_value=date_value(customer.service_start_date),
            distributor_value=date_value(source.service_start_date),
            customer_evidence=customer.evidence,
            distributor_evidence=source.evidence,
            normalize=lambda value: value,
        ),
        "coverage_end_check": identifier_check(
            label="Coverage end date",
            customer_value=date_value(customer.service_end_date),
            distributor_value=date_value(source.service_end_date),
            customer_evidence=customer.evidence,
            distributor_evidence=source.evidence,
            normalize=lambda value: value,
        ),
        "serial_number_check": identifier_check(
            label="Serial number",
            customer_value=customer.serial_number,
            distributor_value=source.serial_number,
            customer_evidence=customer.evidence,
            distributor_evidence=source.evidence,
            normalize=normalize_identifier_value,
            both_missing_pass=True,
        ),
        "msrp_check": msrp_field_check(customer, source),
    }


def identifier_check(
    *,
    label: str,
    customer_value: str | None,
    distributor_value: str | None,
    customer_evidence: list[SourceEvidence],
    distributor_evidence: list[SourceEvidence],
    normalize: Any,
    both_missing_pass: bool = False,
) -> MatchFieldCheck:
    evidence_ids = evidence_ids_for([*customer_evidence, *distributor_evidence])
    if customer_value is None and distributor_value is None:
        status = RuleStatus.PASS if both_missing_pass else RuleStatus.WARNING
        message = (
            f"{label} not present on either side."
            if both_missing_pass
            else f"{label} is missing on both sides."
        )
        return MatchFieldCheck(
            status=status,
            customer_value=None,
            distributor_value=None,
            evidence_ids=evidence_ids,
            message=message,
        )
    if customer_value is None or distributor_value is None:
        return MatchFieldCheck(
            status=RuleStatus.WARNING,
            customer_value=customer_value,
            distributor_value=distributor_value,
            evidence_ids=evidence_ids,
            message=(
                f"{label} is missing from "
                f"{'customer' if customer_value is None else 'distributor'} side."
            ),
        )
    if normalize(customer_value) == normalize(distributor_value):
        return MatchFieldCheck(
            status=RuleStatus.PASS,
            customer_value=customer_value,
            distributor_value=distributor_value,
            evidence_ids=evidence_ids,
            message=f"{label} matches.",
        )
    return MatchFieldCheck(
        status=RuleStatus.FAIL,
        customer_value=customer_value,
        distributor_value=distributor_value,
        evidence_ids=evidence_ids,
        message=(
            f"{label} mismatch: customer {customer_value}; distributor {distributor_value}."
        ),
    )


def msrp_field_check(customer: QuoteLine, source: QuoteLine) -> MatchFieldCheck:
    customer_value = money_value(customer.unit_price)
    distributor_value = money_value(source.list_unit_price)
    evidence_ids = evidence_ids_for([*customer.evidence, *source.evidence])
    if customer.unit_price is None or source.list_unit_price is None:
        return MatchFieldCheck(
            status=RuleStatus.WARNING,
            customer_value=customer_value,
            distributor_value=distributor_value,
            evidence_ids=evidence_ids,
            message="Customer price or distributor MSRP/list price is missing.",
        )
    if customer.unit_price.amount <= source.list_unit_price.amount:
        return MatchFieldCheck(
            status=RuleStatus.PASS,
            customer_value=customer_value,
            distributor_value=distributor_value,
            evidence_ids=evidence_ids,
            message="Customer unit price does not exceed distributor MSRP/list price.",
        )
    return MatchFieldCheck(
        status=RuleStatus.FAIL,
        customer_value=customer_value,
        distributor_value=distributor_value,
        evidence_ids=evidence_ids,
        message="Customer unit price exceeds distributor MSRP/list price.",
    )


def check_evidence(
    context: VerificationContext,
    checks: list[MatchFieldCheck],
) -> list[SourceEvidence]:
    if not checks:
        return [*context.customer_quote.evidence, *context.distributor_quote.evidence]
    evidence_by_id = {
        evidence_reference(evidence): evidence
        for line in [*context.customer_quote.lines, *context.distributor_quote.lines]
        for evidence in line.evidence
        if evidence_reference(evidence)
    }
    evidence_by_id.update(
        {
            evidence_reference(evidence): evidence
            for evidence in [*context.customer_quote.evidence, *context.distributor_quote.evidence]
            if evidence_reference(evidence)
        }
    )
    evidence = [
        evidence_by_id[evidence_id]
        for check in checks
        for evidence_id in check.evidence_ids
        if evidence_id in evidence_by_id
    ]
    return evidence or [*context.customer_quote.evidence, *context.distributor_quote.evidence]


def evidence_ids_for(evidence: list[SourceEvidence]) -> list[str]:
    return [reference for item in evidence if (reference := evidence_reference(item))]


def evidence_reference(evidence: SourceEvidence) -> str | None:
    return (
        evidence.source_record_id
        or evidence.excel_cell
        or evidence.excel_range
        or (f"pdf-page-{evidence.page_number}" if evidence.page_number else None)
    )


def normalize_identifier_value(value: str) -> str:
    return " ".join(value.upper().split())


def decimal_value(value: Decimal | None) -> str | None:
    if value is None:
        return None
    return str(value.normalize())


def date_value(value: Any | None) -> str | None:
    if value is None:
        return None
    return value.isoformat()


def money_value(value: Money | None) -> str | None:
    if value is None:
        return None
    return str(value.amount)


def required_money(value: Money | None, label: str) -> Money:
    if value is None:
        raise ValueError(f"Missing required money value: {label}")
    return value


def gross_margin(customer_sell: Decimal, distributor_cost: Decimal) -> Decimal:
    if customer_sell == 0:
        return Decimal("0")
    return ((customer_sell - distributor_cost) / customer_sell).quantize(
        BASIS_POINT,
        rounding=ROUND_HALF_UP,
    )


def percent(value: Decimal) -> str:
    return f"{(value * Decimal('100')).quantize(Decimal('0.01'), rounding=ROUND_HALF_UP)}%"


def rule_pass(
    rule_id: str,
    name: str,
    message: str,
    evidence: list[SourceEvidence],
    *,
    metadata: dict[str, str | int | Decimal] | None = None,
) -> RuleResult:
    return RuleResult(
        id=rule_id,
        name=name,
        status=RuleStatus.PASS,
        message=message,
        evidence=evidence,
        metadata=metadata or {},
    )


def rule_warning(
    rule_id: str,
    name: str,
    message: str,
    evidence: list[SourceEvidence],
    *,
    review_required: bool = False,
    affected: list[str] | None = None,
    metadata: dict[str, str | int | Decimal] | None = None,
) -> RuleResult:
    merged_metadata = metadata.copy() if metadata else {}
    if review_required:
        merged_metadata["review_required"] = 1
    return RuleResult(
        id=rule_id,
        name=name,
        status=RuleStatus.WARNING,
        message=message,
        evidence=evidence,
        affected_record_ids=affected or [],
        metadata=merged_metadata,
    )


def rule_fail(
    rule_id: str,
    name: str,
    message: str,
    evidence: list[SourceEvidence],
    *,
    affected: list[str] | None = None,
    metadata: dict[str, str | int | Decimal] | None = None,
) -> RuleResult:
    return RuleResult(
        id=rule_id,
        name=name,
        status=RuleStatus.FAIL,
        message=message,
        evidence=evidence,
        affected_record_ids=affected or [],
        metadata=metadata or {},
    )


def empty_line() -> QuoteLine:
    return QuoteLine(id="missing", source_record_id="missing", description="missing")
