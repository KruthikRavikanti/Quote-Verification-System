from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from decimal import Decimal
from pathlib import Path
from typing import Any

from quote_verifier.adjudicator import AdjudicationOutcome, AdjudicationResolution
from quote_verifier.matching import build_match_plan, hard_contradictions
from quote_verifier.models import (
    AdjudicationDecision,
    CustomerQuote,
    DistributorQuote,
    MatchResult,
    RuleStatus,
    Verdict,
    VerificationReport,
)
from quote_verifier.normalization import normalize_line
from quote_verifier.parsers.customer import CustomerPdfParser
from quote_verifier.parsers.distributor import DistributorXlsParser
from quote_verifier.report import (
    normalized_report_summary,
    one_sentence_summary,
    recommended_next_action,
)
from quote_verifier.rules import (
    LineMapping,
    VerificationContext,
    build_match_field_checks,
    evaluate_all_rules,
)


@dataclass(frozen=True)
class ResolvedMappings:
    line_mappings: list[LineMapping]
    unresolved_customer_line_ids: list[str]
    unresolved_distributor_line_ids: list[str]
    deterministic_match_results: list[MatchResult]
    llm_match_results: list[MatchResult]


class QuoteVerifier:
    def verify_files(
        self,
        *,
        distributor_path: Path,
        customer_path: Path,
        llm_outcomes: list[AdjudicationOutcome] | None = None,
    ) -> VerificationReport:
        distributor_quote = DistributorXlsParser().parse(distributor_path)
        customer_quote = CustomerPdfParser().parse(customer_path)
        return self.verify(
            distributor_quote=distributor_quote,
            customer_quote=customer_quote,
            llm_outcomes=llm_outcomes,
        )

    def verify(
        self,
        *,
        distributor_quote: DistributorQuote,
        customer_quote: CustomerQuote,
        llm_outcomes: list[AdjudicationOutcome] | None = None,
    ) -> VerificationReport:
        match_plan = build_match_plan(distributor_quote, customer_quote)
        resolved = resolve_mappings(
            distributor_quote=distributor_quote,
            customer_quote=customer_quote,
            deterministic_match_results=match_plan.match_results,
            llm_outcomes=llm_outcomes or [],
        )
        context = VerificationContext(
            distributor_quote=distributor_quote,
            customer_quote=customer_quote,
            line_mappings=resolved.line_mappings,
            unresolved_customer_line_ids=resolved.unresolved_customer_line_ids,
            unresolved_distributor_line_ids=resolved.unresolved_distributor_line_ids,
            match_contradictions=match_plan.contradictions,
            llm_unavailable=any(
                outcome.semantic_adjudication_unavailable for outcome in llm_outcomes or []
            ),
        )
        rule_results, financials = evaluate_all_rules(context)
        verdict = determine_verdict(rule_results)
        match_results = enrich_match_results(
            [*resolved.deterministic_match_results, *resolved.llm_match_results],
            distributor_quote,
            customer_quote,
        )
        report = VerificationReport(
            id=f"verification:{customer_quote.quote_number}:{distributor_quote.quote_number}",
            verdict=verdict,
            distributor_quote=distributor_quote,
            customer_quote=customer_quote,
            candidate_matches=match_plan.candidate_matches,
            match_results=match_results,
            rule_results=rule_results,
            summary="pending",
            distributor_cost=financials.distributor_cost,
            customer_sell=financials.customer_sell,
            gross_profit=financials.gross_profit,
            overall_gross_margin=financials.gross_margin,
            overall_markup=financials.markup,
            source_customer_validity=source_customer_validity(distributor_quote, customer_quote),
            match_coverage={
                "source_line_count": len(distributor_quote.lines),
                "customer_line_count": len(customer_quote.lines),
                "customer_group_count": len(customer_quote.groups),
                "mapped_line_count": len(resolved.line_mappings),
                "unresolved_customer_line_count": len(resolved.unresolved_customer_line_ids),
                "unresolved_distributor_line_count": len(resolved.unresolved_distributor_line_ids),
                **match_validation_counts(match_results),
            },
            deterministic_match_ids=[
                result.id for result in resolved.deterministic_match_results
            ],
            llm_adjudicated_match_ids=[result.id for result in resolved.llm_match_results],
            unresolved_match_ids=[
                *resolved.unresolved_customer_line_ids,
                *resolved.unresolved_distributor_line_ids,
            ],
        )
        report.summary = one_sentence_summary(report)
        report.recommended_next_action = recommended_next_action(report)
        return report


def resolve_mappings(
    *,
    distributor_quote: DistributorQuote,
    customer_quote: CustomerQuote,
    deterministic_match_results: list[MatchResult],
    llm_outcomes: list[AdjudicationOutcome],
) -> ResolvedMappings:
    distributor_by_id = {line.id: line for line in distributor_quote.lines}
    customer_by_id = {line.id: line for line in customer_quote.lines}
    used_source_ids: set[str] = set()
    used_customer_ids: set[str] = set()
    mappings: list[LineMapping] = []
    deterministic_results: list[MatchResult] = []
    llm_results: list[MatchResult] = []

    for result in deterministic_match_results:
        if result.decision is not AdjudicationDecision.MATCH:
            continue
        if not result.customer_line_id or len(result.distributor_line_ids) != 1:
            continue
        source_id = result.distributor_line_ids[0]
        if result.customer_line_id not in customer_by_id or source_id not in distributor_by_id:
            continue
        if result.customer_line_id in used_customer_ids or source_id in used_source_ids:
            continue
        mapping = line_mapping(
            customer_by_id[result.customer_line_id],
            distributor_by_id[source_id],
            source="deterministic",
            confidence="HIGH",
        )
        mappings.append(mapping)
        deterministic_results.append(result)
        used_customer_ids.add(result.customer_line_id)
        used_source_ids.add(source_id)

    for outcome in llm_outcomes:
        if not accepted_llm_outcome(outcome):
            continue
        if outcome.adjudication is None:
            continue
        pairs = pair_llm_lines(
            outcome.adjudication.customer_line_ids,
            outcome.adjudication.source_line_ids,
            customer_by_id,
            distributor_by_id,
            used_customer_ids,
            used_source_ids,
        )
        for customer_id, source_id in pairs:
            mapping = line_mapping(
                customer_by_id[customer_id],
                distributor_by_id[source_id],
                source="llm",
                confidence=str(outcome.adjudication.confidence),
            )
            mappings.append(mapping)
            used_customer_ids.add(customer_id)
            used_source_ids.add(source_id)
            llm_results.append(
                MatchResult(
                    id=f"match:llm:{customer_id}:{source_id}",
                    decision=outcome.adjudication.decision,
                    adjudicated_by="ollama",
                    customer_line_id=customer_id,
                    distributor_line_ids=[source_id],
                    confidence=Decimal(str(outcome.adjudication.confidence)),
                    rationale=outcome.adjudication.reasoning_summary,
                    evidence=mapping.evidence,
                )
            )

    deterministic_multiset_mappings = resolve_exact_multiset_mappings(
        distributor_quote,
        customer_quote,
        used_source_ids,
        used_customer_ids,
    )
    for mapping in deterministic_multiset_mappings:
        mappings.append(mapping)
        used_customer_ids.add(mapping.customer_line_id)
        used_source_ids.add(mapping.distributor_line_id)
        deterministic_results.append(
            MatchResult(
                id=f"match:{mapping.source}:{mapping.customer_line_id}:{mapping.distributor_line_id}",
                decision=AdjudicationDecision.MATCH,
                adjudicated_by="deterministic",
                customer_line_id=mapping.customer_line_id,
                distributor_line_ids=[mapping.distributor_line_id],
                confidence=Decimal("0.90"),
                rationale=(
                    "Exact SKU, quantity, coverage dates, and serial compatibility resolved "
                    "as a deterministic multiset occurrence."
                ),
                evidence=mapping.evidence,
            )
        )

    unresolved_customer_line_ids = [
        line.id for line in customer_quote.lines if line.id not in used_customer_ids
    ]
    unresolved_distributor_line_ids = [
        line.id for line in distributor_quote.lines if line.id not in used_source_ids
    ]
    return ResolvedMappings(
        line_mappings=mappings,
        unresolved_customer_line_ids=unresolved_customer_line_ids,
        unresolved_distributor_line_ids=unresolved_distributor_line_ids,
        deterministic_match_results=deterministic_results,
        llm_match_results=llm_results,
    )


def resolve_exact_multiset_mappings(
    distributor_quote: DistributorQuote,
    customer_quote: CustomerQuote,
    used_source_ids: set[str],
    used_customer_ids: set[str],
) -> list[LineMapping]:
    mappings: list[LineMapping] = []
    source_by_id = {line.id: line for line in distributor_quote.lines}
    remaining_customers = [
        line for line in customer_quote.lines if line.id not in used_customer_ids
    ]

    for customer in remaining_customers:
        if customer.id in used_customer_ids:
            continue
        candidates = compatible_sources(
            customer,
            [
                source
                for source in distributor_quote.lines
                if source.id not in used_source_ids
            ],
        )
        if len(candidates) == 1:
            source = candidates[0]
            mappings.append(
                line_mapping(customer, source, source="deterministic", confidence="HIGH")
            )
            used_customer_ids.add(customer.id)
            used_source_ids.add(source.id)

    grouped_customers = group_remaining_customers(customer_quote, used_customer_ids)
    for signature, customers in grouped_customers.items():
        candidate_sources = [
            source
            for source in distributor_quote.lines
            if source.id not in used_source_ids and line_signature(source) == signature
        ]
        if len(customers) != len(candidate_sources) or not candidate_sources:
            continue
        for customer, source in zip(
            sorted(customers, key=line_sort_key),
            sorted(candidate_sources, key=line_sort_key),
            strict=True,
        ):
            mappings.append(
                line_mapping(
                    customer,
                    source_by_id[source.id],
                    source="deterministic_multiset",
                    confidence="HIGH",
                )
            )
            used_customer_ids.add(customer.id)
            used_source_ids.add(source.id)
    return mappings


def compatible_sources(customer: Any, sources: list[Any]) -> list[Any]:
    normalized_customer = normalize_line(customer, "customer")
    compatible = []
    for source in sources:
        if hard_contradictions(normalized_customer, normalize_line(source, "distributor")):
            continue
        if not customer.sku or not source.sku or customer.sku.upper() != source.sku.upper():
            continue
        compatible.append(source)
    return compatible


def group_remaining_customers(
    customer_quote: CustomerQuote,
    used_customer_ids: set[str],
) -> dict[tuple[Any, ...], list[Any]]:
    grouped: dict[tuple[Any, ...], list[Any]] = {}
    for customer in customer_quote.lines:
        if customer.id in used_customer_ids:
            continue
        grouped.setdefault(line_signature(customer), []).append(customer)
    return grouped


def line_signature(line: Any) -> tuple[Any, ...]:
    return (
        line.sku.upper() if line.sku else None,
        line.quantity,
        line.service_start_date,
        line.service_end_date,
        line.serial_number.upper() if line.serial_number else None,
    )


def line_sort_key(line: Any) -> tuple[int, str]:
    try:
        numeric = int(line.line_number) if line.line_number is not None else 9999
    except ValueError:
        numeric = 9999
    return (numeric, line.id)


def line_mapping(
    customer_line: Any,
    source_line: Any,
    *,
    source: str,
    confidence: str,
) -> LineMapping:
    return LineMapping(
        customer_line_id=customer_line.id,
        distributor_line_id=source_line.id,
        source=source,
        confidence=confidence,
        evidence=[*customer_line.evidence, *source_line.evidence],
    )


def accepted_llm_outcome(outcome: AdjudicationOutcome) -> bool:
    if not outcome.valid or outcome.adjudication is None:
        return False
    if outcome.resolution is not AdjudicationResolution.MAY_RESOLVE:
        return False
    return outcome.effective_decision in {
        AdjudicationDecision.MATCH,
        AdjudicationDecision.BUNDLE_MATCH,
        AdjudicationDecision.PARTIAL_MATCH,
    }


def pair_llm_lines(
    customer_line_ids: list[str],
    source_line_ids: list[str],
    customer_by_id: dict[str, Any],
    distributor_by_id: dict[str, Any],
    used_customer_ids: set[str],
    used_source_ids: set[str],
) -> list[tuple[str, str]]:
    pairs: list[tuple[str, str]] = []
    available_customers = [
        line_id
        for line_id in customer_line_ids
        if line_id in customer_by_id and line_id not in used_customer_ids
    ]
    available_sources = [
        line_id
        for line_id in source_line_ids
        if line_id in distributor_by_id and line_id not in used_source_ids
    ]
    if len(available_customers) == len(available_sources):
        proposed_pairs = list(zip(available_customers, available_sources, strict=True))
        if all(
            not hard_contradictions(
                normalize_line(customer_by_id[customer_id], "customer"),
                normalize_line(distributor_by_id[source_id], "distributor"),
            )
            for customer_id, source_id in proposed_pairs
        ):
            return proposed_pairs
    for customer_id in available_customers:
        candidates = compatible_sources(
            customer_by_id[customer_id],
            [distributor_by_id[source_id] for source_id in available_sources],
        )
        if len(candidates) == 1:
            source_id = candidates[0].id
            pairs.append((customer_id, source_id))
            available_sources.remove(source_id)
    return pairs


def enrich_match_results(
    match_results: list[MatchResult],
    distributor_quote: DistributorQuote,
    customer_quote: CustomerQuote,
) -> list[MatchResult]:
    distributor_by_id = {line.id: line for line in distributor_quote.lines}
    customer_by_id = {line.id: line for line in customer_quote.lines}
    enriched: list[MatchResult] = []
    for result in match_results:
        if not result.customer_line_id or len(result.distributor_line_ids) != 1:
            enriched.append(result)
            continue
        customer = customer_by_id.get(result.customer_line_id)
        source = distributor_by_id.get(result.distributor_line_ids[0])
        if customer is None or source is None:
            enriched.append(result)
            continue
        checks = build_match_field_checks(customer, source)
        enriched.append(result.model_copy(update=checks))
    return enriched


def match_validation_counts(match_results: list[MatchResult]) -> dict[str, int]:
    mapped = [
        result
        for result in match_results
        if result.customer_line_id and len(result.distributor_line_ids) == 1
    ]
    coverage_matched = sum(
        1
        for result in mapped
        if result.coverage_start_check
        and result.coverage_start_check.status is RuleStatus.PASS
        and result.coverage_end_check
        and result.coverage_end_check.status is RuleStatus.PASS
    )
    serial_applicable = [
        result
        for result in mapped
        if result.serial_number_check
        and (
            result.serial_number_check.customer_value
            or result.serial_number_check.distributor_value
        )
    ]
    serial_matched = sum(
        1
        for result in serial_applicable
        if result.serial_number_check and result.serial_number_check.status is RuleStatus.PASS
    )
    sku_quantity_matched = sum(
        1
        for result in mapped
        if result.sku_check
        and result.sku_check.status is RuleStatus.PASS
        and result.quantity_check
        and result.quantity_check.status is RuleStatus.PASS
    )
    return {
        "coverage_checked_count": len(mapped),
        "coverage_matched_count": coverage_matched,
        "serial_applicable_count": len(serial_applicable),
        "serial_matched_count": serial_matched,
        "sku_quantity_checked_count": len(mapped),
        "sku_quantity_matched_count": sku_quantity_matched,
    }


def determine_verdict(rule_results: list[Any]) -> Verdict:
    if any(rule.status is RuleStatus.FAIL for rule in rule_results):
        return Verdict.DO_NOT_SEND
    if any(
        rule.status is RuleStatus.WARNING and rule.metadata.get("review_required") == 1
        for rule in rule_results
    ):
        return Verdict.REVIEW_REQUIRED
    return Verdict.SAFE_TO_SEND


def source_customer_validity(
    distributor_quote: DistributorQuote,
    customer_quote: CustomerQuote,
) -> dict[str, Any]:
    return {
        "date_basis": "document_dates_only",
        "distributor_quote_generation_date": distributor_quote.quote_generation_date.isoformat()
        if distributor_quote.quote_generation_date
        else None,
        "distributor_quote_expiration_date": distributor_quote.quote_expiration_date.isoformat()
        if distributor_quote.quote_expiration_date
        else None,
        "customer_quote_date": customer_quote.quote_date.isoformat()
        if customer_quote.quote_date
        else None,
        "customer_price_valid_until": customer_quote.price_valid_until.isoformat()
        if customer_quote.price_valid_until
        else None,
    }


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="Verify a customer quote against a distributor XLS."
    )
    parser.add_argument("--distributor", required=True, type=Path)
    parser.add_argument("--customer", required=True, type=Path)
    args = parser.parse_args(argv)

    report = QuoteVerifier().verify_files(
        distributor_path=args.distributor,
        customer_path=args.customer,
    )
    print(json.dumps(normalized_report_summary(report), indent=2, default=str))


if __name__ == "__main__":
    main()
