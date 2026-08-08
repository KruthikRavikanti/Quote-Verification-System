from __future__ import annotations

from collections import defaultdict
from decimal import ROUND_HALF_UP, Decimal

from pydantic import Field
from rapidfuzz import fuzz

from quote_verifier.models import (
    AdjudicationDecision,
    CandidateMatch,
    ConfidenceBand,
    CustomerGroup,
    CustomerQuote,
    DistributorQuote,
    MatchResult,
    Money,
    QuoteLine,
    StrictModel,
)
from quote_verifier.normalization import (
    NormalizedLine,
    line_customer_total,
    line_source_total,
    normalize_customer_group,
    normalize_line,
)

CENT = Decimal("0.01")
STRONG_DESCRIPTION_THRESHOLD = Decimal("85")


class MatchingPlan(StrictModel):
    candidate_matches: list[CandidateMatch] = Field(default_factory=list)
    match_results: list[MatchResult] = Field(default_factory=list)
    unmatched_customer_line_ids: list[str] = Field(default_factory=list)
    unmatched_distributor_line_ids: list[str] = Field(default_factory=list)
    contradictions: list[CandidateMatch] = Field(default_factory=list)


class DeterministicQuoteMatcher:
    def build_plan(
        self,
        distributor_quote: DistributorQuote,
        customer_quote: CustomerQuote,
    ) -> MatchingPlan:
        distributor_lines = [
            normalize_line(line, "distributor") for line in distributor_quote.lines
        ]
        customer_lines = [normalize_line(line, "customer") for line in customer_quote.lines]
        distributor_by_id = {line.id: line for line in distributor_quote.lines}
        customer_by_id = {line.id: line for line in customer_quote.lines}

        compatible_by_customer: dict[str, list[NormalizedLine]] = defaultdict(list)
        compatible_by_distributor: dict[str, list[NormalizedLine]] = defaultdict(list)
        candidates: list[CandidateMatch] = []
        contradictions: list[CandidateMatch] = []

        for customer_line in customer_lines:
            same_sku = [
                distributor_line
                for distributor_line in distributor_lines
                if customer_line.sku is not None and distributor_line.sku == customer_line.sku
            ]
            if same_sku:
                for distributor_line in same_sku:
                    conflict_reasons = hard_contradictions(customer_line, distributor_line)
                    if conflict_reasons:
                        contradiction = self._line_candidate(
                            customer_line=customer_line,
                            distributor_lines=[distributor_line],
                            customer_by_id=customer_by_id,
                            distributor_by_id=distributor_by_id,
                            confidence_band=ConfidenceBand.LOW,
                            requires_llm=False,
                            reasons=["exact SKU found, but hard identifiers conflict"],
                            contradictions=conflict_reasons,
                        )
                        contradictions.append(contradiction)
                        candidates.append(contradiction)
                        continue
                    compatible_by_customer[customer_line.id].append(distributor_line)
                    compatible_by_distributor[distributor_line.id].append(customer_line)
                continue

            fuzzy_contradictions = self._fuzzy_incompatible_sku_candidates(
                customer_line=customer_line,
                distributor_lines=distributor_lines,
                customer_by_id=customer_by_id,
                distributor_by_id=distributor_by_id,
            )
            candidates.extend(fuzzy_contradictions)
            contradictions.extend(fuzzy_contradictions)

        match_results: list[MatchResult] = []
        matched_customer_ids: set[str] = set()
        matched_distributor_ids: set[str] = set()

        for customer_line in customer_lines:
            distributor_options = compatible_by_customer.get(customer_line.id, [])
            if not distributor_options:
                continue
            is_high = (
                len(distributor_options) == 1
                and len(compatible_by_distributor[distributor_options[0].id]) == 1
            )
            if is_high:
                distributor_line = distributor_options[0]
                candidate = self._line_candidate(
                    customer_line=customer_line,
                    distributor_lines=[distributor_line],
                    customer_by_id=customer_by_id,
                    distributor_by_id=distributor_by_id,
                    confidence_band=ConfidenceBand.HIGH,
                    requires_llm=False,
                    reasons=[
                        "exact normalized SKU",
                        "compatible quantity",
                        "compatible coverage dates",
                        "compatible serial number where present",
                        "reciprocal one-to-one candidate",
                    ],
                )
                candidates.append(candidate)
                match_results.append(
                    MatchResult(
                        id=f"match:{customer_line.id}:{distributor_line.id}",
                        decision=AdjudicationDecision.MATCH,
                        adjudicated_by="deterministic",
                        candidate_id=candidate.id,
                        customer_group_id=customer_line.customer_group_id,
                        customer_line_id=customer_line.id,
                        distributor_line_ids=[distributor_line.id],
                        confidence_band=ConfidenceBand.HIGH,
                        confidence=Decimal("0.95"),
                        rationale=(
                            "Exact SKU with compatible quantity, dates, serial, "
                            "and unique occurrence."
                        ),
                        evidence=[
                            *customer_by_id[customer_line.id].evidence,
                            *distributor_by_id[distributor_line.id].evidence,
                        ],
                    )
                )
                matched_customer_ids.add(customer_line.id)
                matched_distributor_ids.add(distributor_line.id)
                continue

            candidates.append(
                self._line_candidate(
                    customer_line=customer_line,
                    distributor_lines=distributor_options,
                    customer_by_id=customer_by_id,
                    distributor_by_id=distributor_by_id,
                    confidence_band=ConfidenceBand.MEDIUM,
                    requires_llm=True,
                    reasons=[
                        "exact normalized SKU",
                        "hard identifiers are compatible",
                        "duplicate or non-unique SKU occurrence requires adjudication",
                    ],
                )
            )

        candidates.extend(
            self._bundle_candidates(
                customer_quote=customer_quote,
                distributor_quote=distributor_quote,
                distributor_lines=distributor_lines,
                distributor_by_id=distributor_by_id,
            )
        )

        unmatched_customer_line_ids = [
            line.id for line in customer_lines if line.id not in matched_customer_ids
        ]
        unmatched_distributor_line_ids = [
            line.id for line in distributor_lines if line.id not in matched_distributor_ids
        ]

        return MatchingPlan(
            candidate_matches=candidates,
            match_results=match_results,
            unmatched_customer_line_ids=unmatched_customer_line_ids,
            unmatched_distributor_line_ids=unmatched_distributor_line_ids,
            contradictions=contradictions,
        )

    def _fuzzy_incompatible_sku_candidates(
        self,
        *,
        customer_line: NormalizedLine,
        distributor_lines: list[NormalizedLine],
        customer_by_id: dict[str, QuoteLine],
        distributor_by_id: dict[str, QuoteLine],
    ) -> list[CandidateMatch]:
        candidates: list[CandidateMatch] = []
        for distributor_line in distributor_lines:
            if not customer_line.sku or not distributor_line.sku:
                continue
            if customer_line.sku == distributor_line.sku:
                continue
            similarity = description_similarity(customer_line, distributor_line)
            if similarity < STRONG_DESCRIPTION_THRESHOLD:
                continue
            candidates.append(
                self._line_candidate(
                    customer_line=customer_line,
                    distributor_lines=[distributor_line],
                    customer_by_id=customer_by_id,
                    distributor_by_id=distributor_by_id,
                    confidence_band=ConfidenceBand.LOW,
                    requires_llm=False,
                    reasons=[
                        "description similarity is high",
                        "candidate blocked by incompatible non-empty SKU",
                    ],
                    contradictions=["incompatible_sku"],
                )
            )
        return candidates

    def _bundle_candidates(
        self,
        *,
        customer_quote: CustomerQuote,
        distributor_quote: DistributorQuote,
        distributor_lines: list[NormalizedLine],
        distributor_by_id: dict[str, QuoteLine],
    ) -> list[CandidateMatch]:
        candidates: list[CandidateMatch] = []
        for group in customer_quote.groups:
            if len(group.product_lines) < 2:
                continue

            group_candidate_source_ids: list[str] = []
            description_scores: dict[str, Decimal] = {}
            group_reasons = [
                "customer group contains multiple underlying SKU lines",
                "candidate source set built from exact SKU-compatible source occurrences",
            ]
            group_contradictions: list[str] = []

            for customer_line in group.product_lines:
                normalized_customer = normalize_line(customer_line, "customer")
                exact_sku_sources = [
                    source_line
                    for source_line in distributor_lines
                    if normalized_customer.sku
                    and source_line.sku == normalized_customer.sku
                    and not hard_contradictions(normalized_customer, source_line)
                ]
                if not exact_sku_sources:
                    group_contradictions.append(
                        f"no compatible source occurrence for customer line {customer_line.id}"
                    )
                    continue
                for source_line in exact_sku_sources:
                    if source_line.id not in group_candidate_source_ids:
                        group_candidate_source_ids.append(source_line.id)
                    key = f"{customer_line.id}->{source_line.id}"
                    description_scores[key] = description_similarity(
                        normalized_customer,
                        source_line,
                    )

            if not group_candidate_source_ids:
                continue

            source_total = sum_money(
                [
                    line_source_total(distributor_by_id[source_id])
                    for source_id in group_candidate_source_ids
                ]
            )
            customer_total = group.extended_price
            confidence = ConfidenceBand.MEDIUM if not group_contradictions else ConfidenceBand.LOW
            normalized_group = normalize_customer_group(group)
            candidates.append(
                CandidateMatch(
                    id=f"candidate:bundle:{group.id}",
                    customer_group_id=group.id,
                    customer_line_ids=[line.id for line in group.product_lines],
                    distributor_line_ids=group_candidate_source_ids,
                    candidate_source_total=source_total,
                    candidate_customer_total=customer_total,
                    confidence_band=confidence,
                    similarity_score=(
                        max(description_scores.values()) if description_scores else None
                    ),
                    deterministic_reason="possible customer-facing bundle",
                    requires_llm=True,
                    reasons=group_reasons,
                    contradictions=group_contradictions,
                    serial_relationships=bundle_serial_relationships(
                        group,
                        [distributor_by_id[source_id] for source_id in group_candidate_source_ids],
                    ),
                    date_relationships=bundle_date_relationships(
                        group,
                        [distributor_by_id[source_id] for source_id in group_candidate_source_ids],
                    ),
                    description_similarities=description_scores,
                    metadata={
                        "customer_group_name": normalized_group.name,
                        "candidate_source_total_basis": "distributor reseller extended cost",
                        "candidate_customer_total_basis": "customer group extended price",
                        "customer_quote_number": customer_quote.quote_number,
                        "distributor_quote_number": distributor_quote.quote_number,
                    },
                    evidence=[
                        *group.evidence,
                        *[
                            evidence
                            for source_id in group_candidate_source_ids
                            for evidence in distributor_by_id[source_id].evidence
                        ],
                    ],
                )
            )
        return candidates

    def _line_candidate(
        self,
        *,
        customer_line: NormalizedLine,
        distributor_lines: list[NormalizedLine],
        customer_by_id: dict[str, QuoteLine],
        distributor_by_id: dict[str, QuoteLine],
        confidence_band: ConfidenceBand,
        requires_llm: bool,
        reasons: list[str],
        contradictions: list[str] | None = None,
    ) -> CandidateMatch:
        description_scores = {
            f"{customer_line.id}->{distributor_line.id}": description_similarity(
                customer_line,
                distributor_line,
            )
            for distributor_line in distributor_lines
        }
        candidate_source_total = sum_money(
            [line_source_total(distributor_by_id[line.id]) for line in distributor_lines]
        )
        candidate_customer_total = line_customer_total(customer_by_id[customer_line.id])
        distributor_ids = [line.id for line in distributor_lines]
        return CandidateMatch(
            id=f"candidate:line:{customer_line.id}:{'-'.join(distributor_ids)}",
            customer_group_id=customer_line.customer_group_id,
            customer_line_id=customer_line.id,
            customer_line_ids=[customer_line.id],
            distributor_line_ids=distributor_ids,
            candidate_source_total=candidate_source_total,
            candidate_customer_total=candidate_customer_total,
            confidence_band=confidence_band,
            similarity_score=max(description_scores.values()) if description_scores else None,
            deterministic_reason="; ".join(reasons),
            requires_llm=requires_llm,
            reasons=reasons,
            contradictions=contradictions or [],
            serial_relationships=[
                serial_relationship(customer_line, distributor_line)
                for distributor_line in distributor_lines
            ],
            date_relationships=[
                date_relationship(customer_line, distributor_line)
                for distributor_line in distributor_lines
            ],
            description_similarities=description_scores,
            metadata={
                "customer_sku": customer_line.sku,
                "candidate_source_skus": [line.sku for line in distributor_lines],
                "amount_relationships": [
                    amount_relationship(customer_line, distributor_line)
                    for distributor_line in distributor_lines
                ],
            },
            evidence=[
                *customer_by_id[customer_line.id].evidence,
                *[
                    evidence
                    for distributor_line in distributor_lines
                    for evidence in distributor_by_id[distributor_line.id].evidence
                ],
            ],
        )


def build_match_plan(
    distributor_quote: DistributorQuote,
    customer_quote: CustomerQuote,
) -> MatchingPlan:
    return DeterministicQuoteMatcher().build_plan(distributor_quote, customer_quote)


def description_similarity(
    customer_line: NormalizedLine,
    distributor_line: NormalizedLine,
) -> Decimal:
    score = fuzz.token_set_ratio(
        customer_line.normalized_description,
        distributor_line.normalized_description,
    )
    return Decimal(str(round(score, 2)))


def hard_contradictions(
    customer_line: NormalizedLine,
    distributor_line: NormalizedLine,
) -> list[str]:
    contradictions: list[str] = []
    if customer_line.sku and distributor_line.sku and customer_line.sku != distributor_line.sku:
        contradictions.append("incompatible_sku")
    if (
        customer_line.serial_number
        and distributor_line.serial_number
        and customer_line.serial_number != distributor_line.serial_number
    ):
        contradictions.append("serial_number_conflict")
    if (
        customer_line.coverage_start_date
        and distributor_line.coverage_start_date
        and customer_line.coverage_start_date != distributor_line.coverage_start_date
    ):
        contradictions.append("coverage_start_date_conflict")
    if (
        customer_line.coverage_end_date
        and distributor_line.coverage_end_date
        and customer_line.coverage_end_date != distributor_line.coverage_end_date
    ):
        contradictions.append("coverage_end_date_conflict")
    if (
        customer_line.quantity is not None
        and distributor_line.quantity is not None
        and customer_line.quantity != distributor_line.quantity
    ):
        contradictions.append("quantity_conflict")
    return contradictions


def serial_relationship(customer_line: NormalizedLine, distributor_line: NormalizedLine) -> str:
    if customer_line.serial_number and distributor_line.serial_number:
        if customer_line.serial_number == distributor_line.serial_number:
            return f"{customer_line.id}->{distributor_line.id}: serial match"
        return f"{customer_line.id}->{distributor_line.id}: serial conflict"
    if customer_line.serial_number:
        return f"{customer_line.id}->{distributor_line.id}: source serial missing"
    if distributor_line.serial_number:
        return f"{customer_line.id}->{distributor_line.id}: customer serial missing"
    return f"{customer_line.id}->{distributor_line.id}: both serials missing"


def date_relationship(customer_line: NormalizedLine, distributor_line: NormalizedLine) -> str:
    start = (
        "start match"
        if customer_line.coverage_start_date == distributor_line.coverage_start_date
        else ""
    )
    end = (
        "end match"
        if customer_line.coverage_end_date == distributor_line.coverage_end_date
        else ""
    )
    if start and end:
        return f"{customer_line.id}->{distributor_line.id}: coverage dates match"
    if customer_line.coverage_start_date is None or distributor_line.coverage_start_date is None:
        start = "start date missing"
    elif not start:
        start = "start date conflict"
    if customer_line.coverage_end_date is None or distributor_line.coverage_end_date is None:
        end = "end date missing"
    elif not end:
        end = "end date conflict"
    return f"{customer_line.id}->{distributor_line.id}: {start}; {end}"


def amount_relationship(customer_line: NormalizedLine, distributor_line: NormalizedLine) -> str:
    customer_total = customer_line.extended_price.amount if customer_line.extended_price else None
    source_cost = (
        distributor_line.reseller_extended_price.amount
        if distributor_line.reseller_extended_price
        else None
    )
    source_list = (
        distributor_line.list_extended_price.amount
        if distributor_line.list_extended_price
        else None
    )
    gross_margin_if_mapped = (
        ((customer_total - source_cost) / customer_total).quantize(CENT, rounding=ROUND_HALF_UP)
        if customer_total and source_cost is not None and customer_total != 0
        else None
    )
    return (
        f"{customer_line.id}->{distributor_line.id}: "
        f"customer_total={customer_total}; source_cost={source_cost}; "
        f"source_list={source_list}; gross_margin_if_mapped={gross_margin_if_mapped}"
    )


def bundle_serial_relationships(group: CustomerGroup, source_lines: list[QuoteLine]) -> list[str]:
    relationships: list[str] = []
    for source_line in source_lines:
        if group.serial_number and source_line.serial_number:
            relation = "match" if group.serial_number == source_line.serial_number else "conflict"
        elif group.serial_number:
            relation = "source serial missing"
        elif source_line.serial_number:
            relation = "customer group serial missing"
        else:
            relation = "both serials missing"
        relationships.append(f"{group.id}->{source_line.id}: {relation}")
    return relationships


def bundle_date_relationships(group: CustomerGroup, source_lines: list[QuoteLine]) -> list[str]:
    relationships: list[str] = []
    for source_line in source_lines:
        start_relation = (
            "start match"
            if group.coverage_start_date == source_line.service_start_date
            else "start conflict"
        )
        end_relation = (
            "end match"
            if group.coverage_end_date == source_line.service_end_date
            else "end conflict"
        )
        relationships.append(f"{group.id}->{source_line.id}: {start_relation}; {end_relation}")
    return relationships


def sum_money(values: list[Money | None]) -> Money | None:
    present_values = [value for value in values if value is not None]
    if not present_values or len(present_values) != len(values):
        return None
    currency = present_values[0].currency
    total = sum((value.amount for value in present_values), Decimal("0.00")).quantize(
        CENT,
        rounding=ROUND_HALF_UP,
    )
    return Money(amount=total, currency=currency)
