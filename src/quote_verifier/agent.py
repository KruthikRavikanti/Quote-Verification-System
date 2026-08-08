from __future__ import annotations

import json
from dataclasses import dataclass, field
from itertools import zip_longest
from pathlib import Path
from typing import Any

from quote_verifier.adjudicator import (
    DEFAULT_OLLAMA_MODEL,
    AdjudicationOutcome,
    AdjudicationResolution,
    OllamaSemanticAdjudicator,
    ollama_client,
    response_content,
)
from quote_verifier.matching import MatchingPlan, build_match_plan
from quote_verifier.models import (
    AdjudicationDecision,
    CandidateMatch,
    CustomerQuote,
    DistributorQuote,
    RuleStatus,
    VerificationReport,
)
from quote_verifier.parsers.customer import CustomerPdfParser
from quote_verifier.parsers.customer import normalized_summary as customer_normalized_summary
from quote_verifier.parsers.distributor import DistributorXlsParser
from quote_verifier.parsers.distributor import normalized_summary as distributor_normalized_summary
from quote_verifier.report import (
    failures_for,
    normalized_report_summary,
    warnings_for,
)
from quote_verifier.verifier import QuoteVerifier, accepted_llm_outcome, resolve_mappings

CHAT_SYSTEM_PROMPT = "\n\n".join(
    [
        "You explain quote verification reports for a terminal-based quote verifier.",
        "You receive a frozen VerificationReport summary and evidence references.",
        "You may explain, summarize, and point to evidence.",
        "You may not change the verdict, monetary values, quantities, dates, or rule results.",
        "For financial questions, use the deterministic answer supplied by Python.",
        "If the report does not contain enough information, say that review is required.",
    ]
)


@dataclass(frozen=True)
class AgentRun:
    distributor_quote: DistributorQuote
    customer_quote: CustomerQuote
    match_plan: MatchingPlan
    ambiguous_candidates: list[CandidateMatch]
    llm_outcomes: list[AdjudicationOutcome]
    report: VerificationReport
    explanation: str | None = None
    debug_messages: list[str] = field(default_factory=list)


class QuoteVerificationAgent:
    def __init__(
        self,
        *,
        distributor_parser: Any | None = None,
        customer_parser: Any | None = None,
        verifier: QuoteVerifier | None = None,
        adjudicator: OllamaSemanticAdjudicator | None = None,
        chat_client: Any | None = None,
        model: str = DEFAULT_OLLAMA_MODEL,
    ) -> None:
        self.distributor_parser = distributor_parser or DistributorXlsParser()
        self.customer_parser = customer_parser or CustomerPdfParser()
        self.verifier = verifier or QuoteVerifier()
        self.adjudicator = adjudicator or OllamaSemanticAdjudicator(model=model)
        self.chat_client = chat_client or ollama_client()
        self.model = model

    def run(
        self,
        *,
        source_path: Path,
        customer_path: Path,
        explain: bool = True,
        debug: bool = False,
    ) -> AgentRun:
        debug_messages: list[str] = []
        distributor_quote = self.distributor_parser.parse(source_path)
        customer_quote = self.customer_parser.parse(customer_path)
        debug_messages.append(f"Parsed {len(distributor_quote.lines)} distributor source lines.")
        debug_messages.append(f"Parsed {len(customer_quote.lines)} customer SKU lines.")

        match_plan = build_match_plan(distributor_quote, customer_quote)
        ambiguous_candidates = candidates_requiring_semantic_adjudication(
            match_plan,
            distributor_quote,
            customer_quote,
        )
        debug_messages.append(
            f"Identified {len(ambiguous_candidates)} candidate(s) requiring semantic review."
        )

        llm_outcomes: list[AdjudicationOutcome] = []
        for candidate in ambiguous_candidates:
            outcome = self.adjudicator.adjudicate_candidate(
                candidate=candidate,
                distributor_quote=distributor_quote,
                customer_quote=customer_quote,
            )
            llm_outcomes.append(outcome)

        report = self.verifier.verify(
            distributor_quote=distributor_quote,
            customer_quote=customer_quote,
            llm_outcomes=llm_outcomes,
        )
        explanation = None
        if explain and llm_outcomes:
            explanation = self.explain_report(report, debug=debug)

        return AgentRun(
            distributor_quote=distributor_quote,
            customer_quote=customer_quote,
            match_plan=match_plan,
            ambiguous_candidates=ambiguous_candidates,
            llm_outcomes=llm_outcomes,
            report=report,
            explanation=explanation,
            debug_messages=debug_messages,
        )

    def inspect(self, *, source_path: Path, customer_path: Path) -> dict[str, Any]:
        distributor_quote = self.distributor_parser.parse(source_path)
        customer_quote = self.customer_parser.parse(customer_path)
        match_plan = build_match_plan(distributor_quote, customer_quote)
        ambiguous = candidates_requiring_semantic_adjudication(
            match_plan,
            distributor_quote,
            customer_quote,
        )
        return {
            "distributor": distributor_normalized_summary(distributor_quote),
            "customer": customer_normalized_summary(customer_quote),
            "matching": {
                "candidate_count": len(match_plan.candidate_matches),
                "deterministic_match_count": len(match_plan.match_results),
                "ambiguous_candidate_count": len(ambiguous),
                "unmatched_customer_line_ids": match_plan.unmatched_customer_line_ids,
                "unmatched_distributor_line_ids": match_plan.unmatched_distributor_line_ids,
                "contradiction_count": len(match_plan.contradictions),
            },
            "terms": {
                "distributor_term_count": len(distributor_quote.terms),
                "customer_term_count": len(customer_quote.terms),
                "verification_uses_terms": False,
            },
        }

    def explain_report(self, report: VerificationReport, *, debug: bool = False) -> str | None:
        payload = {
            "report": normalized_report_summary(report),
            "instruction": "Write a concise two-sentence explanation of the final verdict.",
        }
        try:
            response = self.chat_client.chat(
                model=self.model,
                messages=[
                    {"role": "system", "content": CHAT_SYSTEM_PROMPT},
                    {"role": "user", "content": json.dumps(payload, default=str)},
                ],
                options={"temperature": 0},
            )
        except Exception as exc:  # pragma: no cover - concrete Ollama failures vary.
            if debug:
                return f"AI explanation unavailable: {exc}"
            return None
        return response_content(response).strip() or None

    def answer_question(
        self,
        *,
        report: VerificationReport,
        question: str,
    ) -> str:
        deterministic_answer = answer_from_report(report, question)

        payload = {
            "question": question,
            "deterministic_answer": deterministic_answer,
            "report": normalized_report_summary(report),
        }
        try:
            response = self.chat_client.chat(
                model=self.model,
                messages=[
                    {"role": "system", "content": CHAT_SYSTEM_PROMPT},
                    {"role": "user", "content": json.dumps(payload, default=str)},
                ],
                options={"temperature": 0},
            )
        except Exception:
            return deterministic_answer
        return response_content(response).strip() or deterministic_answer


def candidates_requiring_semantic_adjudication(
    match_plan: MatchingPlan,
    distributor_quote: DistributorQuote,
    customer_quote: CustomerQuote,
) -> list[CandidateMatch]:
    preview = resolve_mappings(
        distributor_quote=distributor_quote,
        customer_quote=customer_quote,
        deterministic_match_results=match_plan.match_results,
        llm_outcomes=[],
    )
    unresolved_customer_ids = set(preview.unresolved_customer_line_ids)
    unresolved_source_ids = set(preview.unresolved_distributor_line_ids)
    eligible: list[CandidateMatch] = []
    seen: set[str] = set()
    claimed_customer_ids: set[str] = set()
    claimed_source_ids: set[str] = set()

    line_candidates = [
        candidate for candidate in match_plan.candidate_matches if candidate.customer_line_id
    ]
    group_candidates = [
        candidate for candidate in match_plan.candidate_matches if not candidate.customer_line_id
    ]

    for candidate in [*line_candidates, *group_candidates]:
        if candidate.id in seen or not candidate.requires_llm or candidate.contradictions:
            continue
        customer_ids = set(candidate.customer_line_ids)
        if candidate.customer_line_id:
            customer_ids.add(candidate.customer_line_id)
        source_ids = set(candidate.distributor_line_ids)
        if not customer_ids and not source_ids:
            continue
        if not (customer_ids & unresolved_customer_ids or source_ids & unresolved_source_ids):
            continue
        unresolved_customer_overlap = customer_ids & unresolved_customer_ids
        unresolved_source_overlap = source_ids & unresolved_source_ids
        if (
            not candidate.customer_line_id
            and unresolved_customer_overlap <= claimed_customer_ids
            and unresolved_source_overlap <= claimed_source_ids
        ):
            continue
        eligible.append(candidate)
        seen.add(candidate.id)
        claimed_customer_ids.update(unresolved_customer_overlap)
        claimed_source_ids.update(unresolved_source_overlap)
    return eligible


def adjudication_metrics(run: AgentRun) -> dict[str, int]:
    resolved = sum(1 for outcome in run.llm_outcomes if accepted_llm_outcome(outcome))
    reviewed = len(run.llm_outcomes)
    unavailable = sum(
        1
        for outcome in run.llm_outcomes
        if outcome.resolution is AdjudicationResolution.UNAVAILABLE
    )
    invalid = sum(
        1 for outcome in run.llm_outcomes if outcome.resolution is AdjudicationResolution.INVALID
    )
    unsure = sum(
        1 for outcome in run.llm_outcomes if outcome.resolution is AdjudicationResolution.UNSURE
    )
    review_required = sum(
        1
        for outcome in run.llm_outcomes
        if outcome.resolution is AdjudicationResolution.REVIEW_REQUIRED
    )
    return {
        "ambiguous": len(run.ambiguous_candidates),
        "reviewed": reviewed,
        "resolved": resolved,
        "unresolved": max(len(run.ambiguous_candidates) - resolved, 0),
        "unavailable": unavailable,
        "invalid": invalid,
        "unsure": unsure,
        "review_required": review_required,
    }


def adjudication_details(run: AgentRun) -> list[dict[str, str]]:
    details: list[dict[str, str]] = []
    for index, (candidate, outcome) in enumerate(
        zip_longest(run.ambiguous_candidates, run.llm_outcomes),
        start=1,
    ):
        details.append(
            {
                "candidate": candidate.id if candidate else f"candidate:{index}",
                "customer": candidate_customer_label(candidate),
                "source": candidate_source_label(candidate),
                "outcome": outcome_label(outcome),
                "decision": decision_label(outcome),
                "confidence": confidence_label(outcome),
                "detail": outcome_detail(outcome),
            }
        )
    return details


def candidate_customer_label(candidate: CandidateMatch | None) -> str:
    if candidate is None:
        return ""
    if candidate.customer_line_id:
        return candidate.customer_line_id
    if candidate.customer_group_id:
        return candidate.customer_group_id
    return ", ".join(candidate.customer_line_ids)


def candidate_source_label(candidate: CandidateMatch | None) -> str:
    if candidate is None:
        return ""
    return ", ".join(candidate.distributor_line_ids)


def outcome_label(outcome: AdjudicationOutcome | None) -> str:
    if outcome is None:
        return "NOT_REVIEWED"
    if accepted_llm_outcome(outcome):
        return "RESOLVED"
    if outcome.resolution is AdjudicationResolution.UNAVAILABLE:
        return "UNAVAILABLE"
    if outcome.resolution is AdjudicationResolution.INVALID:
        return "INVALID_RESPONSE"
    if outcome.resolution is AdjudicationResolution.BLOCKED_BY_HARD_CONTRADICTION:
        return "BLOCKED"
    if outcome.resolution is AdjudicationResolution.REVIEW_REQUIRED:
        return "LOW_CONFIDENCE_REVIEW"
    if outcome.resolution is AdjudicationResolution.UNSURE:
        return "UNSURE"
    return str(outcome.resolution)


def decision_label(outcome: AdjudicationOutcome | None) -> str:
    if outcome is None:
        return ""
    if outcome.effective_decision:
        return str(outcome.effective_decision)
    if outcome.adjudication:
        return str(outcome.adjudication.decision)
    return ""


def confidence_label(outcome: AdjudicationOutcome | None) -> str:
    if outcome is None or outcome.adjudication is None:
        return ""
    return f"{outcome.adjudication.confidence:.2f}"


def outcome_detail(outcome: AdjudicationOutcome | None) -> str:
    if outcome is None:
        return "Candidate was identified but no adjudication result was returned."
    if outcome.adjudication:
        return outcome.adjudication.reasoning_summary
    if outcome.validation_errors:
        return "; ".join(outcome.validation_errors)
    if outcome.error_message:
        return outcome.error_message
    if outcome.resolution is AdjudicationResolution.UNAVAILABLE:
        return "Ollama was unavailable, so the candidate remains unresolved."
    return "Ollama did not return enough validated evidence to resolve this candidate."


def answer_from_report(report: VerificationReport, question: str) -> str:
    normalized = question.lower()
    if "overall margin" in normalized or "gross margin" in normalized:
        return (
            f"Overall gross margin is {format_percent(report.overall_gross_margin)}. "
            f"Customer sell is {format_money(report.customer_sell)}, distributor cost is "
            f"{format_money(report.distributor_cost)}, and gross profit is "
            f"{format_money(report.gross_profit)}."
        )
    if "unusual margin" in normalized or "line margin" in normalized:
        margin_warnings = [rule for rule in warnings_for(report) if rule.id.startswith("margin.")]
        if not margin_warnings:
            return "No individual or group margin warnings are present in the report."
        return " ".join(rule.message for rule in margin_warnings)
    if "msrp" in normalized or "exceed" in normalized:
        msrp_failures = [
            rule for rule in failures_for(report) if rule.id.startswith("pricing.msrp")
        ]
        if not msrp_failures:
            return "No confidently mapped customer SKU unit price exceeds source MSRP/list price."
        return " ".join(rule.message for rule in msrp_failures)
    if "ai" in normalized and "mapping" in normalized:
        return (
            f"{len(report.llm_adjudicated_match_ids)} match(es) were AI-adjudicated. "
            f"{len(report.unresolved_match_ids)} record id(s) remain unresolved."
        )
    if "date" in normalized or "valid" in normalized:
        date_results = [rule for rule in report.rule_results if rule.id.startswith("date.")]
        failures = [rule.message for rule in date_results if rule.status is RuleStatus.FAIL]
        warnings = [rule.message for rule in date_results if rule.status is RuleStatus.WARNING]
        if failures:
            return " ".join(failures)
        if warnings:
            return " ".join(warnings)
        return "Quote dates are compatible based only on dates extracted from the documents."
    if "fail" in normalized:
        failures = failures_for(report)
        if failures:
            return " ".join(rule.message for rule in failures)
        return (
            "This quote would fail for hard issues such as unreconciled totals, source validity "
            "failure, SKU price above MSRP, contradictory mapped identifiers, or overall gross "
            "margin outside 5%-20%."
        )
    if "evidence" in normalized:
        return first_evidence_answer(report)
    return report.summary


def first_evidence_answer(report: VerificationReport) -> str:
    for rule in [*failures_for(report), *warnings_for(report), *report.rule_results]:
        refs = [evidence_id(evidence) for evidence in rule.evidence]
        refs = [ref for ref in refs if ref]
        if refs:
            return f"{rule.name}: evidence references include {', '.join(refs[:8])}."
    return "No evidence references are available in the report."


def evidence_id(value: Any) -> str | None:
    return (
        value.source_record_id
        or value.excel_cell
        or value.excel_range
        or (f"pdf-page-{value.page_number}" if value.page_number else None)
    )


def format_money(value: Any | None) -> str:
    if value is None:
        return "n/a"
    return f"${value.amount:,.2f}"


def format_percent(value: Any | None) -> str:
    if value is None:
        return "n/a"
    return f"{value * 100:.2f}%"


def accepted_decision_count(outcomes: list[AdjudicationOutcome]) -> int:
    return sum(
        1
        for outcome in outcomes
        if outcome.effective_decision
        in {
            AdjudicationDecision.MATCH,
            AdjudicationDecision.BUNDLE_MATCH,
            AdjudicationDecision.PARTIAL_MATCH,
        }
        and outcome.resolution is AdjudicationResolution.MAY_RESOLVE
    )
