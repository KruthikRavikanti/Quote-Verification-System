from __future__ import annotations

from decimal import Decimal
from typing import Any

from quote_verifier.models import (
    MatchFieldCheck,
    RuleResult,
    RuleStatus,
    VerificationReport,
)


def one_sentence_summary(report: VerificationReport) -> str:
    failures = len(failures_for(report))
    review_warnings = len(review_required_warnings(report))
    if failures:
        return f"DO NOT SEND: {failures} hard verification failure(s) were found."
    if review_warnings:
        return f"REVIEW REQUIRED: {review_warnings} material ambiguity or review item(s) remain."
    return (
        "SAFE TO SEND: source pricing, totals, dates, mappings, MSRP, margin, "
        "and hard business checks passed."
    )


def recommended_next_action(report: VerificationReport) -> str:
    failures = failures_for(report)
    if failures:
        return "Do not send until hard failures are corrected and the quote is reverified."
    review_items = review_required_warnings(report)
    if review_items:
        return "Have a human reviewer resolve the highlighted ambiguity before sending."
    return "Quote can proceed to normal send workflow."


def passes_for(report: VerificationReport) -> list[RuleResult]:
    return [rule for rule in report.rule_results if rule.status is RuleStatus.PASS]


def warnings_for(report: VerificationReport) -> list[RuleResult]:
    return [rule for rule in report.rule_results if rule.status is RuleStatus.WARNING]


def failures_for(report: VerificationReport) -> list[RuleResult]:
    return [rule for rule in report.rule_results if rule.status is RuleStatus.FAIL]


def review_required_warnings(report: VerificationReport) -> list[RuleResult]:
    return [
        rule
        for rule in warnings_for(report)
        if rule.metadata.get("review_required") == 1
    ]


def normalized_report_summary(report: VerificationReport) -> dict[str, Any]:
    return {
        "verdict": report.verdict,
        "summary": report.summary,
        "recommended_next_action": report.recommended_next_action,
        "quote_metadata": {
            "distributor_quote_number": report.distributor_quote.quote_number,
            "supplier_quote_number": report.distributor_quote.supplier_quote_number,
            "customer_quote_number": report.customer_quote.quote_number,
            "customer_revision": report.customer_quote.revision,
            "customer_quote_date": report.customer_quote.quote_date.isoformat()
            if report.customer_quote.quote_date
            else None,
            "customer_valid_until": report.customer_quote.price_valid_until.isoformat()
            if report.customer_quote.price_valid_until
            else None,
            "distributor_generated": report.distributor_quote.quote_generation_date.isoformat()
            if report.distributor_quote.quote_generation_date
            else None,
            "distributor_expires": report.distributor_quote.quote_expiration_date.isoformat()
            if report.distributor_quote.quote_expiration_date
            else None,
        },
        "financials": {
            "customer_sell": money_amount(report.customer_sell),
            "distributor_cost": money_amount(report.distributor_cost),
            "gross_profit": money_amount(report.gross_profit),
            "gross_margin": decimal_text(report.overall_gross_margin),
            "gross_margin_percent": percent_text(report.overall_gross_margin),
            "markup": decimal_text(report.overall_markup),
            "markup_percent": percent_text(report.overall_markup),
        },
        "source_customer_validity": report.source_customer_validity,
        "match_coverage": report.match_coverage,
        "deterministic_matches": report.deterministic_match_ids,
        "llm_adjudicated_matches": report.llm_adjudicated_match_ids,
        "unresolved_matches": report.unresolved_match_ids,
        "matches": [
            {
                "id": match.id,
                "status": "AI_ADJUDICATED"
                if match.adjudicated_by == "ollama"
                else "DETERMINISTIC",
                "customer_line_id": match.customer_line_id,
                "distributor_line_ids": match.distributor_line_ids,
                "sku_check": check_payload(match.sku_check),
                "quantity_check": check_payload(match.quantity_check),
                "coverage_start_check": check_payload(match.coverage_start_check),
                "coverage_end_check": check_payload(match.coverage_end_check),
                "serial_number_check": check_payload(match.serial_number_check),
                "msrp_check": check_payload(match.msrp_check),
            }
            for match in report.match_results
        ],
        "passed_checks": [rule_payload(rule) for rule in passes_for(report)],
        "warnings": [rule_payload(rule) for rule in warnings_for(report)],
        "failures": [rule_payload(rule) for rule in failures_for(report)],
    }


def check_payload(check: MatchFieldCheck | None) -> dict[str, Any] | None:
    if check is None:
        return None
    return {
        "status": check.status,
        "customer_value": check.customer_value,
        "distributor_value": check.distributor_value,
        "evidence_ids": check.evidence_ids,
        "message": check.message,
    }


def rule_payload(rule: RuleResult) -> dict[str, Any]:
    return {
        "id": rule.id,
        "name": rule.name,
        "status": rule.status,
        "message": rule.message,
        "affected_record_ids": rule.affected_record_ids,
        "metadata": rule.metadata,
        "evidence": [
            evidence.source_record_id
            or evidence.excel_cell
            or evidence.excel_range
            or (f"pdf-page-{evidence.page_number}" if evidence.page_number else None)
            for evidence in rule.evidence
        ],
    }


def money_amount(value: Any | None) -> str | None:
    if value is None:
        return None
    return str(value.amount)


def decimal_text(value: Decimal | None) -> str | None:
    return str(value) if value is not None else None


def percent_text(value: Decimal | None) -> str | None:
    if value is None:
        return None
    return f"{(value * Decimal('100')).quantize(Decimal('0.01'))}%"
