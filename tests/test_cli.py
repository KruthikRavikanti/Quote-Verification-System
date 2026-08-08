from __future__ import annotations

import json
from decimal import Decimal
from pathlib import Path
from typing import Any

from typer.testing import CliRunner

from quote_verifier import cli as cli_module
from quote_verifier.adjudicator import AdjudicationOutcome, AdjudicationResolution
from quote_verifier.agent import AgentRun
from quote_verifier.matching import MatchingPlan
from quote_verifier.models import (
    AdjudicationDecision,
    CandidateMatch,
    CustomerQuote,
    DistributorQuote,
    MatchResult,
    Money,
    RuleResult,
    RuleStatus,
    SourceEvidence,
    Verdict,
    VerificationReport,
)

runner = CliRunner()


def money(value: str) -> Money:
    return Money(amount=value)


def evidence(record_id: str) -> SourceEvidence:
    return SourceEvidence(source_kind="derived", source_record_id=record_id)


def fake_report() -> VerificationReport:
    distributor = DistributorQuote(
        document_path=Path("source.xls"),
        quote_number="SWS16504843-V4",
    )
    customer = CustomerQuote(
        document_path=Path("customer.pdf"),
        quote_number="20260318.1316",
        revision="03",
    )
    rules = [
        RuleResult(
            id="margin.overall",
            name="Overall gross margin is within 5%-20%",
            status=RuleStatus.PASS,
            message="Overall gross margin is 10.00% using gross margin, not markup.",
            evidence=[evidence("financials")],
        ),
        RuleResult(
            id="pricing.msrp",
            name="Customer unit price does not exceed source MSRP",
            status=RuleStatus.PASS,
            message="No SKU exceeded MSRP.",
            evidence=[evidence("pricing")],
        ),
        RuleResult(
            id="mapping.coverage",
            name="All source and customer lines have supported mappings",
            status=RuleStatus.PASS,
            message="All lines mapped.",
            evidence=[evidence("mapping")],
        ),
        RuleResult(
            id="date.customer_validity_window",
            name="Customer validity does not exceed source validity",
            status=RuleStatus.PASS,
            message="Dates are compatible.",
            evidence=[evidence("dates")],
        ),
        RuleResult(
            id="arithmetic.reconciliation",
            name="Arithmetic and totals reconcile",
            status=RuleStatus.PASS,
            message="Totals reconcile.",
            evidence=[evidence("totals")],
        ),
    ]
    return VerificationReport(
        id="report-1",
        verdict=Verdict.SAFE_TO_SEND,
        distributor_quote=distributor,
        customer_quote=customer,
        match_results=[
            MatchResult(
                id="match-1",
                decision="MATCH",
                adjudicated_by="deterministic",
                customer_line_id="c-1",
                distributor_line_ids=["d-1"],
                confidence=Decimal("0.95"),
                rationale="Exact deterministic match.",
                evidence=[evidence("match")],
            )
        ],
        rule_results=rules,
        summary=(
            "SAFE TO SEND: source pricing, totals, dates, mappings, MSRP, "
            "and margin checks passed."
        ),
        recommended_next_action="Quote can proceed to normal send workflow.",
        distributor_cost=money("90.00"),
        customer_sell=money("100.00"),
        gross_profit=money("10.00"),
        overall_gross_margin=Decimal("0.1000"),
        overall_markup=Decimal("0.1111"),
        match_coverage={
            "source_line_count": 1,
            "customer_line_count": 1,
            "customer_group_count": 0,
            "mapped_line_count": 1,
            "unresolved_customer_line_count": 0,
            "unresolved_distributor_line_count": 0,
        },
        deterministic_match_ids=["match-1"],
    )


def fake_run() -> AgentRun:
    return AgentRun(
        distributor_quote=fake_report().distributor_quote,
        customer_quote=fake_report().customer_quote,
        match_plan=MatchingPlan(),
        ambiguous_candidates=[],
        llm_outcomes=[],
        report=fake_report(),
        debug_messages=["debug-message"],
    )


def fake_run_with_invalid_ai_response() -> AgentRun:
    return AgentRun(
        distributor_quote=fake_report().distributor_quote,
        customer_quote=fake_report().customer_quote,
        match_plan=MatchingPlan(),
        ambiguous_candidates=[
            CandidateMatch(
                id="candidate:line:c-1:d-1-d-2",
                customer_line_id="c-1",
                customer_line_ids=["c-1"],
                distributor_line_ids=["d-1", "d-2"],
                requires_llm=True,
                reasons=["duplicate SKU occurrence requires adjudication"],
            )
        ],
        llm_outcomes=[
            AdjudicationOutcome(
                available=True,
                valid=False,
                resolution=AdjudicationResolution.INVALID,
                effective_decision=AdjudicationDecision.UNSURE,
                validation_errors=["malformed JSON response"],
                model="fake-model",
            )
        ],
        report=fake_report(),
        debug_messages=["debug-message"],
    )


class FakeAgent:
    def __init__(self) -> None:
        self.run_calls: list[dict[str, Any]] = []
        self.inspect_calls: list[dict[str, Any]] = []
        self.answer_calls: list[dict[str, Any]] = []

    def run(self, **kwargs: Any) -> AgentRun:
        self.run_calls.append(kwargs)
        return fake_run()

    def inspect(self, **kwargs: Any) -> dict[str, Any]:
        self.inspect_calls.append(kwargs)
        return {
            "distributor": {"quote_number": "SWS16504843-V4", "line_count": 1},
            "customer": {"quote_number": "20260318.1316", "line_count": 1},
            "matching": {"ambiguous_candidate_count": 0},
        }

    def answer_question(self, **kwargs: Any) -> str:
        self.answer_calls.append(kwargs)
        return "Overall gross margin is 10.00%."


def write_inputs(tmp_path: Path) -> tuple[Path, Path]:
    source = tmp_path / "source.xls"
    customer = tmp_path / "customer.pdf"
    source.write_text("source")
    customer.write_text("customer")
    return source, customer


def test_verify_command_renders_report_and_writes_json(
    tmp_path: Path,
    monkeypatch: Any,
) -> None:
    source, customer = write_inputs(tmp_path)
    fake_agent = FakeAgent()
    monkeypatch.setattr(cli_module, "QuoteVerificationAgent", lambda: fake_agent)
    monkeypatch.chdir(tmp_path)

    result = runner.invoke(
        cli_module.app,
        [
            "verify",
            "--source",
            str(source),
            "--customer",
            str(customer),
        ],
    )
    json_output = tmp_path / "reports" / "report.json"
    assert json_output.exists()
    payload = json.loads(json_output.read_text())

    assert result.exit_code == 0, result.output
    assert "DYNAMIX QUOTE VERIFIER" in result.output
    assert "SAFE TO SEND" in result.output
    assert "DETERMINISTIC" in result.output
    assert "JSON report written to reports/report.json" in result.output
    assert "use_llm" not in fake_agent.run_calls[0]
    assert payload["verdict"] == "SAFE_TO_SEND"


def test_verify_command_shows_ai_candidate_outcome_details(
    tmp_path: Path,
    monkeypatch: Any,
) -> None:
    source, customer = write_inputs(tmp_path)
    fake_agent = FakeAgent()
    monkeypatch.setattr(fake_agent, "run", lambda **_: fake_run_with_invalid_ai_response())
    monkeypatch.setattr(cli_module, "QuoteVerificationAgent", lambda: fake_agent)
    monkeypatch.chdir(tmp_path)

    result = runner.invoke(
        cli_module.app,
        [
            "verify",
            "--source",
            str(source),
            "--customer",
            str(customer),
        ],
    )
    payload = json.loads((tmp_path / "reports" / "report.json").read_text())

    assert result.exit_code == 0, result.output
    assert "INVALID_RESPONSE" in result.output
    assert "malformed JSON" in result.output
    assert "response" in result.output
    assert payload["ai_adjudication_details"][0]["outcome"] == "INVALID_RESPONSE"
    assert payload["ai_adjudication_details"][0]["detail"] == "malformed JSON response"


def test_verify_help_has_no_as_of_flag() -> None:
    result = runner.invoke(cli_module.app, ["verify", "--help"])

    assert result.exit_code == 0
    assert "--source" in result.output
    assert "--customer" in result.output
    assert "--json-output" in result.output
    assert "--no-llm" not in result.output
    assert "--as-of" not in result.output


def test_inspect_command_displays_normalized_payload(
    tmp_path: Path,
    monkeypatch: Any,
) -> None:
    source, customer = write_inputs(tmp_path)
    fake_agent = FakeAgent()
    monkeypatch.setattr(cli_module, "QuoteVerificationAgent", lambda: fake_agent)

    result = runner.invoke(
        cli_module.app,
        ["inspect", "--source", str(source), "--customer", str(customer)],
    )

    assert result.exit_code == 0, result.output
    assert "Distributor" in result.output
    assert "Customer" in result.output
    assert "Matching" in result.output
    assert fake_agent.inspect_calls


def test_chat_command_answers_then_exits(
    tmp_path: Path,
    monkeypatch: Any,
) -> None:
    source, customer = write_inputs(tmp_path)
    fake_agent = FakeAgent()
    monkeypatch.setattr(cli_module, "QuoteVerificationAgent", lambda: fake_agent)

    result = runner.invoke(
        cli_module.app,
        ["chat", "--source", str(source), "--customer", str(customer)],
        input="What is the overall margin?\nexit\n",
    )

    assert result.exit_code == 0, result.output
    assert "Overall gross margin is 10.00%" in result.output
    assert "use_llm" not in fake_agent.answer_calls[0]
