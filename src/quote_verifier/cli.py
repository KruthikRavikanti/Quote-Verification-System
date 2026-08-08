from __future__ import annotations

import json
from decimal import Decimal
from pathlib import Path
from typing import Annotated, Any

import typer
from rich.console import Console, Group
from rich.json import JSON
from rich.markdown import Markdown
from rich.panel import Panel
from rich.prompt import Prompt
from rich.table import Table
from rich.text import Text

from quote_verifier.agent import (
    AgentRun,
    QuoteVerificationAgent,
    adjudication_details,
    adjudication_metrics,
    evidence_id,
    format_money,
    format_percent,
)
from quote_verifier.models import RuleResult, RuleStatus, Verdict, VerificationReport
from quote_verifier.report import (
    failures_for,
    normalized_report_summary,
    warnings_for,
)

app = typer.Typer(no_args_is_help=True, help="Terminal quote verification agent.")
console = Console()
DEFAULT_REPORT_PATH = Path("reports/report.json")


@app.command()
def verify(
    source: Annotated[Path, typer.Option("--source", exists=True, readable=True)],
    customer: Annotated[Path, typer.Option("--customer", exists=True, readable=True)],
    debug: Annotated[
        bool,
        typer.Option("--debug", help="Show parser/matcher diagnostics."),
    ] = False,
    json_output: Annotated[
        Path,
        typer.Option(
            "--json-output",
            help="Write normalized VerificationReport JSON. Always generated.",
        ),
    ] = DEFAULT_REPORT_PATH,
    evidence: Annotated[
        bool,
        typer.Option("--evidence", help="Show expanded evidence references."),
    ] = False,
) -> None:
    """Verify a customer quote against the distributor source quote."""

    agent = QuoteVerificationAgent()
    try:
        with console.status(
            "Parsing documents, matching lines, and running Ollama when needed...",
            spinner="dots",
        ):
            run = agent.run(
                source_path=source,
                customer_path=customer,
                debug=debug,
            )
    except Exception as exc:
        console.print(f"[bold red]Verification failed:[/] {exc}")
        raise typer.Exit(1) from exc

    render_verification_report(run, show_evidence=evidence, debug=debug)
    write_json_report(run, json_output)
    console.print(f"\n[dim]JSON report written to {json_output}[/dim]")


@app.command()
def inspect(
    source: Annotated[Path, typer.Option("--source", exists=True, readable=True)],
    customer: Annotated[Path, typer.Option("--customer", exists=True, readable=True)],
) -> None:
    """Display extracted normalized records and matching diagnostics."""

    agent = QuoteVerificationAgent()
    try:
        payload = agent.inspect(source_path=source, customer_path=customer)
    except Exception as exc:
        console.print(f"[bold red]Inspection failed:[/] {exc}")
        raise typer.Exit(1) from exc

    console.print(header_text())
    console.print(
        Panel(JSON(json.dumps(payload["distributor"], indent=2, default=str)), title="Distributor")
    )
    console.print(
        Panel(JSON(json.dumps(payload["customer"], indent=2, default=str)), title="Customer")
    )
    console.print(
        Panel(JSON(json.dumps(payload["matching"], indent=2, default=str)), title="Matching")
    )


@app.command()
def chat(
    source: Annotated[Path, typer.Option("--source", exists=True, readable=True)],
    customer: Annotated[Path, typer.Option("--customer", exists=True, readable=True)],
    debug: Annotated[
        bool,
        typer.Option("--debug", help="Show verification diagnostics first."),
    ] = False,
) -> None:
    """Run verification once, then answer questions about the fixed report."""

    agent = QuoteVerificationAgent()
    try:
        with console.status(
            "Parsing documents, matching lines, and running Ollama when needed...",
            spinner="dots",
        ):
            run = agent.run(
                source_path=source,
                customer_path=customer,
                explain=False,
                debug=debug,
            )
    except Exception as exc:
        console.print(f"[bold red]Verification failed:[/] {exc}")
        raise typer.Exit(1) from exc

    render_verification_report(run, show_evidence=False, debug=debug)
    console.print("\n[dim]Ask about the verified report. Type 'exit' or 'quit' to leave.[/dim]")
    while True:
        question = Prompt.ask("\n[bold cyan]quote-verifier[/bold cyan]")
        if question.strip().lower() in {"exit", "quit", "q"}:
            break
        answer = agent.answer_question(
            report=run.report,
            question=question,
        )
        console.print(Panel(Markdown(answer), title="Answer", border_style="cyan"))


def render_verification_report(
    run: AgentRun,
    *,
    show_evidence: bool,
    debug: bool,
) -> None:
    report = run.report
    console.print(header_text())
    console.print(verdict_text(report.verdict))
    console.print(summary_table(report))
    console.print(checks_table(report))
    console.print(ai_table(run))
    console.print(matches_table(report, show_details=show_evidence or debug))
    render_rule_section(
        "Warnings",
        warnings_for(report),
        style="yellow",
        show_evidence=show_evidence,
    )
    render_rule_section("Failures", failures_for(report), style="red", show_evidence=show_evidence)
    if run.explanation:
        console.print(Panel(Markdown(run.explanation), title="AI Explanation", border_style="cyan"))
    console.print(Panel(verdict_text(report.verdict, compact=True), title="Verdict"))
    if debug:
        console.print(debug_panel(run))


def header_text() -> Text:
    text = Text("DYNAMIX QUOTE VERIFIER", style="bold")
    text.append("\n" + "\u2500" * 40, style="dim")
    return text


def verdict_text(verdict: Verdict, *, compact: bool = False) -> Text:
    label = verdict.replace("_", " ")
    style = {
        Verdict.SAFE_TO_SEND: "bold green",
        Verdict.REVIEW_REQUIRED: "bold yellow",
        Verdict.DO_NOT_SEND: "bold red",
    }[verdict]
    return Text(label if compact else f"\n{label}\n", style=style)


def summary_table(report: VerificationReport) -> Table:
    table = Table.grid(padding=(0, 2))
    table.add_column(style="bold")
    table.add_column()
    customer_revision = (
        f" Rev {report.customer_quote.revision}" if report.customer_quote.revision else ""
    )
    table.add_row("Customer Quote", f"{report.customer_quote.quote_number}{customer_revision}")
    table.add_row("Distributor Quote", report.distributor_quote.quote_number)
    table.add_row("", "")
    table.add_row("Customer Sell", format_money(report.customer_sell))
    table.add_row("Distributor Cost", format_money(report.distributor_cost))
    table.add_row("Gross Profit", format_money(report.gross_profit))
    table.add_row("Gross Margin", format_percent(report.overall_gross_margin))
    return table


def checks_table(report: VerificationReport) -> Table:
    table = Table(show_header=False, box=None, padding=(0, 2))
    table.add_column("Check", style="bold")
    table.add_column("Value", justify="right")
    table.add_column("Status", justify="center")
    mapped = report.match_coverage.get("mapped_line_count", 0)
    customer_lines = report.match_coverage.get("customer_line_count", 0)
    table.add_row(
        "Margin Requirement",
        "5% - 20%",
        styled_status(rule_status(report, "margin.overall")),
    )
    table.add_row(
        "SKU Above MSRP",
        str(msrp_failure_count(report)),
        styled_status(rule_status(report, "pricing.msrp")),
    )
    table.add_row(
        "Matched Items",
        f"{mapped}/{customer_lines}",
        styled_status(rule_status(report, "mapping.coverage")),
    )
    table.add_row("Quote Dates Compatible", "", styled_status(prefix_status(report, "date.")))
    table.add_row(
        "Coverage Dates Matched",
        (
            f"{report.match_coverage.get('coverage_matched_count', 0)}/"
            f"{report.match_coverage.get('coverage_checked_count', 0)}"
        ),
        styled_status(rule_status(report, "coverage_dates.matched")),
    )
    table.add_row(
        "Serial Numbers Compatible",
        (
            f"{report.match_coverage.get('serial_matched_count', 0)}/"
            f"{report.match_coverage.get('serial_applicable_count', 0)}"
        ),
        styled_status(rule_status(report, "serial_numbers.compatible")),
    )
    table.add_row(
        "SKU / Quantity Matches",
        (
            f"{report.match_coverage.get('sku_quantity_matched_count', 0)}/"
            f"{report.match_coverage.get('sku_quantity_checked_count', 0)}"
        ),
        styled_status(rule_status(report, "sku_quantity.matched")),
    )
    table.add_row("Totals Reconcile", "", styled_status(prefix_status(report, "arithmetic.")))
    return table


def ai_table(run: AgentRun) -> Panel:
    metrics = adjudication_metrics(run)
    summary = Table.grid(padding=(0, 2))
    summary.add_column(style="bold")
    summary.add_column(justify="right")
    summary.add_row("Ambiguous mappings identified", str(metrics["ambiguous"]))
    summary.add_row("Reviewed by AI", str(metrics["reviewed"]))
    summary.add_row("Resolved with evidence", str(metrics["resolved"]))
    summary.add_row("Unresolved", str(metrics["unresolved"]))
    if metrics["unavailable"]:
        summary.add_row("Unavailable", str(metrics["unavailable"]))
    if metrics["invalid"]:
        summary.add_row("Invalid responses", str(metrics["invalid"]))
    if metrics["unsure"]:
        summary.add_row("Returned UNSURE", str(metrics["unsure"]))
    if metrics["review_required"]:
        summary.add_row("Low-confidence review", str(metrics["review_required"]))

    details = adjudication_details(run)
    if not details:
        return Panel(summary, title="AI Adjudication", border_style="cyan")

    detail_table = Table(show_header=True, header_style="bold", expand=True)
    detail_table.add_column("Candidate", ratio=2, overflow="fold")
    detail_table.add_column("Outcome", width=22, overflow="fold")
    detail_table.add_column("Decision", width=12, overflow="fold")
    detail_table.add_column("Detail", ratio=4, overflow="fold")
    for item in details:
        detail_table.add_row(
            item["candidate"],
            item["outcome"],
            item["decision"],
            item["detail"],
        )

    return Panel(
        Group(summary, Text(""), detail_table),
        title="AI Adjudication",
        border_style="cyan",
    )


def matches_table(report: VerificationReport, *, show_details: bool) -> Panel:
    if show_details:
        return detailed_matches_panel(report)

    table = Table(show_header=True, header_style="bold", expand=True)
    table.add_column("Status", width=15, no_wrap=True)
    table.add_column("Item", ratio=3, overflow="fold")
    table.add_column("Coverage", ratio=2, overflow="fold")
    table.add_column("Serial", width=8)
    table.add_column("Result", width=12, overflow="fold")
    customer_by_id = {line.id: line for line in report.customer_quote.lines}
    source_by_id = {line.id: line for line in report.distributor_quote.lines}
    for match in report.match_results:
        status = "AI_ADJUDICATED" if match.adjudicated_by == "ollama" else "DETERMINISTIC"
        customer_line = customer_by_id.get(match.customer_line_id or "")
        source_line = (
            source_by_id.get(match.distributor_line_ids[0])
            if match.distributor_line_ids
            else None
        )
        table.add_row(
            status,
            match_item_label(match, customer_line, source_line),
            coverage_label(match, show_details=show_details),
            single_status(match.serial_number_check),
            match_result_label(match),
        )
    for unresolved_id in report.unresolved_match_ids:
        table.add_row("UNRESOLVED", unresolved_id, "", "", "REVIEW")
    if not report.match_results and not report.unresolved_match_ids:
        table.add_row("NONE", "No match records", "", "", "")
    return Panel(table, title="Matches", border_style="blue")


def detailed_matches_panel(report: VerificationReport) -> Panel:
    table = Table(show_header=False, box=None, expand=True, padding=(0, 1))
    table.add_column("Match", overflow="fold")
    customer_by_id = {line.id: line for line in report.customer_quote.lines}
    source_by_id = {line.id: line for line in report.distributor_quote.lines}
    for match in report.match_results:
        customer_line = customer_by_id.get(match.customer_line_id or "")
        source_line = (
            source_by_id.get(match.distributor_line_ids[0])
            if match.distributor_line_ids
            else None
        )
        table.add_row(detailed_match_block(match, customer_line, source_line))
    for unresolved_id in report.unresolved_match_ids:
        table.add_row(f"UNRESOLVED | {unresolved_id} | REVIEW")
    if not report.match_results and not report.unresolved_match_ids:
        table.add_row("No match records")
    return Panel(table, title="Matches", border_style="blue")


def detailed_match_block(match: Any, customer_line: Any | None, source_line: Any | None) -> str:
    status = "AI_ADJUDICATED" if match.adjudicated_by == "ollama" else "DETERMINISTIC"
    sku = (
        (match.sku_check.customer_value if match.sku_check else None)
        or (customer_line.sku if customer_line else "")
        or "unknown SKU"
    )
    quantity = display_quantity(
        match.quantity_check.customer_value if match.quantity_check else None
    )
    customer_price = format_money(customer_line.unit_price) if customer_line else "n/a"
    source_cost = format_money(source_line.reseller_unit_price) if source_line else "n/a"
    coverage_status = paired_status(match.coverage_start_check, match.coverage_end_check)
    serial_status = single_status(match.serial_number_check)
    customer_range = coverage_range(match, side="customer")
    distributor_range = coverage_range(match, side="distributor")
    price_line = (
        f"Qty: {quantity or 'n/a'} | Customer Price: {customer_price} | "
        f"Source Cost: {source_cost}"
    )
    identity_line = (
        f"Serial: {serial_status} | SKU: {single_status(match.sku_check)} | "
        f"Quantity: {single_status(match.quantity_check)} | "
        f"MSRP: {single_status(match.msrp_check)}"
    )
    return "\n".join(
        [
            f"{status} | {sku} | {match_result_label(match)}",
            price_line,
            f"Coverage: {coverage_status}",
            f"  Customer: {customer_range or 'missing'}",
            f"  Distributor: {distributor_range or 'missing'}",
            identity_line,
        ]
    )


def coverage_range(match: Any, *, side: str) -> str:
    start_check = match.coverage_start_check
    end_check = match.coverage_end_check
    if not start_check or not end_check:
        return ""
    if side == "customer":
        return date_range(start_check.customer_value, end_check.customer_value)
    return date_range(start_check.distributor_value, end_check.distributor_value)


def match_item_label(match: Any, customer_line: Any | None, source_line: Any | None) -> str:
    sku = (
        (match.sku_check.customer_value if match.sku_check else None)
        or (customer_line.sku if customer_line else "")
        or ""
    )
    quantity = display_quantity(
        match.quantity_check.customer_value if match.quantity_check else None
    )
    customer_price = format_money(customer_line.unit_price) if customer_line else ""
    source_cost = format_money(source_line.reseller_unit_price) if source_line else ""
    parts = [sku]
    details = [
        f"Qty {quantity}" if quantity else "",
        f"Cust {customer_price}" if customer_price else "",
        f"Src {source_cost}" if source_cost else "",
    ]
    if any(details):
        parts.append(" | ".join(detail for detail in details if detail))
    return "\n".join(parts)


def coverage_label(match: Any, *, show_details: bool) -> str:
    status = paired_status(match.coverage_start_check, match.coverage_end_check)
    if not show_details:
        return status
    start_check = match.coverage_start_check
    end_check = match.coverage_end_check
    if not start_check or not end_check:
        return status
    customer_range = date_range(start_check.customer_value, end_check.customer_value)
    distributor_range = date_range(start_check.distributor_value, end_check.distributor_value)
    if not customer_range and not distributor_range:
        return status
    return "\n".join(
        part
        for part in (
            status,
            f"C {customer_range}" if customer_range else "",
            f"D {distributor_range}" if distributor_range else "",
        )
        if part
    )


def date_range(start: str | None, end: str | None) -> str:
    if start and end:
        return f"{start} -> {end}"
    if start:
        return f"{start} -> ?"
    if end:
        return f"? -> {end}"
    return ""


def display_quantity(value: str | None) -> str:
    if not value:
        return ""
    try:
        decimal_value = Decimal(value)
    except Exception:
        return value
    if decimal_value == decimal_value.to_integral_value():
        return format(decimal_value.quantize(Decimal("1")), "f")
    return format(decimal_value.normalize(), "f")


def paired_status(*checks: Any) -> str:
    statuses = [check.status for check in checks if check is not None]
    if not statuses:
        return ""
    return aggregate_status_values(statuses)


def single_status(check: Any | None) -> str:
    if check is None:
        return ""
    if not check.customer_value and not check.distributor_value:
        return "N/A"
    return str(check.status)


def match_result_label(match: Any) -> str:
    checks = [
        match.sku_check,
        match.quantity_check,
        match.coverage_start_check,
        match.coverage_end_check,
        match.serial_number_check,
        match.msrp_check,
    ]
    statuses = [check.status for check in checks if check is not None]
    if RuleStatus.FAIL in statuses:
        if (
            (
                match.coverage_start_check
                and match.coverage_start_check.status is RuleStatus.FAIL
            )
            or (
                match.coverage_end_check
                and match.coverage_end_check.status is RuleStatus.FAIL
            )
        ):
            return "FAIL - COVERAGE DATE MISMATCH"
        if match.serial_number_check and match.serial_number_check.status is RuleStatus.FAIL:
            return "FAIL - SERIAL MISMATCH"
        return "FAIL"
    if RuleStatus.WARNING in statuses:
        return "WARNING"
    return "PASS"


def aggregate_status_values(statuses: list[RuleStatus]) -> str:
    if RuleStatus.FAIL in statuses:
        return str(RuleStatus.FAIL)
    if RuleStatus.WARNING in statuses:
        return str(RuleStatus.WARNING)
    return str(RuleStatus.PASS)


def render_rule_section(
    title: str,
    rules: list[RuleResult],
    *,
    style: str,
    show_evidence: bool,
) -> None:
    if not rules:
        console.print(Panel("None", title=title, border_style=style))
        return
    table = Table(show_header=True, header_style="bold", expand=True)
    table.add_column("Rule", width=28, overflow="fold")
    table.add_column("Message", overflow="fold")
    if show_evidence:
        table.add_column("Evidence", overflow="fold")
    for rule in rules:
        row = [rule.id, rule.message]
        if show_evidence:
            row.append(", ".join(filter(None, (evidence_id(item) for item in rule.evidence))))
        table.add_row(*row)
    console.print(Panel(table, title=title, border_style=style))


def debug_panel(run: AgentRun) -> Panel:
    payload = {
        "debug_messages": run.debug_messages,
        "candidate_count": len(run.match_plan.candidate_matches),
        "contradiction_count": len(run.match_plan.contradictions),
        "llm_outcomes": adjudication_details(run),
    }
    return Panel(
        JSON(json.dumps(payload, indent=2, default=str)),
        title="Debug",
        border_style="dim",
    )


def write_json_report(run: AgentRun, output_path: Path) -> None:
    payload: dict[str, Any] = normalized_report_summary(run.report)
    payload["ai_adjudication"] = adjudication_metrics(run)
    payload["ai_adjudication_details"] = adjudication_details(run)
    if run.explanation:
        payload["ai_explanation"] = run.explanation
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(payload, indent=2, default=str) + "\n")


def rule_status(report: VerificationReport, rule_id: str) -> RuleStatus:
    rules = [rule for rule in report.rule_results if rule.id == rule_id]
    return aggregate_status(rules)


def prefix_status(report: VerificationReport, prefix: str) -> RuleStatus:
    rules = [rule for rule in report.rule_results if rule.id.startswith(prefix)]
    return aggregate_status(rules)


def aggregate_status(rules: list[RuleResult]) -> RuleStatus:
    if any(rule.status is RuleStatus.FAIL for rule in rules):
        return RuleStatus.FAIL
    if any(rule.status is RuleStatus.WARNING for rule in rules):
        return RuleStatus.WARNING
    return RuleStatus.PASS


def styled_status(status: RuleStatus) -> Text:
    style = {
        RuleStatus.PASS: "bold green",
        RuleStatus.WARNING: "bold yellow",
        RuleStatus.FAIL: "bold red",
    }[status]
    return Text(status, style=style)


def msrp_failure_count(report: VerificationReport) -> int:
    return len([rule for rule in failures_for(report) if rule.id.startswith("pricing.msrp")])


if __name__ == "__main__":
    app()
