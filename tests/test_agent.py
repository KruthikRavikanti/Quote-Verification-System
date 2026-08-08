from __future__ import annotations

from datetime import date
from pathlib import Path
from typing import Any

from quote_verifier.adjudicator import (
    AdjudicationOutcome,
    AdjudicationResolution,
)
from quote_verifier.agent import QuoteVerificationAgent, answer_from_report
from quote_verifier.models import (
    CustomerGroup,
    CustomerQuote,
    DistributorQuote,
    Money,
    QuoteLine,
    QuoteTerm,
    SourceEvidence,
    Verdict,
)
from quote_verifier.report import warnings_for


class FakeParser:
    def __init__(self, quote: Any) -> None:
        self.quote = quote
        self.paths: list[Path] = []

    def parse(self, path: Path) -> Any:
        self.paths.append(path)
        return self.quote


class FakeAdjudicator:
    def __init__(self) -> None:
        self.calls: list[Any] = []

    def adjudicate_candidate(self, **kwargs: Any) -> AdjudicationOutcome:
        self.calls.append(kwargs)
        return AdjudicationOutcome(
            available=False,
            valid=False,
            resolution=AdjudicationResolution.UNAVAILABLE,
            effective_decision="UNSURE",
            model="fake-model",
            semantic_adjudication_unavailable=True,
        )


class FakeChatClient:
    def __init__(self, content: str) -> None:
        self.content = content
        self.calls: list[dict[str, Any]] = []

    def chat(self, **kwargs: Any) -> dict[str, Any]:
        self.calls.append(kwargs)
        return {"message": {"content": self.content}}


def money(value: str) -> Money:
    return Money(amount=value)


def quote_term(term_id: str, text: str) -> QuoteTerm:
    return QuoteTerm(
        id=term_id,
        name="Terms",
        value=text,
        evidence=[
            SourceEvidence(
                source_kind="derived",
                source_record_id=f"evidence:{term_id}",
                original_text=text,
            )
        ],
    )


def distributor_line(
    line_id: str,
    *,
    sku: str,
    reseller: str = "90.00",
    list_price: str = "250.00",
    start: date | None = date(2026, 5, 1),
    serial: str | None = None,
) -> QuoteLine:
    return QuoteLine(
        id=f"d-{line_id}",
        source_record_id=f"dist-{line_id}",
        line_number=line_id,
        sku=sku,
        description=f"{sku} distributor line",
        quantity="1",
        list_unit_price=money(list_price),
        list_extended_price=money(list_price),
        reseller_unit_price=money(reseller),
        reseller_extended_price=money(reseller),
        service_start_date=start,
        service_end_date=date(2027, 4, 30) if start else None,
        serial_number=serial,
    )


def customer_line(
    line_id: str,
    *,
    sku: str,
    unit: str = "100.00",
    start: date | None = date(2026, 5, 1),
    serial: str | None = None,
) -> QuoteLine:
    return QuoteLine(
        id=f"c-{line_id}",
        source_record_id=f"cust-{line_id}",
        customer_group_id="g-1",
        line_number=line_id,
        sku=sku,
        description=f"{sku} customer line",
        quantity="1",
        unit_price=money(unit),
        extended_price=money(unit),
        service_start_date=start,
        service_end_date=date(2027, 4, 30) if start else None,
        serial_number=serial,
    )


def distributor_quote(lines: list[QuoteLine]) -> DistributorQuote:
    list_total = sum(line.list_extended_price.amount for line in lines if line.list_extended_price)
    reseller_total = sum(
        line.reseller_extended_price.amount for line in lines if line.reseller_extended_price
    )
    return DistributorQuote(
        document_path=Path("source.xls"),
        quote_number="D-1",
        quote_generation_date=date(2026, 4, 1),
        quote_expiration_date=date(2026, 4, 30),
        lines=lines,
        terms=[],
        total_list_price=money(str(list_total)),
        total_reseller_price=money(str(reseller_total)),
    )


def customer_quote(lines: list[QuoteLine]) -> CustomerQuote:
    total = sum(line.extended_price.amount for line in lines if line.extended_price)
    group = CustomerGroup(
        id="g-1",
        source_record_id="cust:g-1",
        name="Customer Group",
        extended_price=money(str(total)),
        coverage_start_date=date(2026, 5, 1),
        coverage_end_date=date(2027, 4, 30),
        product_lines=lines,
    )
    return CustomerQuote(
        document_path=Path("customer.pdf"),
        quote_number="C-1",
        revision="01",
        quote_date=date(2026, 4, 10),
        price_valid_until=date(2026, 4, 30),
        groups=[group],
        lines=lines,
        terms=[],
        grand_total=money(str(total)),
    )


def ambiguous_quotes() -> tuple[DistributorQuote, CustomerQuote]:
    source = distributor_quote(
        [
            distributor_line("1", sku="RS-A", start=date(2026, 5, 1)),
            distributor_line("2", sku="RS-A", start=date(2026, 6, 1)),
            distributor_line("3", sku="RS-B", serial="SN-B"),
        ]
    )
    customer = customer_quote(
        [
            customer_line("1", sku="RS-A", unit="200.00", start=None),
            customer_line("2", sku="RS-B", unit="100.00", serial="SN-B"),
        ]
    )
    return source, customer


def deterministic_multiset_quotes() -> tuple[DistributorQuote, CustomerQuote]:
    source = distributor_quote(
        [
            distributor_line("1", sku="RS-A"),
            distributor_line("2", sku="RS-A"),
        ]
    )
    customer = customer_quote(
        [
            customer_line("1", sku="RS-A"),
            customer_line("2", sku="RS-A"),
        ]
    )
    return source, customer


def make_agent(
    source: DistributorQuote,
    customer: CustomerQuote,
    *,
    adjudicator: FakeAdjudicator | None = None,
    chat_client: FakeChatClient | None = None,
) -> QuoteVerificationAgent:
    return QuoteVerificationAgent(
        distributor_parser=FakeParser(source),
        customer_parser=FakeParser(customer),
        adjudicator=adjudicator or FakeAdjudicator(),
        chat_client=chat_client or FakeChatClient("Short explanation."),
    )


def test_agent_sends_only_unresolved_ambiguous_candidates_to_ollama() -> None:
    source, customer = ambiguous_quotes()
    adjudicator = FakeAdjudicator()

    run = make_agent(source, customer, adjudicator=adjudicator).run(
        source_path=Path("source.xls"),
        customer_path=Path("customer.pdf"),
        explain=False,
    )

    assert len(run.ambiguous_candidates) == 1
    assert len(adjudicator.calls) == 1
    assert run.report.verdict is Verdict.REVIEW_REQUIRED
    assert any(rule.id == "llm.semantic_unavailable" for rule in warnings_for(run.report))


def test_agent_does_not_send_deterministically_resolvable_multiset_to_ollama() -> None:
    source, customer = deterministic_multiset_quotes()
    adjudicator = FakeAdjudicator()

    run = make_agent(source, customer, adjudicator=adjudicator).run(
        source_path=Path("source.xls"),
        customer_path=Path("customer.pdf"),
        explain=False,
    )

    assert run.ambiguous_candidates == []
    assert adjudicator.calls == []
    assert run.report.verdict is Verdict.SAFE_TO_SEND


def test_chat_financial_question_uses_report_values_deterministically() -> None:
    source, customer = deterministic_multiset_quotes()
    report = make_agent(source, customer).run(
        source_path=Path("source.xls"),
        customer_path=Path("customer.pdf"),
    ).report

    answer = answer_from_report(report, "What is the overall margin?")

    assert "10.00%" in answer
    assert "$200.00" in answer
    assert "$180.00" in answer
    assert "$20.00" in answer


def test_chat_can_use_mocked_ollama_to_phrase_deterministic_answer() -> None:
    source, customer = deterministic_multiset_quotes()
    chat_client = FakeChatClient("The quote is safe because the gross margin is within range.")
    agent = make_agent(source, customer, chat_client=chat_client)
    report = agent.run(
        source_path=Path("source.xls"),
        customer_path=Path("customer.pdf"),
    ).report

    answer = agent.answer_question(
        report=report,
        question="Why is this quote safe to send?",
    )

    assert answer == "The quote is safe because the gross margin is within range."
    assert chat_client.calls
    assert "deterministic_answer" in chat_client.calls[0]["messages"][1]["content"]


def test_agent_does_not_compare_extracted_terms() -> None:
    source, customer = deterministic_multiset_quotes()
    source.terms = [
        quote_term(
            "source-term",
            "Payment #1 is due up front. Renewal expires with the source subscription.",
        )
    ]
    customer.terms = [quote_term("customer-term", "Customer agrees to Rubrik OEM terms.")]

    run = make_agent(source, customer).run(
        source_path=Path("source.xls"),
        customer_path=Path("customer.pdf"),
        explain=False,
    )

    assert run.report.verdict is Verdict.SAFE_TO_SEND
