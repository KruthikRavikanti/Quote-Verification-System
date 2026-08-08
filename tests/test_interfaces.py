from __future__ import annotations

from pathlib import Path

from quote_verifier.models import CustomerQuote, DistributorQuote
from quote_verifier.parsers import CustomerQuoteParser, DistributorQuoteParser


class DummyDistributorParser:
    def parse(self, path: Path) -> DistributorQuote:
        return DistributorQuote(document_path=path, quote_number="SWS16504843-V4")


class DummyCustomerParser:
    def parse(self, path: Path) -> CustomerQuote:
        return CustomerQuote(document_path=path, quote_number="20260318.1316 Rev 03")


def test_parser_protocols_are_runtime_checkable() -> None:
    assert isinstance(DummyDistributorParser(), DistributorQuoteParser)
    assert isinstance(DummyCustomerParser(), CustomerQuoteParser)
