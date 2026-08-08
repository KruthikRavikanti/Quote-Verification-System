from __future__ import annotations

from pathlib import Path
from typing import Generic, Protocol, TypeVar, runtime_checkable

from quote_verifier.models import CustomerQuote, DistributorQuote, SourceEvidence

ParsedQuoteT = TypeVar("ParsedQuoteT", CustomerQuote, DistributorQuote)


class ParseError(Exception):
    def __init__(self, message: str, evidence: list[SourceEvidence] | None = None) -> None:
        super().__init__(message)
        self.evidence = evidence or []


@runtime_checkable
class DocumentParser(Protocol, Generic[ParsedQuoteT]):
    def parse(self, path: Path) -> ParsedQuoteT:
        """Parse a source document into a structured quote model."""


@runtime_checkable
class DistributorQuoteParser(DocumentParser[DistributorQuote], Protocol):
    def parse(self, path: Path) -> DistributorQuote:
        """Parse a distributor quote document."""


@runtime_checkable
class CustomerQuoteParser(DocumentParser[CustomerQuote], Protocol):
    def parse(self, path: Path) -> CustomerQuote:
        """Parse a customer quote document."""

