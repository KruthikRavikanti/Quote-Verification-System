from __future__ import annotations

import argparse
import json
import logging
import re
from collections.abc import Iterable
from dataclasses import dataclass
from datetime import date, datetime
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path
from typing import Any

import pymupdf

from quote_verifier.models import (
    CustomerGroup,
    CustomerQuote,
    Money,
    PaymentScheduleEntry,
    QuoteLine,
    QuoteTerm,
    SourceEvidence,
)
from quote_verifier.parsers import ParseError

LOGGER = logging.getLogger(__name__)

CENT = Decimal("0.01")
MONEY_TOLERANCE = Decimal("0.01")
MONEY_RE = re.compile(r"\$(?P<amount>\d[\d,]*\.\d{2})")
SKU_RE = re.compile(r"^[A-Z0-9]{2,}(?:-[A-Z0-9]+){2,}")
COVERAGE_RE = re.compile(
    r"Coverage dates\s+"
    r"(?P<start>\d{1,2}/\d{1,2}/\d{4})\s*-\s*"
    r"(?P<end>\d{1,2}/\d{1,2}/\d{4})"
    r"(?:\s+for\s+SN\s+(?P<serial>[A-Z0-9]+))?",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class TextBlock:
    page_number: int
    bbox: tuple[float, float, float, float]
    text: str

    @property
    def x0(self) -> float:
        return self.bbox[0]

    @property
    def y0(self) -> float:
        return self.bbox[1]

    @property
    def x1(self) -> float:
        return self.bbox[2]

    @property
    def y1(self) -> float:
        return self.bbox[3]


@dataclass(frozen=True)
class PageData:
    page_number: int
    text: str
    blocks: list[TextBlock]


@dataclass(frozen=True)
class TopLevelGroup:
    ordering: int
    name: str
    description: str
    coverage_start: date
    coverage_end: date
    serial_number: str | None
    quantity: Decimal
    unit_price: Money
    extended_price: Money
    evidence: list[SourceEvidence]


@dataclass(frozen=True)
class DetailSection:
    page: PageData
    ordering: int
    group_name: str
    coverage_start: date
    coverage_end: date
    serial_number: str | None
    period_months: int
    payment_frequency: str
    renewal_behavior: str
    billing_schedule: list[PaymentScheduleEntry]
    group_total: Money
    lines: list[QuoteLine]
    evidence: list[SourceEvidence]


def normalize_whitespace(value: Any) -> str:
    return re.sub(r"\s+", " ", str(value)).strip()


def normalize_serial(value: str | None) -> str | None:
    if value is None:
        return None
    normalized = normalize_whitespace(value).upper()
    return normalized or None


def normalize_sku(value: str) -> str:
    return normalize_whitespace(value).upper()


def to_decimal(value: Any) -> Decimal:
    if value in ("", None):
        raise ValueError("missing Decimal source value")
    if isinstance(value, Decimal):
        return value
    if isinstance(value, int):
        return Decimal(value)
    if isinstance(value, str):
        normalized = value.strip().replace("$", "").replace(",", "")
        if not normalized:
            raise ValueError("missing Decimal source value")
        return Decimal(normalized)
    raise ValueError(f"unsupported Decimal source type: {type(value).__name__}")


def to_money(value: Any, currency: str = "USD") -> Money:
    amount = to_decimal(value).quantize(CENT, rounding=ROUND_HALF_UP)
    return Money(amount=amount, currency=currency)


def parse_mmddyyyy(value: str) -> date:
    return datetime.strptime(value, "%m/%d/%Y").date()


def parse_long_date(value: str) -> date:
    normalized = normalize_whitespace(value)
    for fmt in ("%A, %B %d, %Y", "%B %d, %Y"):
        try:
            return datetime.strptime(normalized, fmt).date()
        except ValueError:
            continue
    raise ValueError(f"unsupported long date: {value}")


def parse_printed_at(value: str) -> datetime | None:
    match = re.search(r"Printed On:\s+(\d{2}/\d{2}/\d{4}\s+\d{1,2}:\d{2}\s+[AP]M)", value)
    if not match:
        return None
    return datetime.strptime(match.group(1), "%m/%d/%Y %I:%M %p")


def money_values(text: str) -> list[Decimal]:
    return [to_decimal(match.group("amount")) for match in MONEY_RE.finditer(text)]


def combined_text_block(blocks: list[TextBlock]) -> TextBlock:
    ordered = sorted(blocks, key=lambda block: (block.y0, block.x0))
    return _combined_block_from_ordered(ordered)


def combined_row_block(blocks: list[TextBlock]) -> TextBlock:
    ordered = sorted(blocks, key=lambda block: block.x0)
    return _combined_block_from_ordered(ordered)


def _combined_block_from_ordered(ordered: list[TextBlock]) -> TextBlock:
    return TextBlock(
        page_number=ordered[0].page_number,
        bbox=(
            min(block.x0 for block in ordered),
            min(block.y0 for block in ordered),
            max(block.x1 for block in ordered),
            max(block.y1 for block in ordered),
        ),
        text="\n".join(block.text.strip() for block in ordered if block.text.strip()),
    )


def quantity_from_row_text(text: str) -> str | None:
    for line in text.splitlines():
        normalized = normalize_whitespace(line)
        if re.fullmatch(r"[\d,]+", normalized):
            return normalized
    match = re.match(r"\s*(?P<qty>[\d,]+)\s+\$", normalize_whitespace(text))
    return match.group("qty") if match else None


def evidence_for_block(
    path: Path,
    block: TextBlock,
    *,
    source_record_id: str | None = None,
    notes: str | None = None,
) -> SourceEvidence:
    return SourceEvidence(
        source_kind="pdf",
        document_path=path,
        page_number=block.page_number,
        original_text=block.text,
        pdf_bbox=block.bbox,
        source_record_id=source_record_id,
        notes=notes,
    )


def evidence_for_text(
    path: Path,
    page: PageData,
    original_text: str,
    *,
    source_record_id: str | None = None,
    notes: str | None = None,
) -> SourceEvidence:
    return SourceEvidence(
        source_kind="pdf",
        document_path=path,
        page_number=page.page_number,
        original_text=normalize_whitespace(original_text),
        source_record_id=source_record_id,
        notes=notes,
    )


def union_bbox(blocks: Iterable[TextBlock]) -> tuple[float, float, float, float] | None:
    block_list = list(blocks)
    if not block_list:
        return None
    return (
        min(block.x0 for block in block_list),
        min(block.y0 for block in block_list),
        max(block.x1 for block in block_list),
        max(block.y1 for block in block_list),
    )


def combined_block_evidence(
    path: Path,
    blocks: list[TextBlock],
    *,
    source_record_id: str,
    notes: str | None = None,
) -> SourceEvidence:
    return SourceEvidence(
        source_kind="pdf",
        document_path=path,
        page_number=blocks[0].page_number if blocks else None,
        original_text=normalize_whitespace(" ".join(block.text for block in blocks)),
        pdf_bbox=union_bbox(blocks),
        source_record_id=source_record_id,
        notes=notes,
    )


class CustomerPdfParser:
    """Deterministic parser for digitally generated Dynamix customer quote PDFs."""

    def parse(self, path: Path) -> CustomerQuote:
        pages = self._load_pages(path)
        if not pages:
            raise ParseError("Customer PDF contains no pages.")
        if not any(page.text.strip() for page in pages):
            raise ParseError("Customer PDF has no native text; OCR fallback is not implemented.")

        LOGGER.debug("Loaded customer PDF %s with %d pages", path, len(pages))

        metadata, metadata_evidence = self._extract_metadata(path, pages[0])
        top_groups = self._extract_top_level_groups(path, pages[0], metadata["currency"])
        detail_sections = self._extract_detail_sections(
            path,
            pages,
            top_groups,
            metadata["currency"],
        )
        terms = self._extract_terms(path, pages)

        groups, lines, payment_schedule = self._build_groups_and_lines(top_groups, detail_sections)
        self._validate_quote(groups, lines, metadata["grand_total"])

        return CustomerQuote(
            document_path=path,
            quote_number=metadata["quote_number"],
            revision=metadata["revision"],
            customer_name=metadata.get("customer_name"),
            prepared_by=metadata.get("prepared_by"),
            project=metadata.get("project"),
            agreement=metadata.get("agreement"),
            quote_date=metadata["quote_date"],
            printed_at=metadata.get("printed_at"),
            price_valid_until=metadata["price_valid_until"],
            groups=groups,
            lines=lines,
            payment_schedule=payment_schedule,
            terms=terms,
            grand_total=metadata["grand_total"],
            evidence=metadata_evidence,
        )

    def _load_pages(self, path: Path) -> list[PageData]:
        try:
            document = pymupdf.open(path)
        except (OSError, pymupdf.FileDataError, RuntimeError) as exc:
            raise ParseError(f"Could not open customer PDF document: {path}") from exc

        pages: list[PageData] = []
        try:
            for page_index, page in enumerate(document, start=1):
                blocks = [
                    TextBlock(
                        page_number=page_index,
                        bbox=(float(x0), float(y0), float(x1), float(y1)),
                        text=normalize_whitespace(text),
                    )
                    for x0, y0, x1, y1, text, *_ in page.get_text("blocks")
                    if normalize_whitespace(text)
                ]
                blocks.sort(key=lambda block: (block.y0, block.x0))
                pages.append(
                    PageData(
                        page_number=page_index,
                        text=page.get_text("text", sort=True),
                        blocks=blocks,
                    )
                )
        finally:
            document.close()
        return pages

    def _extract_metadata(
        self,
        path: Path,
        page: PageData,
    ) -> tuple[dict[str, Any], list[SourceEvidence]]:
        text = page.text
        evidence: list[SourceEvidence] = []

        quote_match = re.search(r"Quote\s+#:\s+([0-9.]+)\s+Rev\s+([A-Za-z0-9]+)", text)
        if not quote_match:
            raise ParseError(
                "Customer quote number and revision were not found.",
                [evidence_for_text(path, page, text[:500], source_record_id="customer:metadata")],
            )

        quote_date_match = re.search(r"Date:\s+([A-Za-z]+,\s+[A-Za-z]+\s+\d{1,2},\s+\d{4})", text)
        if not quote_date_match:
            raise ParseError("Customer quote date was not found.")

        valid_match = re.search(
            r"Prices are NOT valid after\s+([A-Za-z]+,\s+[A-Za-z]+\s+\d{1,2},\s+\d{4})",
            text,
        )
        if not valid_match:
            raise ParseError("Customer quote valid-through date was not found.")

        grand_total_match = re.search(
            r"Grand Total Price\s+\$(\d[\d,]*\.\d{2})",
            text,
        )
        if not grand_total_match:
            raise ParseError("Customer quote grand total was not found.")

        project = self._extract_label_value(text, "Project")
        agreement = self._extract_label_value(text, "Agreement")
        customer_name = self._extract_customer_name(text)
        prepared_by = self._extract_prepared_by(text)
        currency = "USD"

        metadata_blocks = [
            block
            for block in page.blocks
            if any(
                marker in block.text
                for marker in ("Quote #:", "Prices are NOT valid", "Grand Total Price")
            )
        ]
        evidence.extend(
            evidence_for_block(
                path,
                block,
                source_record_id=f"customer:metadata:page-{page.page_number}:{index}",
            )
            for index, block in enumerate(metadata_blocks, start=1)
        )
        if not evidence:
            evidence.append(
                evidence_for_text(path, page, text[:1000], source_record_id="customer:metadata")
            )

        metadata = {
            "quote_number": quote_match.group(1),
            "revision": quote_match.group(2),
            "quote_date": parse_long_date(quote_date_match.group(1)),
            "price_valid_until": parse_long_date(valid_match.group(1)),
            "grand_total": to_money(grand_total_match.group(1), currency),
            "project": project,
            "agreement": agreement,
            "customer_name": customer_name,
            "prepared_by": prepared_by,
            "printed_at": parse_printed_at(text),
            "currency": currency,
        }
        LOGGER.debug("Customer metadata extracted: %s", metadata)
        return metadata, evidence

    def _extract_label_value(self, text: str, label: str) -> str | None:
        match = re.search(rf"{re.escape(label)}:\s+(.+)", text)
        return normalize_whitespace(match.group(1)) if match else None

    def _extract_customer_name(self, text: str) -> str | None:
        match = re.search(r"Customer:\s+(.+?)\s+Prepared by:", text)
        return normalize_whitespace(match.group(1)) if match else None

    def _extract_prepared_by(self, text: str) -> str | None:
        match = re.search(r"Prepared by:\s+(.+)", text)
        return normalize_whitespace(match.group(1)) if match else None

    def _extract_top_level_groups(
        self,
        path: Path,
        page: PageData,
        currency: str,
    ) -> list[TopLevelGroup]:
        coverage_blocks = [
            block
            for block in page.blocks
            if block.text.startswith("Coverage dates") and " Total" not in block.text
        ]
        groups: list[TopLevelGroup] = []
        for index, coverage_block in enumerate(coverage_blocks, start=1):
            next_y = coverage_blocks[index].y0 if index < len(coverage_blocks) else 9999.0
            span_blocks = [
                block
                for block in page.blocks
                if coverage_block.y0 <= block.y0 < next_y
            ]
            numeric_block = next(
                (
                    block
                    for block in span_blocks
                    if block.x0 > 350 and len(money_values(block.text)) >= 2
                ),
                None,
            )
            total_block = next(
                (
                    block
                    for block in span_blocks
                    if block.text.startswith("Coverage dates") and " Total" in block.text
                ),
                None,
            )
            description_block = next(
                (
                    block
                    for block in span_blocks
                    if block.text.startswith("Appliance Subscription")
                ),
                None,
            )
            price_row_blocks = (
                [
                    block
                    for block in span_blocks
                    if block.x0 > 350 and abs(block.y0 - description_block.y0) < 5.0
                ]
                if description_block is not None
                else []
            )
            if price_row_blocks and (
                numeric_block is None or quantity_from_row_text(numeric_block.text) is None
            ):
                numeric_block = combined_row_block(price_row_blocks)
            if numeric_block is None or total_block is None or description_block is None:
                raise ParseError(
                    f"Top-level customer group {index} did not contain expected price blocks.",
                    [
                        evidence_for_block(
                            path,
                            coverage_block,
                            source_record_id=f"top-group-{index}",
                        )
                    ],
                )

            coverage = self._parse_coverage(coverage_block.text)
            prices = money_values(numeric_block.text)
            total_row_blocks = [
                block
                for block in span_blocks
                if block.x0 > 350 and abs(block.y0 - total_block.y0) < 5.0
            ]
            total_text = (
                combined_row_block([total_block, *total_row_blocks]).text
                if total_row_blocks
                else total_block.text
            )
            total_values = money_values(total_text)
            quantity = quantity_from_row_text(numeric_block.text)
            if not quantity:
                raise ParseError(f"Quantity was not found for top-level group {index}.")
            if len(prices) < 2 or not total_values:
                raise ParseError(f"Prices were not found for top-level group {index}.")

            groups.append(
                TopLevelGroup(
                    ordering=index,
                    name=coverage_block.text,
                    description=self._top_level_description(description_block.text),
                    coverage_start=coverage[0],
                    coverage_end=coverage[1],
                    serial_number=coverage[2],
                    quantity=to_decimal(quantity),
                    unit_price=to_money(prices[0], currency),
                    extended_price=to_money(total_values[-1], currency),
                    evidence=[
                        evidence_for_block(
                            path,
                            coverage_block,
                            source_record_id=f"customer:top-group-{index}:coverage",
                        ),
                        evidence_for_block(
                            path,
                            description_block,
                            source_record_id=f"customer:top-group-{index}:description",
                        ),
                        evidence_for_block(
                            path,
                            total_block,
                            source_record_id=f"customer:top-group-{index}:total",
                        ),
                    ],
                )
            )
        LOGGER.debug("Extracted %d top-level customer groups", len(groups))
        return groups

    def _top_level_description(self, value: str) -> str:
        return normalize_whitespace(value.removeprefix("Appliance Subscription"))

    def _parse_coverage(self, value: str) -> tuple[date, date, str | None]:
        match = COVERAGE_RE.search(value)
        if not match:
            raise ParseError(f"Coverage dates were not found in text: {value!r}")
        return (
            parse_mmddyyyy(match.group("start")),
            parse_mmddyyyy(match.group("end")),
            normalize_serial(match.group("serial")),
        )

    def _extract_detail_sections(
        self,
        path: Path,
        pages: list[PageData],
        top_groups: list[TopLevelGroup],
        currency: str,
    ) -> list[DetailSection]:
        detail_pages = [page for page in pages if "Subscription Detail for:" in page.text]
        if not detail_pages:
            raise ParseError("No Subscription Detail pages were found in customer PDF.")

        sections: list[DetailSection] = []
        for ordering, page in enumerate(detail_pages, start=1):
            sections.append(
                self._extract_detail_section(
                    path=path,
                    page=page,
                    ordering=ordering,
                    top_group=top_groups[ordering - 1] if ordering <= len(top_groups) else None,
                    currency=currency,
                )
            )
        LOGGER.debug("Extracted %d Subscription Detail sections", len(sections))
        return sections

    def _extract_detail_section(
        self,
        *,
        path: Path,
        page: PageData,
        ordering: int,
        top_group: TopLevelGroup | None,
        currency: str,
    ) -> DetailSection:
        text = page.text
        group_match = re.search(r"Item Group\s+(Coverage dates .+?)\nPeriod", text, re.DOTALL)
        if not group_match:
            raise ParseError(
                f"Item Group was not found on Subscription Detail page {page.page_number}."
            )
        group_name = normalize_whitespace(group_match.group(1))
        coverage_start, coverage_end, serial_number = self._parse_coverage(group_name)

        period_match = re.search(r"Period\s+(\d+)\s+Months", text)
        payment_match = re.search(r"Payment\s+(.+?)\nRenewal", text, re.DOTALL)
        renewal_match = re.search(r"Renewal\s+(.+?)\n\nBilling Schedule", text, re.DOTALL)
        if not period_match or not payment_match or not renewal_match:
            raise ParseError(
                f"Subscription terms were incomplete on page {page.page_number}.",
                [evidence_for_text(path, page, text[:800], source_record_id=f"detail-{ordering}")],
            )

        schedule, schedule_total = self._extract_billing_schedule(
            path=path,
            page=page,
            group_id=f"group-{ordering}",
            currency=currency,
        )
        lines = self._extract_detail_lines(
            path=path,
            page=page,
            group_id=f"group-{ordering}",
            group_ordering=ordering,
            group_name=group_name,
            coverage_start=coverage_start,
            coverage_end=coverage_end,
            group_serial=serial_number,
            currency=currency,
        )
        group_total = schedule_total
        if top_group is not None:
            self._assert_money_equal(
                top_group.extended_price,
                group_total,
                f"top-level group {ordering} total",
            )

        return DetailSection(
            page=page,
            ordering=ordering,
            group_name=group_name,
            coverage_start=coverage_start,
            coverage_end=coverage_end,
            serial_number=serial_number,
            period_months=int(period_match.group(1)),
            payment_frequency=normalize_whitespace(payment_match.group(1)),
            renewal_behavior=normalize_whitespace(renewal_match.group(1)),
            billing_schedule=schedule,
            group_total=group_total,
            lines=lines,
            evidence=[
                evidence_for_text(
                    path,
                    page,
                    group_match.group(0),
                    source_record_id=f"customer:detail-group-{ordering}",
                )
            ],
        )

    def _extract_billing_schedule(
        self,
        *,
        path: Path,
        page: PageData,
        group_id: str,
        currency: str,
    ) -> tuple[list[PaymentScheduleEntry], Money]:
        schedule_block = self._find_block(page, "Billing Schedule")
        products_block = self._find_block(page, "Products (Features of this Subscription)")
        if schedule_block is None or products_block is None:
            raise ParseError(
                f"Billing Schedule section bounds were not found on page {page.page_number}."
            )

        section_blocks = [
            block
            for block in page.blocks
            if schedule_block.y0 < block.y0 < products_block.y0
        ]
        entries: list[PaymentScheduleEntry] = []
        total: Money | None = None
        year_blocks = [block for block in section_blocks if block.text.startswith("Year ")]
        for year_block in year_blocks:
            row_blocks = [
                block for block in section_blocks if abs(block.y0 - year_block.y0) < 3.0
            ]
            row_block = combined_row_block(row_blocks)
            period_match = re.search(r"Year\s+\d+", row_block.text)
            amounts = money_values(row_block.text)
            if not period_match or not amounts:
                    raise ParseError(
                    f"Billing row could not be parsed on page {page.page_number}: "
                    f"{row_block.text}"
                    )
            entry_id = f"{group_id}:payment-{len(entries) + 1}"
            entries.append(
                PaymentScheduleEntry(
                    id=entry_id,
                    period=period_match.group(0),
                    amount=to_money(amounts[0], currency),
                    evidence=[
                        evidence_for_block(
                            path,
                            row_block,
                            source_record_id=f"customer:{entry_id}",
                        )
                    ],
                )
            )
        year_row_y = {round(block.y0, 1) for block in year_blocks}
        for block in section_blocks:
            if block.text.startswith("Year ") or block.text.startswith("Period"):
                continue
            if any(abs(block.y0 - year_y) < 3.0 for year_y in year_row_y):
                continue
            if not block.text.startswith("Period"):
                amounts = money_values(block.text)
                if len(amounts) == 1:
                    total = to_money(amounts[0], currency)

        if not entries:
            raise ParseError(f"No billing schedule entries were found on page {page.page_number}.")
        if total is None:
            raise ParseError(f"Billing schedule total was not found on page {page.page_number}.")
        return entries, total

    def _extract_detail_lines(
        self,
        *,
        path: Path,
        page: PageData,
        group_id: str,
        group_ordering: int,
        group_name: str,
        coverage_start: date,
        coverage_end: date,
        group_serial: str | None,
        currency: str,
    ) -> list[QuoteLine]:
        header_block = self._find_block(page, "Item Number Item Description")
        total_block = self._find_products_total_block(page)
        if header_block is None or total_block is None:
            raise ParseError(f"Product table bounds were not found on page {page.page_number}.")

        product_blocks = [
            block
            for block in page.blocks
            if header_block.y0 < block.y0 < total_block.y0
        ]
        left_blocks = [
            block
            for block in product_blocks
            if block.x0 < 120 and SKU_RE.match(block.text)
        ]
        lines: list[QuoteLine] = []
        for line_index, left_block in enumerate(left_blocks, start=1):
            right_block = self._matching_price_block(left_block, product_blocks)
            if right_block is None:
                raise ParseError(
                    f"Price block was not found for customer SKU row on page {page.page_number}.",
                    [
                        evidence_for_block(
                            path,
                            left_block,
                            source_record_id=f"{group_id}:line-{line_index}",
                        )
                    ],
                )
            parsed = self._parse_product_row(left_block, right_block, currency)
            source_record_id = f"customer:{group_id}:line-{line_index}:page-{page.page_number}"
            inherited_evidence = [
                evidence_for_text(
                    path,
                    page,
                    group_name,
                    source_record_id=f"{source_record_id}:inherited-coverage",
                    notes=(
                        "Inherited coverage/service start and end dates from the "
                        "subscription group."
                    ),
                )
            ]
            if group_serial:
                inherited_evidence.append(
                    evidence_for_text(
                        path,
                        page,
                        group_name,
                        source_record_id=f"{source_record_id}:inherited-serial",
                        notes="Inherited serial number from the subscription group.",
                    )
                )
            lines.append(
                QuoteLine(
                    id=source_record_id,
                    source_record_id=source_record_id,
                    customer_group_id=group_id,
                    line_number=str(line_index),
                    sku=parsed["sku"],
                    description=parsed["description"],
                    quantity=parsed["quantity"],
                    unit_price=parsed["unit_price"],
                    extended_price=parsed["extended_price"],
                    service_start_date=coverage_start,
                    service_end_date=coverage_end,
                    serial_number=group_serial,
                    evidence=[
                        combined_block_evidence(
                            path,
                            [left_block, right_block],
                            source_record_id=source_record_id,
                            notes=(
                                f"Subscription detail group {group_ordering}, "
                                f"product row {line_index}."
                            ),
                        ),
                        *inherited_evidence,
                    ],
                )
            )
        if not lines:
            raise ParseError(f"No customer product SKU rows were found on page {page.page_number}.")
        self._validate_detail_line_arithmetic(lines)
        return lines

    def _parse_product_row(
        self,
        left_block: TextBlock,
        right_block: TextBlock,
        currency: str,
    ) -> dict[str, Any]:
        sku_match = SKU_RE.match(left_block.text)
        if not sku_match:
            raise ParseError(f"SKU could not be parsed from row: {left_block.text}")
        quantity = quantity_from_row_text(right_block.text)
        prices = money_values(right_block.text)
        if not quantity or len(prices) < 2:
            raise ParseError(f"Price columns could not be parsed from row: {right_block.text}")

        sku = normalize_sku(sku_match.group(0))
        description = normalize_whitespace(left_block.text[sku_match.end() :])
        return {
            "sku": sku,
            "description": description,
            "quantity": to_decimal(quantity),
            "unit_price": to_money(prices[0], currency),
            "extended_price": to_money(prices[1], currency),
        }

    def _matching_price_block(
        self,
        left_block: TextBlock,
        blocks: list[TextBlock],
    ) -> TextBlock | None:
        row_blocks = [
            block for block in blocks if block.x0 > 350 and abs(block.y0 - left_block.y0) < 3.0
        ]
        if row_blocks:
            row_block = combined_row_block(row_blocks)
            if quantity_from_row_text(row_block.text) and len(money_values(row_block.text)) >= 2:
                return row_block
        return None

    def _find_products_total_block(self, page: PageData) -> TextBlock | None:
        candidates = [
            block
            for block in page.blocks
            if len(money_values(block.text)) == 2
        ]
        product_rows = [
            block
            for block in page.blocks
            if block.x0 < 120 and SKU_RE.match(block.text)
        ]
        if not product_rows:
            return None
        last_product_y = max(block.y0 for block in product_rows)
        total_candidates = [block for block in candidates if block.y0 > last_product_y]
        return min(total_candidates, key=lambda block: block.y0, default=None)

    def _find_block(self, page: PageData, prefix: str) -> TextBlock | None:
        return next((block for block in page.blocks if block.text.startswith(prefix)), None)

    def _build_groups_and_lines(
        self,
        top_groups: list[TopLevelGroup],
        detail_sections: list[DetailSection],
    ) -> tuple[list[CustomerGroup], list[QuoteLine], list[PaymentScheduleEntry]]:
        groups: list[CustomerGroup] = []
        all_lines: list[QuoteLine] = []
        all_payments: list[PaymentScheduleEntry] = []

        for section in detail_sections:
            group_id = f"group-{section.ordering}"
            top_group = (
                top_groups[section.ordering - 1]
                if section.ordering <= len(top_groups)
                else None
            )
            description = top_group.description if top_group else None
            group_evidence = section.evidence.copy()
            quantity = Decimal("1")
            if top_group is not None:
                group_evidence = [*top_group.evidence, *group_evidence]
                quantity = top_group.quantity

            group = CustomerGroup(
                id=group_id,
                source_record_id=f"customer:{group_id}",
                name=section.group_name,
                ordering=section.ordering,
                item_number="Appliance Subscription",
                description=description,
                quantity=quantity,
                unit_price=section.group_total,
                extended_price=section.group_total,
                coverage_start_date=section.coverage_start,
                coverage_end_date=section.coverage_end,
                serial_number=section.serial_number,
                period_months=section.period_months,
                payment_frequency=section.payment_frequency,
                renewal_behavior=section.renewal_behavior,
                payment_schedule=section.billing_schedule,
                product_lines=section.lines,
                evidence=group_evidence,
            )
            self._validate_group_reconciliation(group)
            groups.append(group)
            all_lines.extend(section.lines)
            all_payments.extend(section.billing_schedule)

        return groups, all_lines, all_payments

    def _validate_detail_line_arithmetic(self, lines: list[QuoteLine]) -> None:
        for line in lines:
            if line.quantity is None or line.unit_price is None or line.extended_price is None:
                raise ParseError(
                    f"Critical customer line price was missing for {line.id}.",
                    line.evidence,
                )
            expected = (line.quantity * line.unit_price.amount).quantize(
                CENT,
                rounding=ROUND_HALF_UP,
            )
            if abs(expected - line.extended_price.amount) > MONEY_TOLERANCE:
                raise ParseError(
                    f"Customer line arithmetic failed for {line.id}: "
                    f"{line.quantity} * {line.unit_price.amount} = {expected}, "
                    f"found {line.extended_price.amount}.",
                    line.evidence,
                )

    def _validate_group_reconciliation(self, group: CustomerGroup) -> None:
        if group.extended_price is None:
            raise ParseError(f"Customer group total was missing for {group.id}.", group.evidence)

        detail_total = sum(
            line.extended_price.amount
            for line in group.product_lines
            if line.extended_price is not None
        ).quantize(CENT, rounding=ROUND_HALF_UP)
        if abs(detail_total - group.extended_price.amount) > MONEY_TOLERANCE:
            raise ParseError(
                f"Customer detail line total {detail_total} does not reconcile to "
                f"group {group.id} total {group.extended_price.amount}.",
                group.evidence,
            )

        billing_total = sum(entry.amount.amount for entry in group.payment_schedule).quantize(
            CENT,
            rounding=ROUND_HALF_UP,
        )
        if abs(billing_total - group.extended_price.amount) > MONEY_TOLERANCE:
            raise ParseError(
                f"Billing schedule total {billing_total} does not reconcile to "
                f"group {group.id} total {group.extended_price.amount}.",
                group.evidence,
            )

    def _validate_quote(
        self,
        groups: list[CustomerGroup],
        lines: list[QuoteLine],
        grand_total: Money,
    ) -> None:
        if not groups:
            raise ParseError("No customer subscription groups were extracted.")
        if not lines:
            raise ParseError("No customer underlying SKU occurrences were extracted.")
        group_total = sum(
            group.extended_price.amount
            for group in groups
            if group.extended_price is not None
        ).quantize(CENT, rounding=ROUND_HALF_UP)
        if abs(group_total - grand_total.amount) > MONEY_TOLERANCE:
            raise ParseError(
                f"Customer group total {group_total} does not reconcile to "
                f"grand total {grand_total.amount}."
            )

    def _assert_money_equal(self, left: Money, right: Money, context: str) -> None:
        if abs(left.amount - right.amount) > MONEY_TOLERANCE:
            raise ParseError(f"{context} {left.amount} does not match detail total {right.amount}.")

    def _extract_terms(self, path: Path, pages: list[PageData]) -> list[QuoteTerm]:
        terms: list[QuoteTerm] = []
        seen: set[str] = set()
        for page in pages:
            if page.page_number == 2:
                for block in page.blocks:
                    if block.y0 < 70 or block.y0 > 200:
                        continue
                    self._append_term(path, terms, seen, block, "Customer Quote Terms")
            elif "Subscription Detail for:" in page.text:
                for block in page.blocks:
                    if block.text.startswith("If Customer consumes"):
                        self._append_term(path, terms, seen, block, "Subscription Detail Terms")
        return terms

    def _append_term(
        self,
        path: Path,
        terms: list[QuoteTerm],
        seen: set[str],
        block: TextBlock,
        name: str,
    ) -> None:
        normalized = normalize_whitespace(block.text)
        key = normalized.lower()
        if not normalized or key in seen:
            return
        seen.add(key)
        terms.append(
            QuoteTerm(
                id=f"customer-term-page-{block.page_number}-{len(terms) + 1}",
                name=name,
                value=normalized,
                normalized_value=normalized,
                evidence=[
                    evidence_for_block(
                        path,
                        block,
                        source_record_id=f"customer:term:{block.page_number}:{len(terms) + 1}",
                    )
                ],
            )
        )


def normalized_summary(quote: CustomerQuote) -> dict[str, Any]:
    return {
        "quote_number": quote.quote_number,
        "revision": quote.revision,
        "quote_date": quote.quote_date.isoformat() if quote.quote_date else None,
        "price_valid_until": quote.price_valid_until.isoformat()
        if quote.price_valid_until
        else None,
        "project": quote.project,
        "agreement": quote.agreement,
        "grand_total": str(quote.grand_total.amount) if quote.grand_total else None,
        "currency": quote.grand_total.currency if quote.grand_total else None,
        "group_count": len(quote.groups),
        "line_count": len(quote.lines),
        "term_count": len(quote.terms),
        "groups": [
            {
                "id": group.id,
                "ordering": group.ordering,
                "name": group.name,
                "coverage_start_date": group.coverage_start_date.isoformat()
                if group.coverage_start_date
                else None,
                "coverage_end_date": group.coverage_end_date.isoformat()
                if group.coverage_end_date
                else None,
                "serial_number": group.serial_number,
                "period_months": group.period_months,
                "payment_frequency": group.payment_frequency,
                "renewal_behavior": group.renewal_behavior,
                "group_total": str(group.extended_price.amount)
                if group.extended_price
                else None,
                "billing_schedule_total": _payment_schedule_total(group.payment_schedule),
                "line_count": len(group.product_lines),
                "lines": [
                    {
                        "line_number": line.line_number,
                        "sku": line.sku,
                        "quantity": str(line.quantity),
                        "unit_price": str(line.unit_price.amount) if line.unit_price else None,
                        "extended_price": str(line.extended_price.amount)
                        if line.extended_price
                        else None,
                        "serial_number": line.serial_number,
                    }
                    for line in group.product_lines
                ],
            }
            for group in quote.groups
        ],
    }


def _payment_schedule_total(schedule: list[PaymentScheduleEntry]) -> str | None:
    if not schedule:
        return None
    total = sum((entry.amount.amount for entry in schedule), Decimal("0.00")).quantize(
        CENT,
        rounding=ROUND_HALF_UP,
    )
    return str(total)


def main(argv: list[str] | None = None) -> None:
    argument_parser = argparse.ArgumentParser(
        description="Print a normalized customer quote JSON payload."
    )
    argument_parser.add_argument("path", type=Path)
    argument_parser.add_argument(
        "--summary",
        action="store_true",
        help="Print a compact normalized summary instead of the full Pydantic model.",
    )
    argument_parser.add_argument(
        "--debug",
        action="store_true",
        help="Enable parser debug logging.",
    )
    args = argument_parser.parse_args(argv)

    if args.debug:
        logging.basicConfig(level=logging.DEBUG, format="%(levelname)s:%(name)s:%(message)s")

    quote = CustomerPdfParser().parse(args.path)
    if args.summary:
        print(json.dumps(normalized_summary(quote), indent=2))
        return
    print(quote.model_dump_json(indent=2))


if __name__ == "__main__":
    main()
