from __future__ import annotations

import argparse
import json
import re
from dataclasses import dataclass
from datetime import date, datetime
from decimal import ROUND_HALF_UP, Decimal, InvalidOperation
from pathlib import Path
from typing import Any

import xlrd

from quote_verifier.models import (
    DistributorQuote,
    Money,
    PaymentScheduleEntry,
    QuoteLine,
    QuoteTerm,
    SourceEvidence,
)
from quote_verifier.parsers import ParseError

CENT = Decimal("0.01")
LINE_TOLERANCE = Decimal("0.01")


HEADER_SYNONYMS: dict[str, set[str]] = {
    "line_number": {"line"},
    "sku": {"item number", "service sku", "sku"},
    "description": {"description", "service sku description"},
    "supplier": {"supplier"},
    "quantity": {"qty quoted", "qty", "quantity"},
    "list_unit_price": {"list price", "list price unit", "list price/unit"},
    "list_extended_price": {"list price ext", "list price extended", "list extended price"},
    "reseller_unit_price": {"reseller price", "reseller unit price"},
    "reseller_extended_price": {"reseller price ext", "reseller price extended"},
    "discount_percent": {"reseller discount %", "discount"},
    "product_class": {"product class"},
    "product_type": {"product type"},
    "current_item_status": {"current item status"},
    "serial_number": {"serial number"},
    "months_of_service": {"months of service"},
    "service_start_date": {"service start date"},
    "service_end_date": {"service end date"},
    "covered_sku": {"covered sku"},
    "covered_sku_description": {"covered sku description"},
    "subscription": {"subscription"},
}

REQUIRED_LINE_COLUMNS = {
    "line_number",
    "sku",
    "description",
    "quantity",
    "list_unit_price",
    "list_extended_price",
    "reseller_unit_price",
    "reseller_extended_price",
}

METADATA_FIELDS: dict[str, str] = {
    "arrow quote#": "quote_number",
    "arrow quote": "quote_number",
    "supplier quote#": "supplier_quote_number",
    "supplier quote": "supplier_quote_number",
    "supplier opp#": "supplier_opportunity_number",
    "supplier opp": "supplier_opportunity_number",
    "quote name": "quote_name",
    "reseller": "reseller",
    "end user(s)": "end_user",
    "end user": "end_user",
    "quote currency": "currency",
    "quote generation date": "quote_generation_date",
    "quote creation date": "quote_generation_date",
    "quote expiration date": "quote_expiration_date",
    "contract start date": "contract_start_date",
    "contract end date": "contract_end_date",
}


@dataclass(frozen=True)
class HeaderMap:
    sheet: Any
    header_row_index: int
    columns: dict[str, int]
    score: int


@dataclass(frozen=True)
class ParsedLineRow:
    line: QuoteLine
    row_index: int


def col_name(index: int) -> str:
    name = ""
    current = index + 1
    while current:
        current, remainder = divmod(current - 1, 26)
        name = chr(65 + remainder) + name
    return name


def cell_ref(row_index: int, col_index: int) -> str:
    return f"{col_name(col_index)}{row_index + 1}"


def normalize_whitespace(value: Any) -> str:
    return re.sub(r"\s+", " ", str(value)).strip()


def normalize_header(value: Any) -> str:
    normalized = normalize_whitespace(value).lower()
    normalized = normalized.replace("\u00a0", " ")
    normalized = re.sub(r"\s+", " ", normalized)
    return normalized.strip()


def normalize_sku(value: Any) -> str | None:
    normalized = normalize_whitespace(value).upper()
    return normalized or None


def normalize_optional_text(value: Any) -> str | None:
    normalized = normalize_whitespace(value)
    return normalized or None


def normalize_serial(value: Any) -> str | None:
    normalized = normalize_whitespace(value).upper()
    return normalized or None


def normalize_currency(value: Any) -> str:
    normalized = normalize_whitespace(value).upper()
    if not normalized:
        return "USD"
    return normalized


def to_decimal(value: Any) -> Decimal | None:
    if value in ("", None):
        return None
    if isinstance(value, Decimal):
        return value
    if isinstance(value, bool):
        raise ValueError("boolean is not a valid Decimal source")
    if isinstance(value, int):
        return Decimal(value)
    if isinstance(value, float):
        return Decimal(str(value))
    if isinstance(value, str):
        normalized = value.strip().replace("$", "").replace(",", "")
        if not normalized:
            return None
        return Decimal(normalized)
    raise ValueError(f"unsupported Decimal source type: {type(value).__name__}")


def to_money(value: Any, currency: str) -> Money | None:
    decimal_value = to_decimal(value)
    if decimal_value is None:
        return None
    return Money(amount=decimal_value.quantize(CENT, rounding=ROUND_HALF_UP), currency=currency)


def parse_date_value(value: Any, datemode: int | None = None) -> date | None:
    if value in ("", None):
        return None
    if isinstance(value, datetime):
        return value.date()
    if isinstance(value, date):
        return value
    if isinstance(value, float | int) and datemode is not None:
        try:
            return xlrd.xldate.xldate_as_datetime(value, datemode).date()
        except (ValueError, xlrd.xldate.XLDateError):
            return None
    text = normalize_whitespace(value)
    for date_format in ("%d-%b-%y", "%d-%b-%Y", "%m/%d/%Y", "%m/%d/%y", "%Y-%m-%d"):
        try:
            return datetime.strptime(text, date_format).date()
        except ValueError:
            continue
    return None


def line_number_text(value: Any) -> str | None:
    try:
        decimal_value = to_decimal(value)
    except (InvalidOperation, ValueError):
        return None
    if decimal_value is None:
        return None
    if decimal_value == decimal_value.to_integral_value():
        return str(decimal_value.to_integral_value())
    return str(decimal_value.normalize())


def row_values(sheet: Any, row_index: int) -> list[Any]:
    return [sheet.cell_value(row_index, column_index) for column_index in range(sheet.ncols)]


def row_text(sheet: Any, row_index: int) -> str:
    values = [normalize_whitespace(value) for value in row_values(sheet, row_index)]
    return " | ".join(value for value in values if value)


def row_region(sheet: Any, row_index: int) -> str:
    return f"A{row_index + 1}:{col_name(max(sheet.ncols - 1, 0))}{row_index + 1}"


def evidence_for_cell(
    path: Path,
    sheet: Any,
    row_index: int,
    col_index: int,
    *,
    header: str | None = None,
    source_record_id: str | None = None,
    notes: str | None = None,
) -> SourceEvidence:
    return SourceEvidence(
        source_kind="excel",
        document_path=path,
        excel_sheet=sheet.name,
        excel_row=row_index + 1,
        excel_column=col_index + 1,
        excel_cell=cell_ref(row_index, col_index),
        excel_header=header,
        source_record_id=source_record_id,
        original_text=normalize_whitespace(sheet.cell_value(row_index, col_index)),
        notes=notes,
    )


def evidence_for_row(
    path: Path,
    sheet: Any,
    row_index: int,
    *,
    source_record_id: str | None = None,
    notes: str | None = None,
) -> SourceEvidence:
    return SourceEvidence(
        source_kind="excel",
        document_path=path,
        excel_sheet=sheet.name,
        excel_row=row_index + 1,
        excel_cell=row_region(sheet, row_index),
        excel_range=row_region(sheet, row_index),
        source_record_id=source_record_id,
        original_text=row_text(sheet, row_index),
        notes=notes,
    )


def header_to_field(header: Any) -> str | None:
    normalized = normalize_header(header)
    for field_name, synonyms in HEADER_SYNONYMS.items():
        if normalized in synonyms:
            return field_name
    return None


class DistributorXlsParser:
    """Deterministic parser for legacy distributor .xls quote workbooks."""

    def parse(self, path: Path) -> DistributorQuote:
        try:
            book = xlrd.open_workbook(path)
        except (OSError, xlrd.biffh.XLRDError) as exc:
            raise ParseError(f"Could not open distributor XLS workbook: {path}") from exc

        header_maps = self._detect_line_sheets(book)
        if not header_maps:
            raise ParseError("No worksheet with distributor line-item columns was detected.")

        primary = self._choose_primary_line_sheet(header_maps)
        metadata, metadata_evidence = self._extract_metadata(path, book)
        currency = normalize_currency(metadata.get("currency", "USD"))

        parsed_lines = self._parse_lines(path, primary, currency, getattr(book, "datemode", None))
        if not parsed_lines:
            raise ParseError(
                f"No source item lines were found on worksheet {primary.sheet.name!r}."
            )

        self._supplement_from_duplicate_sheets(
            path=path,
            primary=primary,
            parsed_lines=parsed_lines,
            duplicate_maps=[candidate for candidate in header_maps if candidate is not primary],
        )

        total_list_price, total_reseller_price, total_evidence = self._extract_totals(
            path=path,
            header_map=primary,
            currency=currency,
        )

        self._validate_line_arithmetic(parsed_lines)
        self._validate_totals(parsed_lines, total_list_price, total_reseller_price)

        payment_schedule = self._extract_payment_schedule(path, book, currency)
        self._validate_payment_schedule(payment_schedule, total_reseller_price)

        terms = self._extract_terms(path, book, primary)

        quote_number = metadata.get("quote_number")
        if not quote_number:
            raise ParseError("Distributor quote number was not found in workbook metadata.")

        return DistributorQuote(
            document_path=path,
            quote_number=quote_number,
            supplier_quote_number=metadata.get("supplier_quote_number"),
            supplier_opportunity_number=metadata.get("supplier_opportunity_number"),
            quote_name=metadata.get("quote_name"),
            reseller=metadata.get("reseller"),
            end_user=metadata.get("end_user"),
            currency=currency,
            quote_generation_date=self._metadata_date(metadata, "quote_generation_date"),
            quote_expiration_date=self._metadata_date(metadata, "quote_expiration_date"),
            contract_start_date=self._metadata_date(metadata, "contract_start_date"),
            contract_end_date=self._metadata_date(metadata, "contract_end_date"),
            lines=[parsed.line for parsed in parsed_lines],
            payment_schedule=payment_schedule,
            terms=terms,
            total_list_price=total_list_price,
            total_reseller_price=total_reseller_price,
            evidence=[*metadata_evidence, *total_evidence],
        )

    def _detect_line_sheets(self, book: Any) -> list[HeaderMap]:
        detected: list[HeaderMap] = []
        for sheet in book.sheets():
            for row_index in range(sheet.nrows):
                columns: dict[str, int] = {}
                for col_index in range(sheet.ncols):
                    field_name = header_to_field(sheet.cell_value(row_index, col_index))
                    if field_name and field_name not in columns:
                        columns[field_name] = col_index

                if REQUIRED_LINE_COLUMNS.issubset(columns):
                    detected.append(
                        HeaderMap(
                            sheet=sheet,
                            header_row_index=row_index,
                            columns=columns,
                            score=self._header_score(columns),
                        )
                    )
        return detected

    def _header_score(self, columns: dict[str, int]) -> int:
        preferred_columns = {
            "supplier",
            "product_class",
            "product_type",
            "current_item_status",
            "months_of_service",
            "serial_number",
            "service_start_date",
            "service_end_date",
        }
        return len(columns) + sum(5 for column in preferred_columns if column in columns)

    def _choose_primary_line_sheet(self, header_maps: list[HeaderMap]) -> HeaderMap:
        return sorted(
            header_maps,
            key=lambda item: (
                item.score,
                self._count_parseable_line_rows(item),
                item.sheet.ncols,
            ),
            reverse=True,
        )[0]

    def _count_parseable_line_rows(self, header_map: HeaderMap) -> int:
        count = 0
        for row_index in range(header_map.header_row_index + 1, header_map.sheet.nrows):
            if self._is_data_line(header_map, row_index):
                count += 1
        return count

    def _is_data_line(self, header_map: HeaderMap, row_index: int) -> bool:
        line_col = header_map.columns["line_number"]
        sku_col = header_map.columns["sku"]
        line_number = line_number_text(header_map.sheet.cell_value(row_index, line_col))
        sku = normalize_sku(header_map.sheet.cell_value(row_index, sku_col))
        return bool(line_number and sku)

    def _extract_metadata(
        self,
        path: Path,
        book: Any,
    ) -> tuple[dict[str, str], list[SourceEvidence]]:
        metadata: dict[str, str] = {}
        evidence: list[SourceEvidence] = []
        for sheet in book.sheets():
            if normalize_header(sheet.name) in {"xdo_metadata", "payment solutions"}:
                continue
            for row_index in range(min(sheet.nrows, 12)):
                for col_index in range(sheet.ncols):
                    raw_value = sheet.cell_value(row_index, col_index)
                    if not isinstance(raw_value, str) or ":" not in raw_value:
                        continue
                    raw_label, raw_metadata_value = raw_value.split(":", 1)
                    label = normalize_header(raw_label)
                    metadata_field = METADATA_FIELDS.get(label)
                    metadata_value = normalize_whitespace(raw_metadata_value)
                    if metadata_field and metadata_value and metadata_field not in metadata:
                        metadata[metadata_field] = metadata_value
                        evidence.append(
                            evidence_for_cell(
                                path,
                                sheet,
                                row_index,
                                col_index,
                                header=raw_label.strip(),
                                source_record_id=f"{sheet.name}!{cell_ref(row_index, col_index)}",
                            )
                        )
        return metadata, evidence

    def _metadata_date(self, metadata: dict[str, str], key: str) -> date | None:
        return parse_date_value(metadata[key]) if key in metadata else None

    def _parse_lines(
        self,
        path: Path,
        header_map: HeaderMap,
        currency: str,
        datemode: int | None,
    ) -> list[ParsedLineRow]:
        parsed: list[ParsedLineRow] = []
        for row_index in range(header_map.header_row_index + 1, header_map.sheet.nrows):
            if not self._is_data_line(header_map, row_index):
                continue

            line_number = line_number_text(self._value(header_map, row_index, "line_number"))
            sku = normalize_sku(self._value(header_map, row_index, "sku"))
            if not line_number or not sku:
                continue

            source_record_id = f"{header_map.sheet.name}!R{row_index + 1}"
            line_id = (
                f"distributor:{self._stable_sheet_id(header_map.sheet.name)}:"
                f"{line_number}:R{row_index + 1}"
            )
            line = QuoteLine(
                id=line_id,
                source_record_id=source_record_id,
                line_number=line_number,
                sku=sku,
                description=normalize_whitespace(self._value(header_map, row_index, "description")),
                quantity=to_decimal(self._value(header_map, row_index, "quantity")),
                list_unit_price=to_money(
                    self._value(header_map, row_index, "list_unit_price"),
                    currency,
                ),
                list_extended_price=to_money(
                    self._value(header_map, row_index, "list_extended_price"),
                    currency,
                ),
                reseller_unit_price=to_money(
                    self._value(header_map, row_index, "reseller_unit_price"),
                    currency,
                ),
                reseller_extended_price=to_money(
                    self._value(header_map, row_index, "reseller_extended_price"),
                    currency,
                ),
                discount_percent=to_decimal(self._value(header_map, row_index, "discount_percent")),
                service_start_date=parse_date_value(
                    self._value(header_map, row_index, "service_start_date"),
                    datemode,
                ),
                service_end_date=parse_date_value(
                    self._value(header_map, row_index, "service_end_date"),
                    datemode,
                ),
                serial_number=normalize_serial(self._value(header_map, row_index, "serial_number")),
                supplier=normalize_optional_text(self._value(header_map, row_index, "supplier")),
                product_class=normalize_optional_text(
                    self._value(header_map, row_index, "product_class")
                ),
                product_type=normalize_optional_text(
                    self._value(header_map, row_index, "product_type")
                ),
                product_category=normalize_optional_text(
                    self._value(header_map, row_index, "product_type")
                )
                or normalize_optional_text(self._value(header_map, row_index, "product_class")),
                current_item_status=normalize_optional_text(
                    self._value(header_map, row_index, "current_item_status")
                ),
                months_of_service=to_decimal(
                    self._value(header_map, row_index, "months_of_service")
                ),
                covered_sku=normalize_sku(self._value(header_map, row_index, "covered_sku")),
                covered_sku_description=normalize_optional_text(
                    self._value(header_map, row_index, "covered_sku_description")
                ),
                subscription=normalize_optional_text(
                    self._value(header_map, row_index, "subscription")
                ),
                evidence=[
                    evidence_for_row(
                        path,
                        header_map.sheet,
                        row_index,
                        source_record_id=source_record_id,
                        notes="Primary distributor line row.",
                    )
                ],
            )
            parsed.append(ParsedLineRow(line=line, row_index=row_index))
        return parsed

    def _value(self, header_map: HeaderMap, row_index: int, field_name: str) -> Any:
        col_index = header_map.columns.get(field_name)
        if col_index is None:
            return ""
        return header_map.sheet.cell_value(row_index, col_index)

    def _stable_sheet_id(self, sheet_name: str) -> str:
        return re.sub(r"[^A-Z0-9]+", "_", sheet_name.upper()).strip("_")

    def _supplement_from_duplicate_sheets(
        self,
        *,
        path: Path,
        primary: HeaderMap,
        parsed_lines: list[ParsedLineRow],
        duplicate_maps: list[HeaderMap],
    ) -> None:
        primary_signature = self._line_signature(primary)
        for duplicate in duplicate_maps:
            if self._line_signature(duplicate) != primary_signature:
                continue
            supplemental_rows = self._supplemental_rows_by_key(duplicate)
            for parsed in parsed_lines:
                key = (parsed.line.line_number, parsed.line.sku)
                supplemental = supplemental_rows.get(key)
                if supplemental is None:
                    continue
                self._apply_supplemental_values(path, duplicate, supplemental, parsed.line)

    def _line_signature(self, header_map: HeaderMap) -> tuple[tuple[str | None, str | None], ...]:
        signature: list[tuple[str | None, str | None]] = []
        for row_index in range(header_map.header_row_index + 1, header_map.sheet.nrows):
            if not self._is_data_line(header_map, row_index):
                continue
            signature.append(
                (
                    line_number_text(self._value(header_map, row_index, "line_number")),
                    normalize_sku(self._value(header_map, row_index, "sku")),
                )
            )
        return tuple(signature)

    def _supplemental_rows_by_key(
        self,
        header_map: HeaderMap,
    ) -> dict[tuple[str | None, str | None], int]:
        rows: dict[tuple[str | None, str | None], int] = {}
        for row_index in range(header_map.header_row_index + 1, header_map.sheet.nrows):
            if not self._is_data_line(header_map, row_index):
                continue
            rows[
                (
                    line_number_text(self._value(header_map, row_index, "line_number")),
                    normalize_sku(self._value(header_map, row_index, "sku")),
                )
            ] = row_index
        return rows

    def _apply_supplemental_values(
        self,
        path: Path,
        header_map: HeaderMap,
        row_index: int,
        line: QuoteLine,
    ) -> None:
        updated = False
        covered_sku = normalize_sku(self._value(header_map, row_index, "covered_sku"))
        covered_description = normalize_optional_text(
            self._value(header_map, row_index, "covered_sku_description")
        )
        subscription = normalize_optional_text(self._value(header_map, row_index, "subscription"))

        if covered_sku and line.covered_sku is None:
            line.covered_sku = covered_sku
            updated = True
        if covered_description and line.covered_sku_description is None:
            line.covered_sku_description = covered_description
            updated = True
        if subscription and line.subscription is None:
            line.subscription = subscription
            updated = True

        if updated:
            line.evidence.append(
                evidence_for_row(
                    path,
                    header_map.sheet,
                    row_index,
                    source_record_id=f"{header_map.sheet.name}!R{row_index + 1}",
                    notes="Supplemental duplicate representation row.",
                )
            )

    def _extract_totals(
        self,
        *,
        path: Path,
        header_map: HeaderMap,
        currency: str,
    ) -> tuple[Money | None, Money | None, list[SourceEvidence]]:
        list_total: Money | None = None
        reseller_total: Money | None = None
        evidence: list[SourceEvidence] = []
        line_col = header_map.columns["line_number"]
        for row_index in range(header_map.header_row_index + 1, header_map.sheet.nrows):
            label = normalize_header(header_map.sheet.cell_value(row_index, line_col))
            if label != "total":
                continue

            list_col = header_map.columns["list_extended_price"]
            reseller_col = header_map.columns["reseller_extended_price"]
            list_total = to_money(header_map.sheet.cell_value(row_index, list_col), currency)
            reseller_total = to_money(
                header_map.sheet.cell_value(row_index, reseller_col),
                currency,
            )
            evidence.extend(
                [
                    evidence_for_cell(
                        path,
                        header_map.sheet,
                        row_index,
                        list_col,
                        header="List Price Ext",
                        source_record_id=(
                            f"{header_map.sheet.name}!{cell_ref(row_index, list_col)}"
                        ),
                    ),
                    evidence_for_cell(
                        path,
                        header_map.sheet,
                        row_index,
                        reseller_col,
                        header="Reseller Price Ext",
                        source_record_id=(
                            f"{header_map.sheet.name}!{cell_ref(row_index, reseller_col)}"
                        ),
                    ),
                ]
            )
            break

        return list_total, reseller_total, evidence

    def _validate_line_arithmetic(self, parsed_lines: list[ParsedLineRow]) -> None:
        for parsed in parsed_lines:
            line = parsed.line
            if line.quantity is None:
                raise ParseError(
                    f"Missing quantity for source line {line.source_record_id}.",
                    line.evidence,
                )

            self._validate_money_product(
                line=line,
                unit=line.list_unit_price,
                extended=line.list_extended_price,
                label="list/MSRP",
            )
            self._validate_money_product(
                line=line,
                unit=line.reseller_unit_price,
                extended=line.reseller_extended_price,
                label="reseller",
            )

    def _validate_money_product(
        self,
        *,
        line: QuoteLine,
        unit: Money | None,
        extended: Money | None,
        label: str,
    ) -> None:
        if unit is None or extended is None or line.quantity is None:
            raise ParseError(
                f"Missing {label} money values for source line {line.source_record_id}.",
                line.evidence,
            )
        expected = (line.quantity * unit.amount).quantize(CENT, rounding=ROUND_HALF_UP)
        delta = abs(expected - extended.amount)
        if delta > LINE_TOLERANCE:
            raise ParseError(
                f"{label} arithmetic failed for {line.source_record_id}: "
                f"{line.quantity} * {unit.amount} = {expected}, found {extended.amount}.",
                line.evidence,
            )

    def _validate_totals(
        self,
        parsed_lines: list[ParsedLineRow],
        total_list_price: Money | None,
        total_reseller_price: Money | None,
    ) -> None:
        if total_list_price is None or total_reseller_price is None:
            raise ParseError("Source quote total row was not found.")

        parsed_list_total = sum(
            line.line.list_extended_price.amount
            for line in parsed_lines
            if line.line.list_extended_price is not None
        ).quantize(CENT, rounding=ROUND_HALF_UP)
        parsed_reseller_total = sum(
            line.line.reseller_extended_price.amount
            for line in parsed_lines
            if line.line.reseller_extended_price is not None
        ).quantize(CENT, rounding=ROUND_HALF_UP)

        if abs(parsed_list_total - total_list_price.amount) > LINE_TOLERANCE:
            raise ParseError(
                f"Parsed list/MSRP total {parsed_list_total} does not reconcile to "
                f"source total {total_list_price.amount}."
            )
        if abs(parsed_reseller_total - total_reseller_price.amount) > LINE_TOLERANCE:
            raise ParseError(
                f"Parsed reseller total {parsed_reseller_total} does not reconcile to "
                f"source total {total_reseller_price.amount}."
            )

    def _extract_payment_schedule(
        self,
        path: Path,
        book: Any,
        currency: str,
    ) -> list[PaymentScheduleEntry]:
        entries: list[PaymentScheduleEntry] = []
        pattern = re.compile(
            r"Payment\s+#(?P<number>\d+)\s+"
            r"(?P<amount>\d[\d,]*\.\d{2})\s+is\s+"
            r"(?P<description>.*?)(?=Payment\s+#\d+|Additional Terms|$)",
            re.IGNORECASE | re.DOTALL,
        )
        for sheet in book.sheets():
            if normalize_header(sheet.name) != "notes":
                continue
            for row_index in range(sheet.nrows):
                text = normalize_whitespace(row_text(sheet, row_index))
                for match in pattern.finditer(text):
                    number = match.group("number")
                    amount = to_money(match.group("amount"), currency)
                    if amount is None:
                        continue
                    source_record_id = f"{sheet.name}!R{row_index + 1}:payment-{number}"
                    entries.append(
                        PaymentScheduleEntry(
                            id=f"payment-{number}",
                            period=f"Payment #{number}",
                            amount=amount,
                            evidence=[
                                evidence_for_row(
                                    path,
                                    sheet,
                                    row_index,
                                    source_record_id=source_record_id,
                                    notes=normalize_whitespace(match.group("description")),
                                )
                            ],
                        )
                    )
        return entries

    def _validate_payment_schedule(
        self,
        payment_schedule: list[PaymentScheduleEntry],
        total_reseller_price: Money | None,
    ) -> None:
        if not payment_schedule or total_reseller_price is None:
            return
        payment_total = sum(entry.amount.amount for entry in payment_schedule).quantize(
            CENT,
            rounding=ROUND_HALF_UP,
        )
        if abs(payment_total - total_reseller_price.amount) > LINE_TOLERANCE:
            raise ParseError(
                f"Payment schedule total {payment_total} does not reconcile to "
                f"source reseller total {total_reseller_price.amount}."
            )

    def _extract_terms(self, path: Path, book: Any, primary: HeaderMap) -> list[QuoteTerm]:
        terms: list[QuoteTerm] = []
        seen_values: set[str] = set()
        for term in self._extract_notes_terms(path, book):
            key = normalize_header(term.value)
            if key not in seen_values:
                seen_values.add(key)
                terms.append(term)
        for term in self._extract_sheet_terms(path, primary):
            key = normalize_header(term.value)
            if key not in seen_values:
                seen_values.add(key)
                terms.append(term)
        return terms

    def _extract_notes_terms(self, path: Path, book: Any) -> list[QuoteTerm]:
        terms: list[QuoteTerm] = []
        for sheet in book.sheets():
            if normalize_header(sheet.name) != "notes":
                continue
            for row_index in range(sheet.nrows):
                value = normalize_whitespace(row_text(sheet, row_index))
                if not value or normalize_header(value) == "notes:":
                    continue
                source_record_id = f"{sheet.name}!R{row_index + 1}"
                terms.append(
                    QuoteTerm(
                        id=f"term:{self._stable_sheet_id(sheet.name)}:{row_index + 1}",
                        name="Supplier Note",
                        value=value,
                        normalized_value=value,
                        evidence=[
                            evidence_for_row(
                                path,
                                sheet,
                                row_index,
                                source_record_id=source_record_id,
                            )
                        ],
                    )
                )
        return terms

    def _extract_sheet_terms(self, path: Path, header_map: HeaderMap) -> list[QuoteTerm]:
        terms: list[QuoteTerm] = []
        term_started = False
        for row_index in range(header_map.header_row_index + 1, header_map.sheet.nrows):
            value = normalize_whitespace(row_text(header_map.sheet, row_index))
            if not value:
                continue
            normalized = normalize_header(value)
            if set(value) == {"_"}:
                continue
            if normalized.startswith("total ") or "summary totals" in normalized:
                continue
            if "terms" in normalized or "legal notification" in normalized:
                term_started = True
            if not term_started:
                continue
            source_record_id = f"{header_map.sheet.name}!R{row_index + 1}"
            terms.append(
                QuoteTerm(
                    id=f"term:{self._stable_sheet_id(header_map.sheet.name)}:{row_index + 1}",
                    name="Distributor Terms",
                    value=value,
                    normalized_value=value,
                    evidence=[
                        evidence_for_row(
                            path,
                            header_map.sheet,
                            row_index,
                            source_record_id=source_record_id,
                        )
                    ],
                )
            )
        return terms


def normalized_summary(quote: DistributorQuote) -> dict[str, Any]:
    return {
        "quote_number": quote.quote_number,
        "supplier_quote_number": quote.supplier_quote_number,
        "quote_name": quote.quote_name,
        "reseller": quote.reseller,
        "end_user": quote.end_user,
        "currency": quote.currency,
        "quote_generation_date": quote.quote_generation_date.isoformat()
        if quote.quote_generation_date
        else None,
        "quote_expiration_date": quote.quote_expiration_date.isoformat()
        if quote.quote_expiration_date
        else None,
        "contract_start_date": quote.contract_start_date.isoformat()
        if quote.contract_start_date
        else None,
        "contract_end_date": quote.contract_end_date.isoformat()
        if quote.contract_end_date
        else None,
        "line_count": len(quote.lines),
        "list_total": str(quote.total_list_price.amount) if quote.total_list_price else None,
        "reseller_total": str(quote.total_reseller_price.amount)
        if quote.total_reseller_price
        else None,
        "payment_schedule_total": _payment_schedule_total(quote),
        "payment_schedule": [
            {"period": entry.period, "amount": str(entry.amount.amount)}
            for entry in quote.payment_schedule
        ],
        "lines": [
            {
                "line_number": line.line_number,
                "sku": line.sku,
                "quantity": str(line.quantity),
                "list_unit_price": str(line.list_unit_price.amount)
                if line.list_unit_price
                else None,
                "list_extended_price": str(line.list_extended_price.amount)
                if line.list_extended_price
                else None,
                "reseller_unit_price": str(line.reseller_unit_price.amount)
                if line.reseller_unit_price
                else None,
                "reseller_extended_price": str(line.reseller_extended_price.amount)
                if line.reseller_extended_price
                else None,
                "serial_number": line.serial_number,
                "service_start_date": line.service_start_date.isoformat()
                if line.service_start_date
                else None,
                "service_end_date": line.service_end_date.isoformat()
                if line.service_end_date
                else None,
                "product_class": line.product_class,
                "product_type": line.product_type,
                "covered_sku": line.covered_sku,
                "evidence": [
                    {
                        "sheet": evidence.excel_sheet,
                        "row": evidence.excel_row,
                        "range": evidence.excel_range or evidence.excel_cell,
                    }
                    for evidence in line.evidence
                ],
            }
            for line in quote.lines
        ],
        "term_count": len(quote.terms),
    }


def _payment_schedule_total(quote: DistributorQuote) -> str | None:
    if not quote.payment_schedule:
        return None
    total = sum(
        (entry.amount.amount for entry in quote.payment_schedule),
        Decimal("0.00"),
    ).quantize(CENT, rounding=ROUND_HALF_UP)
    return str(total)


def main(argv: list[str] | None = None) -> None:
    argument_parser = argparse.ArgumentParser(
        description="Print a normalized distributor quote JSON payload."
    )
    argument_parser.add_argument("path", type=Path)
    argument_parser.add_argument(
        "--summary",
        action="store_true",
        help="Print a compact normalized summary instead of the full Pydantic model.",
    )
    args = argument_parser.parse_args(argv)

    quote = DistributorXlsParser().parse(args.path)
    if args.summary:
        print(json.dumps(normalized_summary(quote), indent=2))
        return
    print(quote.model_dump_json(indent=2))


if __name__ == "__main__":
    main()
