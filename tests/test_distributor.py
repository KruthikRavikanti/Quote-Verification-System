from __future__ import annotations

from datetime import date
from decimal import Decimal
from pathlib import Path

import pytest

from quote_verifier.parsers import ParseError
from quote_verifier.parsers.distributor import DistributorXlsParser, normalized_summary

FIXTURE_PATH = Path(
    "data/raw/SWS16504843-V4-DYNAMIX GROUP INC_Customer A_RUBRIK_Q-846785_032026 - "
    "coterm 10.28.2029.xls"
)


def test_distributor_fixture_metadata_totals_and_payments() -> None:
    quote = DistributorXlsParser().parse(FIXTURE_PATH)

    assert quote.quote_number == "SWS16504843-V4"
    assert quote.supplier_quote_number == "Q-846785"
    assert quote.quote_name == "DYNAMIX GROUP INC_Customer A_RUBRIK_Q-846785_032026"
    assert quote.reseller == "DYNAMIX GROUP INC-1019775"
    assert quote.end_user == "Customer A"
    assert quote.currency == "USD"
    assert quote.quote_generation_date == date(2026, 3, 20)
    assert quote.quote_expiration_date == date(2026, 4, 30)
    assert quote.contract_start_date == date(2026, 4, 27)
    assert quote.contract_end_date == date(2029, 4, 26)
    assert quote.total_list_price is not None
    assert quote.total_list_price.amount == Decimal("1160898.00")
    assert quote.total_reseller_price is not None
    assert quote.total_reseller_price.amount == Decimal("416456.46")
    assert [entry.amount.amount for entry in quote.payment_schedule] == [
        Decimal("177053.54"),
        Decimal("152561.68"),
        Decimal("86841.24"),
    ]
    assert sum(entry.amount.amount for entry in quote.payment_schedule) == Decimal("416456.46")


def test_distributor_fixture_extracts_repeated_source_line_occurrences() -> None:
    quote = DistributorXlsParser().parse(FIXTURE_PATH)

    assert len(quote.lines) == 12
    assert [line.line_number for line in quote.lines] == [str(number) for number in range(1, 13)]

    repeated_bt_lines = [line for line in quote.lines if line.sku == "RS-BT-FE-PE-PA"]
    assert len(repeated_bt_lines) == 4
    assert [line.line_number for line in repeated_bt_lines] == ["8", "9", "11", "12"]
    assert [line.quantity for line in repeated_bt_lines] == [
        Decimal("30.0"),
        Decimal("120.0"),
        Decimal("60.0"),
        Decimal("30.0"),
    ]

    repeated_hw_lines = [line for line in quote.lines if line.sku == "RS-HW-SVC-PE-S2"]
    assert len(repeated_hw_lines) == 3
    assert [line.reseller_extended_price.amount for line in repeated_hw_lines] == [
        Decimal("3214.91"),
        Decimal("3214.91"),
        Decimal("3070.75"),
    ]


def test_distributor_fixture_line_values_and_evidence() -> None:
    quote = DistributorXlsParser().parse(FIXTURE_PATH)

    first = quote.lines[0]
    assert first.id.startswith("distributor:RUBRIK_INC:1:")
    assert first.source_record_id == "RUBRIK INC.!R7"
    assert first.sku == "RS-HW-SVC-PE-S1"
    assert first.description == "Support for R6000S-1 hardware, prepay; Premium support"
    assert first.quantity == Decimal("1.0")
    assert first.list_unit_price is not None
    assert first.list_unit_price.amount == Decimal("5508.00")
    assert first.list_extended_price is not None
    assert first.list_extended_price.amount == Decimal("5508.00")
    assert first.reseller_unit_price is not None
    assert first.reseller_unit_price.amount == Decimal("4687.31")
    assert first.reseller_extended_price is not None
    assert first.reseller_extended_price.amount == Decimal("4687.31")
    assert first.serial_number == "AA211564160057"
    assert first.service_start_date == date(2026, 4, 27)
    assert first.service_end_date == date(2029, 4, 26)
    assert first.product_class == "SVC"
    assert first.product_type == "SVC"
    assert first.evidence[0].excel_sheet == "RUBRIK INC."
    assert first.evidence[0].excel_row == 7
    assert first.evidence[0].excel_range == "A7:U7"


def test_distributor_fixture_extracts_terms_with_evidence() -> None:
    quote = DistributorXlsParser().parse(FIXTURE_PATH)

    assert len(quote.terms) >= 4
    assert any("non-cancelable" in term.value for term in quote.terms)
    assert any("ARROW" in term.value and "TERMS" in term.value for term in quote.terms)
    assert all(term.evidence for term in quote.terms)
    assert {term.evidence[0].source_kind for term in quote.terms} == {"excel"}


def test_normalized_summary_is_json_ready() -> None:
    summary = normalized_summary(DistributorXlsParser().parse(FIXTURE_PATH))

    assert summary["quote_number"] == "SWS16504843-V4"
    assert summary["line_count"] == 12
    assert summary["reseller_total"] == "416456.46"
    assert summary["payment_schedule_total"] == "416456.46"


def test_non_xls_input_raises_parse_error(tmp_path: Path) -> None:
    bad_path = tmp_path / "not-a-workbook.xls"
    bad_path.write_text("not actually an xls workbook")

    with pytest.raises(ParseError, match="Could not open distributor XLS workbook"):
        DistributorXlsParser().parse(bad_path)


class FakeSheet:
    def __init__(self, name: str, rows: list[list[object]]) -> None:
        self.name = name
        self._rows = rows
        self.nrows = len(rows)
        self.ncols = max(len(row) for row in rows)

    def cell_value(self, row_index: int, col_index: int) -> object:
        row = self._rows[row_index]
        if col_index >= len(row):
            return ""
        return row[col_index]


class FakeBook:
    datemode = 0

    def __init__(self, sheets: list[FakeSheet]) -> None:
        self._sheets = sheets

    def sheets(self) -> list[FakeSheet]:
        return self._sheets


def test_workbook_without_line_sheet_raises_parse_error(monkeypatch: pytest.MonkeyPatch) -> None:
    from quote_verifier.parsers import distributor

    monkeypatch.setattr(
        distributor.xlrd,
        "open_workbook",
        lambda _path: FakeBook([FakeSheet("Notes", [["Notes:"], ["Only notes here"]])]),
    )

    with pytest.raises(ParseError, match="No worksheet with distributor line-item columns"):
        DistributorXlsParser().parse(Path("fake.xls"))


def test_line_arithmetic_mismatch_raises_parse_error(monkeypatch: pytest.MonkeyPatch) -> None:
    from quote_verifier.parsers import distributor

    rows = [
        ["Arrow Quote#: BAD-1"],
        [
            "Line",
            "Item Number",
            "Description",
            "Qty Quoted",
            "List Price",
            "List Price Ext",
            "Reseller Price",
            "Reseller Price Ext",
        ],
        [1, "BAD-SKU", "Broken arithmetic", 2, 10, 25, 5, 10],
        ["Total", "", "", "", "", 25, "", 10],
    ]
    monkeypatch.setattr(
        distributor.xlrd,
        "open_workbook",
        lambda _path: FakeBook([FakeSheet("Lines", rows)]),
    )

    with pytest.raises(ParseError, match="list/MSRP arithmetic failed"):
        DistributorXlsParser().parse(Path("fake.xls"))

