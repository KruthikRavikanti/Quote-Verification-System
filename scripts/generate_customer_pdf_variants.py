from __future__ import annotations

import argparse
import json
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pymupdf as fitz

from quote_verifier.models import Verdict
from quote_verifier.report import failures_for, warnings_for
from quote_verifier.verifier import QuoteVerifier

SOURCE_PDF = Path("data/raw/SAMPLE - Customer Quote Rev 03.pdf")
DISTRIBUTOR_XLS = Path(
    "data/raw/SWS16504843-V4-DYNAMIX GROUP INC_Customer A_RUBRIK_Q-846785_032026 - "
    "coterm 10.28.2029.xls"
)
DEFAULT_OUTPUT_DIR = Path("data/generated/customer_quote_variants")
DEFAULT_RESULTS_JSON = Path("reports/customer_pdf_variant_results.json")


@dataclass(frozen=True)
class PdfReplacement:
    page_number: int
    old: str
    new: str
    occurrence_indices: tuple[int, ...] | None = None


@dataclass(frozen=True)
class VariantSpec:
    name: str
    replacements: tuple[PdfReplacement, ...]
    expected_verdict: Verdict
    expected_rule_markers: tuple[str, ...] = ()
    note: str = ""


@dataclass(frozen=True)
class VariantResult:
    name: str
    path: Path
    expected_verdict: Verdict
    actual_verdict: Verdict | None
    expected_rule_markers: tuple[str, ...]
    failure_ids: tuple[str, ...]
    failure_messages: tuple[str, ...]
    warning_ids: tuple[str, ...]
    warning_messages: tuple[str, ...]
    summary: str
    error: str | None = None


def repl(
    page_number: int,
    old: str,
    new: str,
    occurrence_indices: tuple[int, ...] | None = None,
) -> PdfReplacement:
    return PdfReplacement(
        page_number=page_number,
        old=old,
        new=new,
        occurrence_indices=occurrence_indices,
    )


VARIANT_SPECS: tuple[VariantSpec, ...] = (
    VariantSpec(
        name="safe_baseline_copy",
        replacements=(),
        expected_verdict=Verdict.SAFE_TO_SEND,
        note="Unmodified customer quote copied as a control PDF.",
    ),
    VariantSpec(
        name="msrp_overage_cent",
        replacements=(
            repl(3, "$5,209.00", "$5,508.01"),
            repl(1, "$75,619.00", "$75,918.01"),
            repl(3, "$75,619.00", "$75,918.01"),
            repl(3, "$25,206.33", "$25,306.00"),
            repl(3, "$25,206.34", "$25,306.01"),
            repl(1, "$462,830.98", "$463,129.99"),
        ),
        expected_verdict=Verdict.DO_NOT_SEND,
        expected_rule_markers=("pricing.msrp",),
        note="One customer SKU is priced $0.01 above distributor MSRP; totals are adjusted.",
    ),
    VariantSpec(
        name="line_extended_price_cent_error",
        replacements=(repl(3, "$5,209.00", "$5,209.01", occurrence_indices=(1,)),),
        expected_verdict=Verdict.DO_NOT_SEND,
        expected_rule_markers=("arithmetic.customer.customer:group-1:line-1:page-3.customer",),
        note="One line extended price is off by $0.01 while unit price remains unchanged.",
    ),
    VariantSpec(
        name="group_total_cent_error",
        replacements=(
            repl(1, "$75,619.00", "$75,619.01"),
            repl(3, "$75,619.00", "$75,619.01"),
        ),
        expected_verdict=Verdict.DO_NOT_SEND,
        expected_rule_markers=("arithmetic.customer.group.group-1.detail",),
        note="A group total is $0.01 above its underlying SKU detail total.",
    ),
    VariantSpec(
        name="grand_total_cent_error",
        replacements=(repl(1, "$462,830.98", "$462,830.99"),),
        expected_verdict=Verdict.DO_NOT_SEND,
        expected_rule_markers=("arithmetic.customer.grand_total",),
        note="Grand total is $0.01 above the sum of customer groups.",
    ),
    VariantSpec(
        name="overall_margin_low_499",
        replacements=(
            repl(4, "$1,241.00", "$1,036.81"),
            repl(4, "$148,920.00", "$124,417.20"),
            repl(1, "$159,223.98", "$134,721.18"),
            repl(4, "$159,223.98", "$134,721.18"),
            repl(4, "$31,844.80", "$26,944.24"),
            repl(4, "$63,689.59", "$53,888.47"),
            repl(1, "$462,830.98", "$438,328.18"),
        ),
        expected_verdict=Verdict.DO_NOT_SEND,
        expected_rule_markers=("margin.overall",),
        note="Totals reconcile, but overall gross margin rounds to 4.99%.",
    ),
    VariantSpec(
        name="overall_margin_high_2001",
        replacements=(
            repl(5, "$1,460.00", "$2,423.50"),
            repl(5, "$87,600.00", "$145,410.00"),
            repl(1, "$227,988.00", "$285,798.00"),
            repl(5, "$227,988.00", "$285,798.00"),
            repl(5, "$45,597.60", "$57,159.60"),
            repl(5, "$91,195.20", "$114,319.20"),
            repl(1, "$462,830.98", "$520,640.98"),
        ),
        expected_verdict=Verdict.DO_NOT_SEND,
        expected_rule_markers=("margin.overall",),
        note="Totals reconcile, no SKU exceeds MSRP, but overall margin is above 20%.",
    ),
    VariantSpec(
        name="quote_date_after_source_expiration",
        replacements=(repl(1, "Friday, April 10, 2026", "Friday, May 1, 2026"),),
        expected_verdict=Verdict.DO_NOT_SEND,
        expected_rule_markers=("date.customer_created_within_source_validity",),
        note="Customer quote date is after the distributor quote expiration date.",
    ),
    VariantSpec(
        name="valid_through_after_source_expiration",
        replacements=(repl(1, "Thursday, April 30, 2026", "Friday, May 1, 2026"),),
        expected_verdict=Verdict.DO_NOT_SEND,
        expected_rule_markers=("date.customer_validity_window",),
        note="Customer quote promises pricing beyond source quote validity.",
    ),
    VariantSpec(
        name="coverage_start_conflict",
        replacements=(
            repl(
                1,
                "Coverage dates 4/27/2026 - 4/26/2029 for SN AA211564160057",
                "Coverage dates 4/28/2026 - 4/26/2029 for SN AA211564160057",
                occurrence_indices=(0,),
            ),
            repl(
                3,
                "Coverage dates 4/27/2026 - 4/26/2029 for SN AA211564160057",
                "Coverage dates 4/28/2026 - 4/26/2029 for SN AA211564160057",
            ),
        ),
        expected_verdict=Verdict.DO_NOT_SEND,
        expected_rule_markers=("coverage_dates.matched",),
        note="Coverage start date conflicts with the source line coverage date.",
    ),
    VariantSpec(
        name="serial_number_conflict",
        replacements=(
            repl(1, "AA211564160057", "AA211564160999"),
            repl(3, "AA211564160057", "AA211564160999"),
        ),
        expected_verdict=Verdict.DO_NOT_SEND,
        expected_rule_markers=("serial_numbers.compatible",),
        note="Customer serial number no longer matches the source serial number.",
    ),
    VariantSpec(
        name="quantity_conflict",
        replacements=(
            repl(3, "30", "31"),
            repl(3, "$2,347.00", "$2,271.29"),
        ),
        expected_verdict=Verdict.DO_NOT_SEND,
        expected_rule_markers=("quantity_conflict",),
        note="Customer quantity is changed from 30 to 31 for an otherwise same-SKU row.",
    ),
    VariantSpec(
        name="unknown_customer_sku",
        replacements=(repl(3, "RS-HW-SVC-PE-S1", "RS-HW-SVC-PE-X9"),),
        expected_verdict=Verdict.REVIEW_REQUIRED,
        expected_rule_markers=("mapping.coverage",),
        note="Customer SKU is not present in the distributor quote.",
    ),
    VariantSpec(
        name="description_drift_safe",
        replacements=(
            repl(
                3,
                "Rubrik Support for R6000S-1 hardware, prepay; Premium",
                "Customer renewal support for R6000S-1 appliance; Premium",
            ),
        ),
        expected_verdict=Verdict.SAFE_TO_SEND,
        note="Wording changes but SKU, quantity, serial, dates, and prices still agree.",
    ),
)


def write_variant_pdf(source_pdf: Path, output_pdf: Path, spec: VariantSpec) -> None:
    output_pdf.parent.mkdir(parents=True, exist_ok=True)
    if not spec.replacements:
        shutil.copyfile(source_pdf, output_pdf)
        return

    document = fitz.open(source_pdf)
    insertions: list[tuple[int, fitz.Rect, str]] = []
    for replacement in spec.replacements:
        page = document[replacement.page_number - 1]
        rects = page.search_for(replacement.old)
        if replacement.occurrence_indices is not None:
            selected = [
                rect
                for index, rect in enumerate(rects)
                if index in replacement.occurrence_indices
            ]
        else:
            selected = rects
        if not selected:
            document.close()
            raise ValueError(
                f"{spec.name}: text not found on page {replacement.page_number}: "
                f"{replacement.old!r}"
            )
        for rect in selected:
            insertions.append((replacement.page_number - 1, fitz.Rect(rect), replacement.new))

    for page_index in sorted({page_index for page_index, _, _ in insertions}):
        page = document[page_index]
        page_insertions = [item for item in insertions if item[0] == page_index]
        for _, rect, _ in page_insertions:
            redaction_rect = fitz.Rect(rect)
            redaction_rect.x0 -= 1
            redaction_rect.x1 += 1
            redaction_rect.y0 -= 1
            redaction_rect.y1 += 1
            page.add_redact_annot(redaction_rect, fill=(1, 1, 1))
        page.apply_redactions()
        for _, rect, text in page_insertions:
            insertion_rect = fitz.Rect(rect)
            insertion_rect.x0 -= 2
            insertion_rect.x1 += 12
            insertion_rect.y0 -= 1
            insertion_rect.y1 += 4
            align = fitz.TEXT_ALIGN_RIGHT if text.startswith("$") else fitz.TEXT_ALIGN_LEFT
            page.insert_textbox(
                insertion_rect,
                text,
                fontsize=8,
                fontname="helv",
                color=(0, 0, 0),
                align=align,
            )

    document.save(output_pdf, garbage=4, deflate=True)
    document.close()


def generate_all_variants(
    *,
    output_dir: Path,
    source_pdf: Path = SOURCE_PDF,
    distributor_xls: Path = DISTRIBUTOR_XLS,
    verify: bool = True,
) -> list[VariantResult]:
    output_dir.mkdir(parents=True, exist_ok=True)
    verifier = QuoteVerifier()
    results: list[VariantResult] = []
    for spec in VARIANT_SPECS:
        output_pdf = output_dir / f"{spec.name}.pdf"
        try:
            write_variant_pdf(source_pdf, output_pdf, spec)
            if verify:
                report = verifier.verify_files(
                    distributor_path=distributor_xls,
                    customer_path=output_pdf,
                )
                failures = failures_for(report)
                warnings = warnings_for(report)
                results.append(
                    VariantResult(
                        name=spec.name,
                        path=output_pdf,
                        expected_verdict=spec.expected_verdict,
                        actual_verdict=report.verdict,
                        expected_rule_markers=spec.expected_rule_markers,
                        failure_ids=tuple(rule.id for rule in failures),
                        failure_messages=tuple(rule.message for rule in failures),
                        warning_ids=tuple(rule.id for rule in warnings),
                        warning_messages=tuple(rule.message for rule in warnings),
                        summary=report.summary,
                    )
                )
            else:
                results.append(
                    VariantResult(
                        name=spec.name,
                        path=output_pdf,
                        expected_verdict=spec.expected_verdict,
                        actual_verdict=None,
                        expected_rule_markers=spec.expected_rule_markers,
                        failure_ids=(),
                        failure_messages=(),
                        warning_ids=(),
                        warning_messages=(),
                        summary="PDF generated but not verified.",
                    )
                )
        except Exception as exc:
            results.append(
                VariantResult(
                    name=spec.name,
                    path=output_pdf,
                    expected_verdict=spec.expected_verdict,
                    actual_verdict=None,
                    expected_rule_markers=spec.expected_rule_markers,
                    failure_ids=(),
                    failure_messages=(),
                    warning_ids=(),
                    warning_messages=(),
                    summary="Variant generation or verification failed.",
                    error=str(exc),
                )
            )
    return results


def result_to_json(result: VariantResult) -> dict[str, Any]:
    return {
        "name": result.name,
        "path": str(result.path),
        "expected_verdict": result.expected_verdict.value,
        "actual_verdict": result.actual_verdict.value if result.actual_verdict else None,
        "expected_rule_markers": list(result.expected_rule_markers),
        "failure_ids": list(result.failure_ids),
        "failure_messages": list(result.failure_messages),
        "warning_ids": list(result.warning_ids),
        "warning_messages": list(result.warning_messages),
        "summary": result.summary,
        "error": result.error,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Generate adversarial customer quote PDFs.")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--source-pdf", type=Path, default=SOURCE_PDF)
    parser.add_argument("--distributor-xls", type=Path, default=DISTRIBUTOR_XLS)
    parser.add_argument("--results-json", type=Path, default=DEFAULT_RESULTS_JSON)
    parser.add_argument("--no-verify", action="store_true")
    args = parser.parse_args()

    results = generate_all_variants(
        output_dir=args.output_dir,
        source_pdf=args.source_pdf,
        distributor_xls=args.distributor_xls,
        verify=not args.no_verify,
    )
    args.results_json.parent.mkdir(parents=True, exist_ok=True)
    args.results_json.write_text(
        json.dumps([result_to_json(result) for result in results], indent=2),
        encoding="utf-8",
    )

    for result in results:
        actual = result.actual_verdict.value if result.actual_verdict else "ERROR"
        status = (
            "OK"
            if result.error is None and result.actual_verdict == result.expected_verdict
            else "CHECK"
        )
        print(
            f"{status:5} {result.name:38} "
            f"expected={result.expected_verdict.value} actual={actual}"
        )
        if result.error:
            print(f"      error: {result.error}")
        elif result.failure_ids:
            print(f"      failures: {', '.join(result.failure_ids)}")
        elif result.warning_ids:
            print(f"      warnings: {', '.join(result.warning_ids)}")
    print(f"\nGenerated PDFs: {args.output_dir}")
    print(f"Results JSON:   {args.results_json}")
    return 0 if all(result.error is None for result in results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
