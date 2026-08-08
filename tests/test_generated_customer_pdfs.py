from __future__ import annotations

from pathlib import Path

import pytest

from quote_verifier.models import Verdict
from scripts.generate_customer_pdf_variants import (
    VARIANT_SPECS,
    VariantResult,
    generate_all_variants,
)


@pytest.fixture(scope="module")
def generated_variant_results(tmp_path_factory: pytest.TempPathFactory) -> dict[str, VariantResult]:
    output_dir = tmp_path_factory.mktemp("customer_pdf_variants")
    results = generate_all_variants(output_dir=output_dir)
    return {result.name: result for result in results}


@pytest.mark.parametrize("spec", VARIANT_SPECS, ids=[spec.name for spec in VARIANT_SPECS])
def test_generated_customer_pdf_variant_verdicts(
    generated_variant_results: dict[str, VariantResult],
    spec,
) -> None:
    result = generated_variant_results[spec.name]

    assert result.error is None
    assert Path(result.path).exists()
    assert result.actual_verdict is spec.expected_verdict
    for marker in spec.expected_rule_markers:
        rule_text = " ".join(
            [
                *result.failure_ids,
                *result.failure_messages,
                *result.warning_ids,
                *result.warning_messages,
            ]
        )
        assert marker in rule_text


def test_generated_customer_pdf_suite_has_safe_and_blocking_cases(
    generated_variant_results: dict[str, VariantResult],
) -> None:
    verdicts = {name: result.actual_verdict for name, result in generated_variant_results.items()}

    assert verdicts["safe_baseline_copy"] is Verdict.SAFE_TO_SEND
    assert verdicts["description_drift_safe"] is Verdict.SAFE_TO_SEND
    assert verdicts["unknown_customer_sku"] is Verdict.REVIEW_REQUIRED
    assert any(verdict is Verdict.DO_NOT_SEND for verdict in verdicts.values())
