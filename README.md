# Dynamix Quote Verifier

I buil a terminal-based verifier that compares a customer PDF quote against the Arrow distributor XLS quote. it returns one of these verdicts:

- `SAFE_TO_SEND`
- `REVIEW_REQUIRED`
- `DO_NOT_SEND`

## Setup

```bash
python -m venv .venv
. .venv/bin/activate
pip install -e ".[dev]"
```

The project uses Python 3.11+, Pydantic v2, Typer, Rich, PyMuPDF, xlrd, RapidFuzz, Ollama, pytest, and Ruff.

## Ollama

Ollama is used only for ambiguous semantic mapping. Regular python libraries are used to extract spreadsheet/PDF values or to decide arithmetic rules.

```bash
ollama pull qwen3:8b
export OLLAMA_MODEL=qwen3:8b
```

Optional local-model controls:

```bash
export OLLAMA_TIMEOUT_SECONDS=60
export OLLAMA_NUM_PREDICT=1024
```

## Usage

Verify the supplied sample:

```bash
python -m quote_verifier.cli verify \
  --source "data/raw/SWS16504843-V4-DYNAMIX GROUP INC_Customer A_RUBRIK_Q-846785_032026 - coterm 10.28.2029.xls" \
  --customer "data/raw/SAMPLE - Customer Quote Rev 03.pdf"
```

Useful options:

```bash
python -m quote_verifier.cli verify \
  --source "data/raw/SWS16504843-V4-DYNAMIX GROUP INC_Customer A_RUBRIK_Q-846785_032026 - coterm 10.28.2029.xls" \
  --customer "data/raw/SAMPLE - Customer Quote Rev 03.pdf" \
  --evidence \
  --json-output reports/report.json
```

Inspect extracted normalized data:

```bash
python -m quote_verifier.cli inspect \
  --source "data/raw/SWS16504843-V4-DYNAMIX GROUP INC_Customer A_RUBRIK_Q-846785_032026 - coterm 10.28.2029.xls" \
  --customer "data/raw/SAMPLE - Customer Quote Rev 03.pdf"
```

Chat over a fixed verification report:

```bash
python -m quote_verifier.cli chat \
  --source "data/raw/SWS16504843-V4-DYNAMIX GROUP INC_Customer A_RUBRIK_Q-846785_032026 - coterm 10.28.2029.xls" \
  --customer "data/raw/SAMPLE - Customer Quote Rev 03.pdf"
```

There is no `--as-of` flag and no `--no-llm` flag.

## Architecture

```mermaid
flowchart LR
  XLS[Distributor XLS] --> DX[Deterministic XLS Parser]
  PDF[Customer PDF] --> CP[Deterministic PDF Parser]
  DX --> M[Normalized Quote Models]
  CP --> M
  M --> DM[Deterministic Matching]
  DM --> H[High-Confidence Matches]
  DM --> A[Ambiguous Candidates]
  A --> O[Ollama Semantic Adjudicator]
  O --> V[Validated AI Matches]
  H --> R[Python Rule Engine]
  V --> R
  R --> Report[Verification Report]
  Report --> CLI[Rich Terminal UI]
  Report --> Chat[Explanation Agent]
```

Core modules:

- `parsers/distributor.py`: xlrd-based legacy XLS extraction.
- `parsers/customer.py`: PyMuPDF native-text PDF extraction.
- `matching.py`: deterministic candidates, duplicate-SKU handling, bundle candidates.
- `adjudicator.py`: structured Ollama adjudication with Pydantic validation.
- `rules.py`: authoritative arithmetic, date, MSRP, margin, and mapping checks.
- `cli.py`: Typer/Rich terminal interface.

## Rules

Hard checks include:

- Customer and distributor line arithmetic.
- Customer group totals, billing schedules, and grand total.
- Distributor source list and reseller totals.
- Customer quote date on or before distributor expiration.
- Customer valid-through date not beyond distributor pricing validity.
- Matching SKU quantities, serials, and coverage dates.
- Customer unit price must not exceed distributor list/MSRP.
- Overall gross margin must be between 5% and 20%.

Gross margin formula:

```text
(customer sell - distributor cost) / customer sell
```

Individual SKU margins outside 5%-20% are warnings, not automatic failures, because margin allocation may vary by line. A SKU priced above MSRP is always a failure.

## AI Guardrails

Ollama may resolve:

- Duplicate SKU occurrence ambiguity.
- Bundle/consolidated customer groups.
- Product description differences.

Ollama may not override:

- Extracted prices, quantities, dates, or serial numbers.
- Arithmetic reconciliation.
- MSRP failures.
- Overall margin failures.
- Hard date or identifier contradictions.

Every accepted AI response must be valid JSON, reference only provided line/evidence IDs, and pass Python validation. A matching dollar amount alone is never enough to create a match.

## Testing

```bash
pytest
ruff check .
```

The test suite includes parser fixture checks, deterministic matching cases, mocked Ollama behavior, rule-engine adversarial cases, CLI tests, and generated customer PDF variants.

## Notes

- Terms are extracted for provenance/inspection, but they are not used for the send/review/do-not-send decision.
- Generated report JSON files under `reports/` are runtime outputs and are ignored by git.
- The generated customer PDFs under `data/generated/customer_quote_variants/` are adversarial demo fixtures.
