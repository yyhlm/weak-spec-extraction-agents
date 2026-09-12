# Scientific Extraction Agent With Weak Task Specification

Code for constructing and optimizing a scientific-document extraction agent from a short task goal and unannotated PDF documents. The pipeline contains schema construction, section-wise candidate--resolve--review extraction, textual-gradient optimization, adaptive training rubrics, and fixed-rubric checkpoint selection.

## Prerequisites

- Python 3.10 or newer
- An OpenAI-compatible API or Google Gemini API
- PDF files for schema reference, policy updates, checkpoint selection, and target extraction
- Sufficient API quota for full-document processing and optimization

The default example uses an OpenAI-compatible endpoint. Inline PDF input requires an endpoint that supports the Responses API with `input_file` data. For providers without that capability, set `use_responses_file_input: false` and `use_pdf_upload: false` to use locally extracted PDF text.

## Installation

```bash
python -m venv .venv
```

Activate the environment on Windows:

```powershell
.venv\Scripts\Activate.ps1
```

or on Linux/macOS:

```bash
source .venv/bin/activate
```

Install the package:

```bash
python -m pip install -e .
```

Copy the example files:

```powershell
Copy-Item .env.example .env
Copy-Item config.example.yaml config.yaml
```

On Linux/macOS, use `cp` instead of `Copy-Item`. Put the API key in `.env`, then set `base_url`, `model`, PDF directories, and concurrency in `config.yaml`.

Expected input layout for the example configuration:

```text
pdf/
  schema_reference/
  schema_update/
  schema_selection/
  extraction_update/
  extraction_selection/
  target/
```

The PDF sets are not included.

## Run the agent

Run schema construction and extraction optimization:

```bash
python -m paper_extract_agent.main --config config.yaml --stage all --goal "Extract information from scientific papers" --downstream-schema-source best --target-run-mode best --skip-completed-documents
```

Run schema construction only:

```bash
python -m paper_extract_agent.main --config config.yaml --stage plan_evo --goal "Extract information from scientific papers"
```

Run extraction with an existing schema:

```bash
python -m paper_extract_agent.main --config config.yaml --stage extract_review --goal "Extract information from scientific papers" --schema-file path/to/schema.json --skip-completed-documents
```

Run the main ablation variants:

```bash
python tools/run_full_ablation.py --config config.yaml --goal "Extract information from scientific papers" --output-dir ./output/ablation --variants notextgrad,textgrad1,textgrad2,textgrad --downstream-schema-source best --target-run-mode best --skip-completed-documents
```

Outputs are written below the configured `output_dir`. Reusing the same command with `--skip-completed-documents` resumes document-level work when compatible checkpoints are present.
