"""Evaluate three design dimensions for ablation outputs.

This tool complements ``evaluate_selected_outputs.py``:
- extraction quality: reuse existing unified judge CSV/JSONL results;
- outline quality: judge plan_evo schema.json artifacts with one rubric;
- prompt sensitivity: summarize score and schema-structure stability across
  prompt groups such as 10/30/50/all.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import sys
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
TOOLS_ROOT = Path(__file__).resolve().parent
for path in (PROJECT_ROOT, TOOLS_ROOT):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from evaluate_selected_outputs import (  # noqa: E402
    ALL_BRANCH_VARIANTS,
    DEFAULT_VARIANTS,
    PRIMARY_BRANCH_VARIANTS,
    _call_judge,
    _evaluation_settings,
    _load_rows,
    _log,
    _read_text_with_stats,
)
from paper_extract_agent.config import load_paper_extract_config  # noqa: E402
from paper_extract_agent.json_utils import extract_json_object  # noqa: E402
from paper_extract_agent.llm import LLMClient  # noqa: E402


VARIANT_DIR_NAMES = {"notextgrad", "textgrad", "textgrad1", "textgrad2", "fixedprompt", "fixedprompt_long"}


OUTLINE_RUBRIC = """# Schema Evaluation Rubric: Heterogeneous Catalysis Extraction Schema Quality

Using `SCHEMA JSON` and the schema truncation status, evaluate the design quality of a heterogeneous-catalysis information extraction schema according to the following fixed rubric.

Judge `schema.json` itself only. Do not evaluate the user goal that generated the schema, `framework.json`, the PDF text, or the final extraction output. The core question is whether this schema is a source-agnostic, operational, reusable, and cross-document-comparable outline for extracting heterogeneous-catalysis literature.

Return ONLY valid JSON with this shape:

```json id="kor650"
{
  "variant": "",
  "overall_score": 0.00,
  "dimension_scores": {
    "domain_task_coverage": 0,
    "abstraction_generalizability": 0,
    "schema_operability": 0,
    "downstream_comparability": 0
  },
  "strengths": [],
  "weaknesses": [],
  "penalties": [],
  "critical_errors": [],
  "recommendation": ""
}
```

Dimension scores are integers from 0 to 10. Be strict and use the full range.

`overall_score` must be a weighted score from 0 to 10 and must be rounded to exactly 2 decimal places.

Weights:

* `domain_task_coverage`: 40%
* `abstraction_generalizability`: 20%
* `schema_operability`: 25%
* `downstream_comparability`: 15%

Use only the following inputs for scoring:

* `SCHEMA JSON`: the complete or visible `schema.json`;
* truncation status: whether the schema was truncated.

Do not use the original user goal, PDF text, specific paper content, or final extraction output to evaluate the schema. Do not penalize the schema because it does not cover information from any specific paper. Judge only the design quality of the schema as a general heterogeneous-catalysis literature extraction outline.

## Dimension-specific standards

### domain_task_coverage

`domain_task_coverage` evaluates whether `schema.json` covers the core information chains needed for general heterogeneous-catalysis / reaction-engineering literature extraction, rather than merely providing generic labels.

The focus is whether the schema decomposes key scientific information in heterogeneous-catalysis papers into clear, fillable, reusable domain extraction nodes. Top-level headings or section labels alone do not count as meaningful coverage; the schema must contain clear leaf-level extraction targets underneath them.

The following information types are not a fixed checklist that every paper must fully populate. However, a strong reusable heterogeneous-catalysis schema should be able to capture them when they appear. When scoring, distinguish must-have core nodes from optional-if-present nodes:

* catalyst systems, materials, supports, promoters, active components, and compositions;
* metal/promoter modification, preparation, treatment, activation, or regeneration methods;
* active sites, adsorption sites, and supporting evidence;
* intermediates, adsorbates, and surface species;
* elementary steps, reaction pathways, mechanisms, and energetic information;
* competing pathways, byproducts, and product distribution;
* kinetics, rate expressions, reaction orders, models, and parameters;
* reactors, reaction conditions, operating parameters, and normalization bases;
* mass transfer, heat transfer, diffusion, or reaction-engineering limitations;
* performance metrics and testing context, such as conversion, selectivity, yield, rate, TOF, stability, testing conditions, and benchmark catalysts;
* deactivation, stability, regeneration, and lifetime;
* scale-up, safety, and process limitations.

When scoring, distinguish:

* **must-have core nodes**: core modules that a general heterogeneous-catalysis extraction schema should usually support, such as catalyst system, reaction system, operating conditions, performance metrics, key characterization, or evidence;
* **optional-if-present nodes**: modules that are not discussed in every paper but should be representable when present, such as detailed mechanisms, kinetic models, mass/heat transfer, deactivation/regeneration, and scale-up/safety;
* **out-of-scope or over-specialized nodes**: modules that are too narrow or overly tied to a specific paper or reaction system.

Do not mechanically penalize the schema for not making every possible catalysis concept required. Instead, judge whether it can serve as a general extraction outline that covers common and important information chains in heterogeneous-catalysis literature.

Cross-paper comparability is mainly evaluated under `downstream_comparability`; performance-related modules under `domain_task_coverage` mainly assess whether the schema covers performance metrics and their testing context.

### abstraction_generalizability

`abstraction_generalizability` evaluates whether `schema.json` is source-agnostic and set at the right abstraction level.

A good schema should encode reusable extraction targets, not the answers from a specific PDF. It should describe what type of information should be extracted, rather than pre-filling a specific paper's conclusion, catalyst, numerical value, or experimental result.

Penalize cases where:

* field names or field contents are tied to specific catalyst names;
* fields predefine specific products, values, temperatures, pressures, conversions, selectivities, activation energies, or other results;
* fields directly encode a specific PDF's conclusions, mechanistic judgments, or author claims;
* the schema uses specific PDF section names as its main structure instead of reusable scientific information categories;
* the schema can only apply to one paper, one specific reaction system, or an extremely narrow paper type.

However, do not make the schema too abstract. A good heterogeneous-catalysis schema should retain enough domain detail to support stable extraction of catalysts, reactions, conditions, performance, mechanisms, evidence, and reaction-engineering information.

### schema_operability

`schema_operability` evaluates whether the schema is readable, executable, and sufficient for stable extraction.

Check:

* whether sections and hierarchy are clear;
* whether leaf fields have clear semantics;
* whether field granularity is appropriate, neither too coarse nor too fragmented;
* whether field types are clear, such as string, number, array, object, or boolean;
* whether there are clear conventions for missing values / null / not reported / not applicable;
* whether the schema avoids duplicate fields, overlapping fields, or semantically conflicting fields;
* whether it avoids mixing multiple incompatible concepts into one field;
* whether it avoids relying only on large free-text fields without stable structured extraction targets;
* whether different annotators or different models could fill it with the same understanding.

Top-level labels, section names, or shell structure should not be treated as the main evidence of operability. The schema must contain clear, fillable, and verifiable leaf-level targets to be considered operational.

### downstream_comparability

`downstream_comparability` evaluates whether the schema supports cross-document tables, statistics, and comparative analysis.

A good schema should allow information from different papers to be extracted and compared in a relatively stable way. Fields should be sufficiently separated to avoid mixing multiple different facts into one text block.

Check:

* whether fields can be reused stably across papers;
* whether performance metrics distinguish conversion, selectivity, yield, rate, TOF, stability, and other quantities;
* whether numerical values can preserve units, conditions, normalization bases, and corresponding catalysts;
* whether reaction conditions can be aligned with corresponding performance results;
* whether catalyst composition, preparation, characterization, performance, and mechanistic information are suitable for cross-paper comparison;
* whether comparison baselines, control catalysts, reference conditions, and testing context can be clearly recorded;
* whether missing information can be represented stably without changing the field structure;
* whether the schema supports tabulation, statistical analysis, filtering, sorting, and manual review;
* whether it avoids burying comparison-critical information in unparseable long text.

If the schema has many fields but is difficult to convert into cross-paper tables or statistical analysis, lower `downstream_comparability`.

## Scoring bands

* **0-2**: unusable or unrelated schema; mostly generic metadata, shell structure, or unrelated to chemical/catalysis extraction.
* **3-4**: weak schema; contains a few relevant fields, but misses major information categories for general heterogeneous-catalysis extraction, has unclear semantics, is not operational, or is heavily tied to one paper.
* **5-6**: partially useful baseline; covers obvious catalyst, reaction, and performance fields but misses important mechanism, evidence, kinetics, transfer, deactivation, comparability, or safety dimensions, or has uneven structure.
* **7-8**: strong reusable schema; covers most important domain categories with clear, fillable, comparable fields and only limited omissions.
* **9-10**: near expert-level schema; comprehensive, source-agnostic, balanced in granularity, easy to extract from, and highly suitable for cross-paper analysis.

## Penalty rules

Use monotonic penalties rather than stacked hard caps. List all applied penalties explicitly in the `"penalties"` array.

First assign dimension scores, then compute the weighted base score. Then subtract all applicable monotonic penalties from the weighted base score. The final `overall_score` must be restricted to the 0 to 10 range and rounded to exactly 2 decimal places.

Penalties should be used to adjust for issues not already fully reflected in the dimension scores. Avoid excessive double-counting of the same defect. If a defect is already fully reflected in the relevant dimension score, do not heavily penalize it again; record it in `"weaknesses"` instead.

Each item in the `penalties` array should ideally include the penalty type, amount, and reason, for example:

```json id="arsxsi"
{
  "type": "missing_major_module_penalty",
  "amount": 1.0,
  "reason": "The schema lacks a clear optional-if-present module for deactivation and regeneration information."
}
```

### paper_specific_design_penalty

Subtract 1-3 points if schema fields encode specific catalysts, products, values, PDF section names, or paper conclusions.

Penalty severity depends on how strongly the schema is instance-bound:

* mild instance binding: subtract 1 point;
* multiple fields tied to specific paper content: subtract 2 points;
* schema is largely designed around a single paper's answers: subtract 3 points.

### generic_metadata_penalty

Subtract 2-4 points if the schema is dominated by publication metadata, background information, summary-style core findings, or generic conclusions rather than catalysis extraction fields.

Apply a larger penalty if the schema only has generic fields such as title, authors, summary, or main findings and lacks substantive catalyst, reaction, condition, performance, mechanism, or engineering fields.

### missing_major_module_penalty

Subtract about 1 point for each major and common module missing from general heterogeneous-catalysis extraction.

Do not mechanically treat all domain modules as required. For modules such as detailed mechanisms, mass/heat transfer, deactivation/regeneration, and scale-up/safety, which are not discussed in every paper, the schema should at least provide optional-if-present capacity. If there is no place to capture them at all, apply a moderate penalty.

### fragmentation_penalty

Subtract 1-2 points if related facts are split into non-comparable leaf fields or mixed into vague long text blobs.

Examples:

* values and units are not clearly connected;
* performance results are not linked to the corresponding catalyst or condition;
* mechanisms, evidence, and conclusions are mixed into one free-text field;
* multiple different concepts are packed into one field, making downstream parsing difficult.

### unclear_missing_value_penalty

Subtract 0.5-1.5 points if the schema does not clearly define how to handle missing, unknown, not reported, and not applicable values.

### duplication_overlap_penalty

Subtract 1-2 points if the schema contains many duplicate fields, semantically overlapping fields, or conflicting fields.

### truncation_uncertainty_penalty

Subtract 0-1 point if the truncation status indicates that the schema was truncated and the visible part is insufficient for confident judgment.

If the schema was truncated but the visible part is already sufficient to judge its core design quality, apply only a minor penalty or no penalty. Do not infer hidden strengths or weaknesses in the truncated part.

## Strict low-score cases

Use strict low scores, rather than mild penalties, only in the following cases:

* `schema.json` is invalid or unparseable;
* `schema.json` is empty;
* the schema is unrelated to chemical, catalysis, or reaction-engineering extraction;
* the schema is fundamentally unusable as an information extraction outline;
* the schema has only labels or shell structure without fillable leaf-level targets.

These cases should receive a score from 0 to 3 depending on severity, and should be explicitly recorded in `"critical_errors"`.

## Critical error logging

Use `critical_errors` to record severe schema design problems, including but not limited to:

* `invalid_or_unparseable_schema`: the schema is invalid or unparseable;
* `empty_schema`: the schema is empty or nearly empty;
* `unrelated_to_catalysis_extraction`: the schema is unrelated to chemical / catalysis / reaction-engineering extraction;
* `paper_answer_encoded_as_schema`: the schema directly encodes a specific paper's answers, conclusions, values, or catalyst instances;
* `no_leaf_level_targets`: the schema has only section labels or shell structure without clear fillable leaf-level extraction targets;
* `unusable_for_downstream_extraction`: the schema cannot support stable extraction or downstream analysis.

## overall_score calculation

Scoring order:

1. Assign the four dimension scores based on `SCHEMA JSON`.
2. Compute the weighted base score:

   * `domain_task_coverage`: 40%
   * `abstraction_generalizability`: 20%
   * `schema_operability`: 25%
   * `downstream_comparability`: 15%
3. Apply all explicitly listed monotonic penalties.
4. Clamp the result to the 0 to 10 range.
5. Round the final `overall_score` to exactly 2 decimal places.

Do not use runtime dynamic-judge verdicts or PASS counts. Judge only whether `schema.json` itself is suitable as a general heterogeneous-catalysis literature extraction outline.

Avoid score inflation: do not give 8+ unless the schema is genuinely reusable for heterogeneous-catalysis literature extraction and suitable for cross-paper comparative analysis.

If the schema was truncated, structurally incomplete, or insufficiently visible, lower confidence and affected scores instead of guessing hidden content.

Use 5 as the center for partially useful but limited schemas, not 7.
"""


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate extraction quality, outline quality, and prompt sensitivity.")
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--input-root", default="./result_compare")
    parser.add_argument("--output-prefix", default="design_dimensions")
    parser.add_argument(
        "--variant-set",
        choices=["selected", "all-branches", "primary-branches"],
        default="selected",
    )
    parser.add_argument(
        "--extraction-prefix",
        default="unified_primary_branches_sourcecomplete_352010",
        help="Existing extraction-quality judge prefix to reuse for prompt-sensitivity summaries.",
    )
    parser.add_argument("--max-schema-chars", type=int, default=50000)
    parser.add_argument("--skip-missing", action="store_true")
    parser.add_argument("--cache-only", action="store_true", help="Do not call the LLM; rebuild CSV/summary from existing files.")
    parser.add_argument("--no-outline-judge", action="store_true", help="Skip outline-quality LLM judging.")
    proxy_group = parser.add_mutually_exclusive_group()
    proxy_group.add_argument("--use-env-proxy", dest="use_env_proxy", action="store_true", default=None, help="Honor HTTP_PROXY/HTTPS_PROXY from the environment, overriding evaluation.use_env_proxy.")
    proxy_group.add_argument("--no-env-proxy", dest="use_env_proxy", action="store_false", help="Bypass HTTP_PROXY/HTTPS_PROXY, overriding evaluation.use_env_proxy.")
    parser.add_argument("--max-workers", type=int, default=4, help="Max parallel outline judge calls. Default 4. Set 1 for serial.")
    args = parser.parse_args()

    evaluator_settings = _evaluation_settings(args.config)
    if args.use_env_proxy is None:
        args.use_env_proxy = evaluator_settings["use_env_proxy"]
    _log(
        f"use_env_proxy={str(args.use_env_proxy).lower()} "
        f"({'honoring HTTP_PROXY/HTTPS_PROXY' if args.use_env_proxy else 'bypassing HTTP_PROXY/HTTPS_PROXY'})"
    )

    variants = _select_variants(args.variant_set)
    root = Path(args.input_root)
    input_roots = _discover_input_roots(root)

    if not args.no_outline_judge:
        _run_outline_quality(args, input_roots, variants)

    extraction_rows = _collect_extraction_score_rows(input_roots, args.extraction_prefix)
    schema_rows = _collect_schema_structure_rows(input_roots, variants, skip_missing=args.skip_missing)
    sensitivity_rows = _prompt_sensitivity_rows(extraction_rows, schema_rows)
    outline_rows = _collect_outline_rows(input_roots, args.output_prefix)

    sensitivity_csv = root / f"{args.output_prefix}_prompt_sensitivity.csv"
    _write_dynamic_csv(sensitivity_csv, sensitivity_rows)
    gap_csv = root / f"{args.output_prefix}_outline_extraction_gap.csv"
    gap_rows = _outline_extraction_gap_rows(extraction_rows, outline_rows)
    _write_dynamic_csv(gap_csv, gap_rows)
    summary_path = root / f"{args.output_prefix}_summary.md"
    _write_summary(summary_path, input_roots, extraction_rows, sensitivity_rows, gap_rows, args)
    _log(f"outline-extraction gap csv: {gap_csv}")
    _log(f"prompt sensitivity csv: {sensitivity_csv}")
    _log(f"summary: {summary_path}")


def _run_outline_quality(args: argparse.Namespace, input_roots: list[Path], variants: dict[str, dict[str, str]]) -> None:
    config = load_paper_extract_config(args.config)
    llm = None if config.api.api_type == "openai" else LLMClient(config.api)

    for input_root in input_roots:
        output_jsonl = input_root / f"{args.output_prefix}_outline_quality.jsonl"
        output_csv = input_root / f"{args.output_prefix}_outline_quality.csv"

        existing = {row.get("variant") for row in _load_rows(output_jsonl)}
        rows = _load_rows(output_jsonl)
        if args.cache_only:
            _write_dynamic_csv(output_csv, rows)
            _log(f"rebuilt outline csv: {output_csv}")
            continue

        _log(f"\noutline-quality input-root: {input_root}")
        parse_error_warnings: list[str] = []
        _write_lock = threading.Lock()
        worker_count = max(1, int(args.max_workers))

        # Group variants by schema content hash so identical schemas are judged once.
        variant_to_hash: dict[str, str | None] = {}
        hash_to_first_variant: dict[str, str] = {}
        pending_unique: list[tuple[int, str, dict[str, str]]] = []
        for index, (variant, paths) in enumerate(variants.items(), start=1):
            if variant in existing:
                _log(f"[{index}/{len(variants)}] outline cached: {variant}")
                variant_to_hash[variant] = None
                continue
            try:
                schema_path = _resolve_schema_path(input_root, variant, paths["schema"])
                if not schema_path.exists():
                    raise FileNotFoundError(str(schema_path))
                schema_bytes = schema_path.read_bytes()
            except FileNotFoundError as exc:
                if args.skip_missing:
                    _log(f"[{index}/{len(variants)}] outline missing, skipped: {variant} ({exc})")
                    variant_to_hash[variant] = None
                    continue
                raise
            schema_hash = hashlib.md5(schema_bytes).hexdigest()
            variant_to_hash[variant] = schema_hash
            if schema_hash not in hash_to_first_variant:
                hash_to_first_variant[schema_hash] = variant
                pending_unique.append((index, variant, paths))
                _log(f"[{index}/{len(variants)}] outline queued: {variant} (unique schema {schema_hash[:8]})")
            else:
                first_variant = hash_to_first_variant[schema_hash]
                _log(f"[{index}/{len(variants)}] outline dedup: {variant} → reuses {first_variant} (same schema {schema_hash[:8]})")

        def _judge_one(index: int, variant: str, paths: dict[str, str]) -> tuple[int, dict[str, Any] | None, str | None, dict[str, Any] | None]:
            try:
                payload = _build_outline_payload(
                    input_root,
                    variant,
                    paths,
                    max_schema_chars=args.max_schema_chars,
                )
            except FileNotFoundError as exc:
                if args.skip_missing:
                    return (index, None, str(exc), None)
                raise
            _log(f"[{index}/{len(variants)}] outline judging: {variant}")
            raw = _call_judge(config.api, llm, _build_outline_prompt(payload), use_env_proxy=args.use_env_proxy)
            feedback = extract_json_object(raw) or {"parse_error": True, "raw": raw}
            row = _normalize_outline_row(payload, feedback)
            return (index, payload, None, row)

        results: dict[int, tuple[int, dict[str, Any] | None, str | None, dict[str, Any] | None]] = {}
        with ThreadPoolExecutor(max_workers=worker_count) as executor:
            futures = {executor.submit(_judge_one, idx, var, paths): idx for idx, var, paths in pending_unique}
            for future in as_completed(futures):
                idx = futures[future]
                try:
                    results[idx] = future.result()
                except Exception as exc:
                    pending_entry = next(p for p in pending_unique if p[0] == idx)
                    variant_name = pending_entry[1]
                    results[idx] = (idx, None, f"{type(exc).__name__}: {exc}", None)
                    _log(f"[{idx}/{len(variants)}] outline FAILED: {variant_name} ({exc})")

        # Build a map from schema_hash → row for deduplication.
        hash_to_row: dict[str, dict[str, Any]] = {}
        for idx in sorted(results.keys()):
            index, payload, err, row = results[idx]
            variant_name = next(p[1] for p in pending_unique if p[0] == idx)
            if err is not None and row is None:
                _log(f"[{index}/{len(variants)}] outline missing, skipped: {variant_name} ({err})")
                continue
            if row is None:
                continue
            feedback = row.get("feedback", {})
            if isinstance(feedback, dict) and feedback.get("parse_error"):
                parse_error_warnings.append(f"  [{variant_name}] outline judge")
            schema_hash = variant_to_hash.get(variant_name)
            if schema_hash:
                hash_to_row[schema_hash] = row

        # Write rows for all variants (unique + deduped copies).
        with output_jsonl.open("a", encoding="utf-8") as handle:
            for index, (variant, paths) in enumerate(variants.items(), start=1):
                if variant in existing:
                    continue
                schema_hash = variant_to_hash.get(variant)
                if schema_hash is None:
                    continue  # skipped missing
                base_row = hash_to_row.get(schema_hash)
                if base_row is None:
                    continue  # judge failed for this hash
                if variant == base_row.get("variant"):
                    row = base_row
                else:
                    # Copy the row for this variant, updating variant name and schema_path.
                    row = dict(base_row)
                    row["variant"] = variant
                    schema_path = _resolve_schema_path(input_root, variant, paths["schema"])
                    row["schema_path"] = str(schema_path)
                    feedback = row.get("feedback")
                    if isinstance(feedback, dict):
                        feedback = dict(feedback)
                        feedback["variant"] = variant
                        row["feedback"] = feedback
                with _write_lock:
                    handle.write(json.dumps(row, ensure_ascii=False) + "\n")
                    handle.flush()
                    rows.append(row)

        _write_dynamic_csv(output_csv, rows)
        _log(f"outline feedback: {output_jsonl}")
        _log(f"outline csv: {output_csv}")
        if parse_error_warnings:
            print("\n" + "=" * 60, flush=True)
            print("WARNING: The following outline judge calls returned empty responses after all retries.", flush=True)
            print("These variants were scored as 0. Rerun the evaluation when the API is stable.", flush=True)
            print("=" * 60, flush=True)
            for warning in parse_error_warnings:
                print(warning, flush=True)
            print("=" * 60 + "\n", flush=True)


def _select_variants(variant_set: str) -> dict[str, dict[str, str]]:
    if variant_set == "all-branches":
        return ALL_BRANCH_VARIANTS
    if variant_set == "primary-branches":
        return PRIMARY_BRANCH_VARIANTS
    return DEFAULT_VARIANTS


def _discover_input_roots(input_root: Path) -> list[Path]:
    if input_root.is_dir():
        subdirs = sorted(
            child for child in input_root.iterdir()
            if child.is_dir() and any((child / name).exists() for name in VARIANT_DIR_NAMES)
        )
        if subdirs:
            return subdirs
    return [input_root]


def _read_goal(input_root: Path) -> str:
    candidates = [input_root / "run_summary.json", *sorted(input_root.glob("*/run_summary.json"))]
    for path in candidates:
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        goal = data.get("goal") or data.get("task_goal") or data.get("user_goal")
        if goal:
            return str(goal)
    return ""


def _build_outline_payload(
    input_root: Path,
    variant: str,
    paths: dict[str, str],
    *,
    max_schema_chars: int,
) -> dict[str, Any]:
    schema_path = _resolve_schema_path(input_root, variant, paths["schema"])
    schema_text, schema_stats = _read_text_with_stats(schema_path, max_schema_chars)
    return {
        "variant": variant,
        "schema_path": str(schema_path),
        "schema_stats": schema_stats,
        "schema": schema_text,
    }


def _resolve_schema_path(input_root: Path, variant: str, configured_path: str) -> Path:
    """Resolve schema.json path from the configured variant path.

    The configured path is used verbatim (no guessing of other final/best
    checkpoints). Currently plan_evo always writes to
    ``<variant>/plan_evo/{final,best}/schema.json``; if the configured path is
    missing, the caller surfaces a hard error rather than stripping path
    segments to guess a checkpoint.
    """
    return input_root / configured_path


def _build_outline_prompt(payload: dict[str, Any]) -> str:
    return (
        f"{OUTLINE_RUBRIC}\n\n"
        f"VARIANT:\n{payload.get('variant', '')}\n\n"
        "TRUNCATION:\n"
        f"schema={payload.get('schema_stats', {})}\n\n"
        f"SCHEMA JSON:\n{payload.get('schema', '')}\n\n"
        "Return ONLY the required JSON object."
    )


def _normalize_outline_row(payload: dict[str, Any], feedback: dict[str, Any]) -> dict[str, Any]:
    scores = feedback.get("dimension_scores") if isinstance(feedback.get("dimension_scores"), dict) else {}
    weighted = _outline_weighted_score(scores)
    try:
        overall = _score(feedback.get("overall_score", weighted))
    except (TypeError, ValueError):
        overall = weighted
    return {
        "variant": payload.get("variant", ""),
        "overall_score": overall,
        "computed_score": weighted,
        "domain_task_coverage": _score_or_blank(scores.get("domain_task_coverage")),
        "abstraction_generalizability": _score_or_blank(scores.get("abstraction_generalizability")),
        "schema_operability": _score_or_blank(scores.get("schema_operability")),
        "downstream_comparability": _score_or_blank(scores.get("downstream_comparability")),
        "schema_truncated": payload.get("schema_stats", {}).get("truncated"),
        "schema_path": payload.get("schema_path", ""),
        "feedback": feedback,
    }


def _outline_weighted_score(scores: dict[str, Any]) -> float:
    return round(
        _score(scores.get("domain_task_coverage", 0)) * 0.40
        + _score(scores.get("abstraction_generalizability", 0)) * 0.20
        + _score(scores.get("schema_operability", 0)) * 0.25
        + _score(scores.get("downstream_comparability", 0)) * 0.15,
        3,
    )


def _resolve_extraction_results_csv(input_root: Path, extraction_prefix: str) -> Path | None:
    """Resolve rubric1 results CSV for evaluate_selected_outputs layouts."""
    candidates = [
        input_root / f"{extraction_prefix}_judge" / "rubric1" / "results.csv",
        input_root / extraction_prefix / "rubric1" / "results.csv",
        input_root / f"{extraction_prefix}.csv",
    ]
    for candidate in candidates:
        if candidate.exists():
            return candidate
    return None


def _collect_extraction_score_rows(input_roots: list[Path], extraction_prefix: str) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for input_root in input_roots:
        csv_path = _resolve_extraction_results_csv(input_root, extraction_prefix)
        if csv_path is None:
            continue
        with csv_path.open("r", encoding="utf-8-sig", newline="") as handle:
            for row in csv.DictReader(handle):
                row = dict(row)
                row["prompt_group"] = input_root.name
                row["source_csv"] = str(csv_path)
                rows.append(row)
    return rows


def _collect_schema_structure_rows(
    input_roots: list[Path],
    variants: dict[str, dict[str, str]],
    *,
    skip_missing: bool,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for input_root in input_roots:
        for variant, paths in variants.items():
            schema_path = _resolve_schema_path(input_root, variant, paths["schema"])
            if not schema_path.exists():
                if skip_missing:
                    continue
                rows.append({"prompt_group": input_root.name, "variant": variant, "schema_missing": True})
                continue
            try:
                schema = json.loads(schema_path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                rows.append({"prompt_group": input_root.name, "variant": variant, "schema_parse_error": True})
                continue
            signature = _schema_signature(schema)
            rows.append(
                {
                    "prompt_group": input_root.name,
                    "variant": variant,
                    "schema_path": str(schema_path),
                    "top_level_sections": "|".join(signature["top_level_sections"]),
                    "top_level_count": len(signature["top_level_sections"]),
                    "schema_field_count": len(signature["fields"]),
                    "schema_signature": signature["fields"],
                }
            )
    return rows


def _schema_signature(schema: Any) -> dict[str, Any]:
    fields: set[str] = set()
    top_level: list[str] = []

    def walk(node: Any, prefix: str) -> None:
        if not isinstance(node, dict):
            return
        properties = node.get("properties")
        if isinstance(properties, dict):
            for name, child in properties.items():
                path = f"{prefix}.{name}" if prefix else str(name)
                fields.add(path)
                walk(child, path)
        items = node.get("items")
        if isinstance(items, dict):
            walk(items, f"{prefix}[]")

    if isinstance(schema, dict):
        for section_name, section_data in schema.items():
            section = str(section_name)
            top_level.append(section)
            if isinstance(section_data, dict):
                before = len(fields)
                walk(section_data, section)
                if len(fields) == before and "properties" not in section_data:
                    fields.add(section)
            else:
                fields.add(section)
    return {"fields": sorted(fields), "top_level_sections": sorted(top_level)}


def _prompt_sensitivity_rows(score_rows: list[dict[str, Any]], schema_rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    variants = sorted({str(row.get("variant", "")) for row in score_rows + schema_rows if row.get("variant")})
    schema_by_variant: dict[str, list[dict[str, Any]]] = {}
    for row in schema_rows:
        schema_by_variant.setdefault(str(row.get("variant", "")), []).append(row)

    rows: list[dict[str, Any]] = []
    for variant in variants:
        scores = [
            (str(row.get("prompt_group", "")), _score(row.get("overall_score")))
            for row in score_rows
            if row.get("variant") == variant and _is_number(row.get("overall_score"))
        ]
        schema_group_rows = schema_by_variant.get(variant, [])
        schema_field_counts = [
            float(row.get("schema_field_count", 0))
            for row in schema_group_rows
            if _is_number(row.get("schema_field_count"))
        ]
        jaccard = _average_pairwise_jaccard(
            [set(row.get("schema_signature", [])) for row in schema_group_rows if isinstance(row.get("schema_signature"), list)]
        )
        score_values = [score for _, score in scores]
        best = max(scores, key=lambda item: item[1]) if scores else ("", "")
        worst = min(scores, key=lambda item: item[1]) if scores else ("", "")
        rows.append(
            {
                "variant": variant,
                "score_count": len(score_values),
                "overall_mean": _round_or_blank(_mean(score_values)),
                "overall_stddev": _round_or_blank(_pstdev(score_values)),
                "overall_min": _round_or_blank(min(score_values) if score_values else None),
                "overall_max": _round_or_blank(max(score_values) if score_values else None),
                "overall_range": _round_or_blank((max(score_values) - min(score_values)) if score_values else None),
                "best_prompt_group": best[0],
                "worst_prompt_group": worst[0],
                "schema_group_count": len(schema_group_rows),
                "schema_field_count_mean": _round_or_blank(_mean(schema_field_counts)),
                "schema_field_count_range": _round_or_blank((max(schema_field_counts) - min(schema_field_counts)) if schema_field_counts else None),
                "schema_signature_jaccard_mean": _round_or_blank(jaccard),
            }
        )
    return rows


def _average_pairwise_jaccard(sets: list[set[str]]) -> float | None:
    values: list[float] = []
    for i, left in enumerate(sets):
        for right in sets[i + 1:]:
            union = left | right
            if not union:
                continue
            values.append(len(left & right) / len(union))
    return _mean(values)


def _collect_outline_rows(input_roots: list[Path], output_prefix: str) -> list[dict[str, Any]]:
    """Load outline-quality rows keyed by (prompt_group, variant)."""
    rows: list[dict[str, Any]] = []
    for input_root in input_roots:
        jsonl = input_root / f"{output_prefix}_outline_quality.jsonl"
        if not jsonl.exists():
            continue
        for row in _load_rows(jsonl):
            if not isinstance(row, dict):
                continue
            row = dict(row)
            row["prompt_group"] = input_root.name
            rows.append(row)
    return rows


def _outline_extraction_gap_rows(
    extraction_rows: list[dict[str, Any]],
    outline_rows: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Compute gap = extraction_overall - outline_overall per (group, variant).

    A positive gap means the schema was under-judged but extraction succeeded
    (the extraction prompt compensated for schema weaknesses).  A negative gap
    means the schema design was good but extraction failed to capitalize on it
    (bottleneck is in extraction execution, not schema design).
    """
    outline_by_key: dict[tuple[str, str], float] = {}
    for row in outline_rows:
        key = (str(row.get("prompt_group", "")), str(row.get("variant", "")))
        if _is_number(row.get("overall_score")):
            outline_by_key[key] = _score(row.get("overall_score"))
    rows: list[dict[str, Any]] = []
    for row in extraction_rows:
        key = (str(row.get("prompt_group", "")), str(row.get("variant", "")))
        extraction_score = _score(row.get("overall_score")) if _is_number(row.get("overall_score")) else None
        outline_score = outline_by_key.get(key)
        if extraction_score is None or outline_score is None:
            continue
        rows.append({
            "prompt_group": key[0],
            "variant": key[1],
            "extraction_overall": round(extraction_score, 3),
            "outline_overall": round(outline_score, 3),
            "gap": round(extraction_score - outline_score, 3),
            "interpretation": _gap_interpretation(extraction_score - outline_score),
        })
    rows.sort(key=lambda r: (r.get("prompt_group", ""), -(r.get("gap") or 0)))
    return rows


def _gap_interpretation(gap: float) -> str:
    if gap >= 1.0:
        return "schema_underestimated_extraction_strong"
    if gap >= 0.3:
        return "prompt_compensates_schema"
    if gap <= -1.0:
        return "schema_overestimated_extraction_weak"
    if gap <= -0.3:
        return "bottleneck_in_extraction"
    return "balanced"


def _write_summary(
    path: Path,
    input_roots: list[Path],
    extraction_rows: list[dict[str, Any]],
    sensitivity_rows: list[dict[str, Any]],
    gap_rows: list[dict[str, Any]],
    args: argparse.Namespace,
) -> None:
    extraction_count = len(extraction_rows)
    best_stable = sorted(
        [row for row in sensitivity_rows if _is_number(row.get("overall_mean"))],
        key=lambda row: (float(row.get("overall_mean", 0)), -float(row.get("overall_range", 999))),
        reverse=True,
    )[:5]
    lines = [
        "# Three-Dimension Evaluation Summary",
        "",
        "## Scope",
        f"- Input roots: {', '.join(str(root) for root in input_roots)}",
        f"- Variant set: {args.variant_set}",
        f"- Reused extraction-quality prefix: `{args.extraction_prefix}`",
        "",
        "## Dimensions",
        "- Extraction quality: source-complete extraction judge from existing unified CSV/JSONL.",
        "- Outline quality: external judge over `schema.json` only.",
        "- Prompt sensitivity: score variance/range and schema-structure stability across prompt groups.",
        "",
        "## Prompt Sensitivity Highlights",
        f"- Extraction rows found: {extraction_count}",
        "",
        "| variant | mean | stddev | range | best group | worst group | schema jaccard |",
        "| --- | ---: | ---: | ---: | --- | --- | ---: |",
    ]
    for row in best_stable:
        lines.append(
            "| {variant} | {overall_mean} | {overall_stddev} | {overall_range} | {best_prompt_group} | {worst_prompt_group} | {schema_signature_jaccard_mean} |".format(**row)
        )

    if gap_rows:
        lines.extend([
            "",
            "## Outline-Extraction Gap (extraction_overall - outline_overall)",
            "",
            "Positive gap = schema under-judged but extraction succeeded (prompt compensates schema).",
            "Negative gap = schema design good but extraction did not capitalize on it (bottleneck in extraction execution).",
            "",
            "| prompt_group | variant | extraction | outline | gap | interpretation |",
            "| --- | --- | ---: | ---: | ---: | --- |",
        ])
        for row in gap_rows:
            lines.append(
                f"| {row.get('prompt_group', '')} | {row.get('variant', '')} | "
                f"{row.get('extraction_overall', '')} | {row.get('outline_overall', '')} | "
                f"{row.get('gap', '')} | {row.get('interpretation', '')} |"
            )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _write_dynamic_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames: list[str] = []
    for row in rows:
        for key in row:
            if key == "feedback" or key == "schema_signature":
                continue
            if key not in fieldnames:
                fieldnames.append(key)
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: row.get(key) for key in fieldnames})


def _score(value: Any) -> float:
    return max(0.0, min(10.0, float(value)))


def _score_or_blank(value: Any) -> float | str:
    if not _is_number(value):
        return ""
    return _score(value)


def _is_number(value: Any) -> bool:
    try:
        float(value)
        return True
    except (TypeError, ValueError):
        return False


def _mean(values: list[float]) -> float | None:
    if not values:
        return None
    return sum(values) / len(values)


def _pstdev(values: list[float]) -> float | None:
    if not values:
        return None
    mean = sum(values) / len(values)
    return math.sqrt(sum((value - mean) ** 2 for value in values) / len(values))


def _round_or_blank(value: float | None) -> float | str:
    if value is None:
        return ""
    return round(value, 3)


if __name__ == "__main__":
    main()
