"""第二阶段：extract + review。

当前实现提供不开启优化的单次抽取，以及开启优化时的多轮
“抽取/审核 -> judge -> TextGrad backward/step 更新 prompt”循环。
它复用旧工程 extract/review 的阶段划分，但不直接沿用旧固定长提示词。
"""

from __future__ import annotations

import hashlib
import json
import re
import shutil
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

from .assets import call_with_supported_kwargs, generate_stage_assets_with_retry, generate_text, validate_seed_assets
from .dynamic_judge_supplements import (
    count_rubric_dimensions,
    find_duplicate_supplement,
    render_effective_judge_rubric,
    sha256_of,
    update_dynamic_judge_supplements,
)
from .logging_utils import print_event
from .pdf_text import read_document_text
from .prompts import ASSET_GENERATOR_SYSTEM_MINIMAL, EXTRACT_REVIEW_ASSET_USER_MINIMAL
from .intent_compiler import recompile_intent_goal
from .plan_evo_optimizer import _persist_recompiled_intent
from .schema import normalize_schema
from .textgrad_adapter import optimize_prompt_bundle_with_textgrad
from .json_utils import _aggregate_batch_scores, _coerce_score, _lower_half_doc_indices, _parse_score


_EVALUATION_LOG_LOCK = threading.Lock()
RESUME_STATE_FILENAME = "resume_state.json"


def _per_thread_llm(stage_llm: Any) -> Any:
    """Return a per-thread LLMClient clone to avoid sharing SDK state across threads.

    When stage_llm has a config, clone it so each thread has its own lazy-init
    client.  If the stage_llm is already a per-thread instance (e.g. from an
    llm_factory), return it as-is.
    """
    config = getattr(stage_llm, "config", None)
    if config is None:
        return stage_llm
    from .llm import LLMClient as _LLMClient
    usage_tracker = getattr(stage_llm, "usage_tracker", None)
    return _LLMClient(config, usage_tracker=usage_tracker)

# Judge strictness clause (mirrors plan_evo_optimizer._JUDGE_STRICTNESS_CLAUSE).
# Kept as its own constant to avoid cross-module coupling — same text so
# the judge behaviour is identical across stages.
_JUDGE_STRICTNESS_CLAUSE = (
    "\n\nJUDGE STRICTNESS:\n"
    "Use the full 0-10 range and judge strictly. "
    "Reserve high scores for artifacts without major omissions, unsupported claims, or usability defects. "
    "Distinguish artifacts of different quality."
)

# Batch-loss backward artifact mode. The per-document judge still uses the
# user-configured ``textgrad_artifact_mode`` (so it sees the full extraction
# and produces high-quality feedback), but the artifact embedded in each
# per-document backward card is forced to ``compact_full``: each per-doc loss
# is backpropagated through its own ``combined_i``, and N copies of a
# ``full_section`` artifact (~280K each) can blow the backward engine's context
# window. ``compact_full`` keeps the structured section data the gradient needs
# (failure patterns, missing fields, section verdicts) while bounding per-doc
# size to ~20-40K. See textgrad_adapter._BACKWARD_ARTIFACT_ITEM_MAX_CHARS for
# the matching per-item cap on the card itself.
_BACKWARD_ARTIFACT_MODE = "compact_full"

# TextGrad optimization is non-monotonic. A step whose judge score drops by at
# least this much below the best score seen so far is treated as a crash (the
# optimizer mangled the prompts): the step is flagged and final selection rolls
# back to the latest non-crashed step. A 2-point drop catches sustained prompt
# drift while still allowing normal TextGrad noise.
_SCORE_CRASH_DROP_THRESHOLD = 2.0

# Intent recompile trigger: only sustained low scores feed judge feedback back
# to refine the compiled extraction_execution_goal (== goal_context).  This
# avoids treating a single noisy judge/sample step as an intent compiler error.
_INTENT_RECOMPILE_THRESHOLD = 5.0
_INTENT_RECOMPILE_STREAK = 2

# Frozen anchor contexts for dynamic judge supplements.
_EXTRACT_REVIEW_WORKFLOW_ROLE = (
    "extract_review evaluates whether extraction results faithfully fill "
    "the runtime schema produced by plan_evo using source-supported evidence. "
    "It should not redesign the schema."
)

_TEXTGRAD_SCHEMA_CONTRACT_CONSTRAINT = (
    "Do not redesign, replace, or hard-code the runtime schema. "
    "Prompt revisions may only improve how extract_review fills the provided schema."
)
_TEXTGRAD_RULE_REPLACEMENT_CONSTRAINT = (
    "If a new rule functionally overlaps with an existing rule, replace the existing rule instead of appending another one."
)
_TEXTGRAD_DELTA_UPDATE_CONSTRAINT = (
    "Revise prompts as deltas from the current prompts; avoid unrelated full rewrites."
)
_TEXTGRAD_STRATEGY_PATCH_CONSTRAINT = (
    "Only update the [Strategy patch] block in each prompt; keep at most three strategy rules per prompt."
)
_TEXTGRAD_STRATEGY_PATCH_GOAL_CONSTRAINT = (
    "Strategy patch rules must not contradict the extraction goal: {goal}."
)
_TEXTGRAD_CONSTRAINTS = [
    _TEXTGRAD_SCHEMA_CONTRACT_CONSTRAINT,
    _TEXTGRAD_RULE_REPLACEMENT_CONSTRAINT,
    _TEXTGRAD_DELTA_UPDATE_CONSTRAINT,
    _TEXTGRAD_STRATEGY_PATCH_CONSTRAINT,
]
_STRATEGY_PATCH_HEADER = "[Strategy patch]"
_STRATEGY_PATCH_PLACEHOLDER = "- No additional strategy rules."
_MAX_STRATEGY_PATCH_RULES = 3


def _substage_llm(substage_llms: dict[str, Any] | None, name: str, default_llm: Any) -> Any:
    """Return the LLM configured for a substage, falling back to the stage LLM."""
    return (substage_llms or {}).get(name, default_llm)


def _split_strategy_patch(prompt: str) -> tuple[str, list[str]]:
    text = str(prompt or "").strip()
    if _STRATEGY_PATCH_HEADER not in text:
        return text, []
    body, patch = text.split(_STRATEGY_PATCH_HEADER, 1)
    rules = []
    for line in patch.splitlines():
        stripped = line.strip()
        if not stripped or stripped == _STRATEGY_PATCH_HEADER:
            continue
        if stripped.startswith(("-", "*")):
            stripped = "- " + stripped[1:].strip()
        else:
            stripped = "- " + stripped
        if stripped not in rules and stripped != "-":
            rules.append(stripped)
    return body.strip(), rules[:_MAX_STRATEGY_PATCH_RULES]


def _format_strategy_patch_prompt(body: str, rules: list[str]) -> str:
    patch_rules = rules[:_MAX_STRATEGY_PATCH_RULES] or [_STRATEGY_PATCH_PLACEHOLDER]
    return f"{str(body or '').strip()}\n\n{_STRATEGY_PATCH_HEADER}\n" + "\n".join(patch_rules)


def _ensure_strategy_patch_blocks(prompts: dict[str, Any]) -> dict[str, str]:
    normalized = _normalize_extract_review_prompts(prompts)
    return {
        key: _format_strategy_patch_prompt(*_split_strategy_patch(value))
        for key, value in normalized.items()
    }


def _apply_strategy_patch_updates(base_prompts: dict[str, Any], proposed_prompts: dict[str, Any]) -> dict[str, str]:
    base = _ensure_strategy_patch_blocks(base_prompts)
    proposed = _normalize_extract_review_prompts(proposed_prompts)
    merged: dict[str, str] = {}
    for key, base_prompt in base.items():
        base_body, base_rules = _split_strategy_patch(base_prompt)
        _proposed_body, proposed_rules = _split_strategy_patch(proposed.get(key, ""))
        merged[key] = _format_strategy_patch_prompt(base_body, proposed_rules or base_rules)
    return merged


def _feedback_issue_terms(feedback: str) -> set[str]:
    terms: set[str] = set()
    text = str(feedback or "")
    try:
        parsed = json.loads(text)
    except json.JSONDecodeError:
        parsed = None
    values: list[Any] = []
    if isinstance(parsed, dict):
        for key in (
            "issues",
            "revision_advice",
            "error_hints",
            "missing_key_information",
            "domain_errors",
            "missing_domain_logic",
            "weaknesses",
            "critical_errors",
            "critical_domain_errors",
        ):
            value = parsed.get(key)
            if isinstance(value, list):
                values.extend(value)
            elif value:
                values.append(value)
    else:
        values.extend(re.split(r"[\n.;]+", text))
    for value in values:
        item = re.sub(r"\s+", " ", str(value).strip().lower())
        item = item.strip(" -:;,.")
        if 8 <= len(item) <= 220:
            terms.add(item)
    return terms


def _filter_cross_document_feedbacks(feedbacks: list[str]) -> list[str]:
    if len(feedbacks) <= 1:
        return feedbacks
    threshold = (len(feedbacks) + 1) // 2
    term_counts: dict[str, int] = {}
    for feedback in feedbacks:
        for term in _feedback_issue_terms(feedback):
            term_counts[term] = term_counts.get(term, 0) + 1
    recurrent = [term for term, count in sorted(term_counts.items()) if count >= threshold]
    if not recurrent:
        message = (
            "No cross-document recurrent issue reached the update threshold. "
            "Preserve current prompts and avoid prompt rewrites."
        )
    else:
        message = (
            "Cross-document recurrent feedback only. Update the Strategy patch blocks for these repeated issues:\n"
            + "\n".join(f"- {term}" for term in recurrent[:8])
        )
    return [message for _ in feedbacks]


def _consolidate_active_supplements(
    active_supplements: list[dict[str, Any]],
    *,
    step_index: int,
    dedup_threshold: float,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    """Collapse overlapping extract_review judge supplements without another LLM call."""
    consolidated: list[dict[str, Any]] = []
    archived: list[dict[str, Any]] = []
    details: list[dict[str, Any]] = []

    for item in active_supplements:
        current = dict(item)
        duplicate = find_duplicate_supplement(
            current,
            consolidated,
            None,
            threshold=dedup_threshold,
            ambiguous_lower=dedup_threshold,
        )
        if duplicate is None:
            consolidated.append(current)
            continue

        duplicate["last_triggered_step"] = max(
            int(duplicate.get("last_triggered_step") or 0),
            int(current.get("last_triggered_step") or step_index),
        )
        duplicate["trigger_count"] = int(duplicate.get("trigger_count") or 0) + int(current.get("trigger_count") or 0)
        merged_from = list(duplicate.get("merged_from") or [])
        merged_from.append(
            {
                "id": current.get("id", ""),
                "criterion": current.get("criterion", ""),
                "rationale": current.get("rationale", ""),
                "merged_at_step": step_index,
                "merge_method": "extract_review_consolidation",
            }
        )
        duplicate["merged_from"] = merged_from

        archived_item = dict(current)
        archived_item["status"] = "archived"
        archived_item["archived_at_step"] = step_index
        archived_item["archive_reason"] = "consolidated_duplicate"
        archived.append(archived_item)
        details.append({"kept": duplicate.get("id", ""), "archived": current.get("id", "")})

    return (
        consolidated,
        archived,
        {
            "consolidated_count": len(archived),
            "consolidated_details": details,
        },
    )




def _resume_completed_matches_iterations(resume_state: Any, steps_len: int, requested_iterations: int) -> bool:
    """Return True only when a completed resume_state matches this run.

    A completed state from a shorter run must not suppress rejudge/selection when
    the user increases iterations for a follow-up run.
    """
    if not isinstance(resume_state, dict) or not resume_state.get("completed"):
        return False
    try:
        recorded_iterations = int(resume_state.get("iterations"))
        requested = int(requested_iterations)
    except (TypeError, ValueError):
        return False
    return recorded_iterations == requested and int(steps_len) >= requested


def run_extract_review_without_textgrad(
    goal: str,
    llm: Any,
    output_dir: Path,
    schema: dict[str, Any],
    target_files: list[Path] | None = None,
    review_max_retries: int = 1,
    output_language: str = "auto",
    max_workers: int = 1,
    section_max_workers: int = 1,
    use_pdf_upload: bool = False,
    pdf_text_min_chars: int = 80,
    pdf_ocr_enabled: bool = False,
    llm_factory: Any | None = None,
    stage_subdir: str = "extract_review",
    substage_llms: dict[str, Any] | None = None,
    skip_completed_documents: bool = False,
    seed_assets: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """不启用 TextGrad，生成资产并对目标文件执行一次抽取/审核。"""
    target_files = _require_files(target_files or [], "target_files")
    stage_dir = output_dir / stage_subdir
    stage_dir.mkdir(parents=True, exist_ok=True)

    assets = dict(seed_assets) if seed_assets else _generate_extract_review_assets(
        goal,
        _substage_llm(substage_llms, "asset_generation", llm),
        output_language=output_language,
    )
    validate_seed_assets(assets, "extract_review")
    assets = _normalize_extract_review_assets(assets, schema)
    assets["initial_prompts"] = _normalize_extract_review_prompts(assets["initial_prompts"])

    _write_json(stage_dir / "assets.json", assets)
    _write_json(stage_dir / "schema.input.json", schema)
    print_event(f"extract_review assets generated: {stage_dir / 'assets.json'}", module="paper_extract_agent.extract_review")

    documents = _run_document_batch(
        goal,
        llm,
        stage_dir,
        "target_documents",
        schema,
        assets,
        target_files,
        review_max_retries=review_max_retries,
        max_workers=max_workers,
        section_max_workers=section_max_workers,
        use_pdf_upload=use_pdf_upload,
        pdf_text_min_chars=pdf_text_min_chars,
        pdf_ocr_enabled=pdf_ocr_enabled,
        llm_factory=llm_factory,
        substage_llms=substage_llms,
        skip_completed_documents=skip_completed_documents,
    )

    return {
        "assets": assets,
        "schema": schema,
        "documents": documents,
        "mode": "no_textgrad",
        "output_dir": str(stage_dir),
    }


def run_standalone_review(
    goal: str,
    llm: Any,
    output_dir: Path,
    schema: dict[str, Any],
    extraction_file: Path,
    source_file: Path | None = None,
    review_max_retries: int = 1,
    pdf_text_min_chars: int = 80,
    pdf_ocr_enabled: bool = False,
    substage_llms: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """只运行 review：读取已有抽取 JSON，逐 section 复核并保存评价日志。"""
    if not extraction_file.exists():
        raise ValueError(f"extraction_file does not exist: {extraction_file}")
    stage_dir = output_dir / "standalone_review"
    stage_dir.mkdir(parents=True, exist_ok=True)
    assets = _generate_extract_review_assets(goal, _substage_llm(substage_llms, "asset_generation", llm))
    raw_extraction = json.loads(extraction_file.read_text(encoding="utf-8"))
    if not isinstance(raw_extraction, dict):
        raise ValueError("extraction_file must contain a JSON object")
    text_result = (
        read_document_text(source_file, min_chars=pdf_text_min_chars, ocr_enabled=pdf_ocr_enabled)
        if source_file and source_file.exists()
        else None
    )
    document_text = text_result.text if text_result else ""
    doc_name = source_file.name if source_file else extraction_file.stem
    doc_dir = stage_dir / "documents" / _safe_name(Path(doc_name).stem)
    doc_dir.mkdir(parents=True, exist_ok=True)
    reviewed_extraction: dict[str, Any] = {}
    evaluation_log = {
        "source_file": str(source_file or extraction_file),
        "source_sha256": hashlib.sha256(source_file.read_bytes()).hexdigest() if source_file and source_file.is_file() else "",
        "input_extraction_file": str(extraction_file),
        "file_id": "",
        "document_text_quality": text_result.quality if text_result else {},
        "document_text_warnings": text_result.warnings if text_result else [],
        "ocr_attempted": text_result.ocr_attempted if text_result else False,
        "ocr_used": text_result.ocr_used if text_result else False,
        "sections": {},
    }
    prompts = dict(assets["initial_prompts"])
    for section_name, section_schema in schema.items():
        value = raw_extraction.get(section_name, {})
        section_result = _review_existing_section(
            _substage_llm(substage_llms, "review", llm),
            doc_dir,
            section_name,
            section_schema,
            value,
            document_text,
            prompts,
            review_max_retries=0,
        )
        if section_result["evaluation"].get("final_verdict") == "MAJOR_ERROR":
            prior_attempts = section_result["evaluation"].get("attempts", [])
            prior_review = prior_attempts[-1] if prior_attempts else {}
            reextract_result = _extract_review_section(
                goal,
                llm,
                doc_dir,
                section_name,
                section_schema,
                document_text,
                prompts,
                review_max_retries=review_max_retries,
                file_id="",
                substage_llms=substage_llms,
                initial_retry_hint=_build_retry_hint(prior_review),
            )
            section_result = {
                "value": reextract_result["value"],
                "evaluation": {
                    "final_verdict": reextract_result["evaluation"].get("final_verdict", "UNKNOWN"),
                    "attempts": section_result["evaluation"].get("attempts", [])
                    + reextract_result["evaluation"].get("attempts", []),
                    "existing_review": section_result["evaluation"],
                    "reextracted": True,
                },
            }
        reviewed_extraction[section_name] = section_result["value"]
        evaluation_log["sections"][section_name] = section_result["evaluation"]
    _write_json(stage_dir / "assets.json", assets)
    _write_json(stage_dir / "schema.input.json", schema)
    _write_json(doc_dir / "reviewed_extraction.json", reviewed_extraction)
    _write_json(doc_dir / "evaluation_log.json", evaluation_log)
    _append_evaluation_log(stage_dir / "file_eva.log", source_file or extraction_file, evaluation_log)
    return {
        "assets": assets,
        "schema": schema,
        "documents": [
            {
                "source_file": str(source_file or extraction_file),
                "output_dir": str(doc_dir),
                "review_status": _overall_review_status(evaluation_log),
                "review_issues": _collect_review_issues(evaluation_log),
                "reviewed_extraction": reviewed_extraction,
                "evaluation_log": evaluation_log,
            }
        ],
        "mode": "standalone_review",
        "output_dir": str(stage_dir),
    }


def run_extract_review_stage(
    goal: str,
    llm: Any,
    output_dir: Path,
    schema: dict[str, Any],
    optimization_enabled: bool,
    iterations: int,
    target_files: list[Path] | None = None,
    dynamic_judge_enabled: bool = False,
    selection_rubric: str = "final",
    sample_files: list[Path] | None = None,
    validation_files: list[Path] | None = None,
    rejudge_train_for_diagnostics: bool = False,
    sample_section_count: int = 0,
    textgrad_artifact_mode: str = "full_section",
    review_max_retries: int = 1,
    output_language: str = "auto",
    max_workers: int = 1,
    section_max_workers: int = 1,
    use_pdf_upload: bool = False,
    pdf_text_min_chars: int = 80,
    pdf_ocr_enabled: bool = False,
    textgrad_context_max_chars: int = 0,
    llm_factory: Any | None = None,
    target_run_mode: str = "both",
    stage_subdir: str = "extract_review",
    substage_llms: dict[str, Any] | None = None,
    skip_completed_documents: bool = False,
    seed_assets: dict[str, Any] | None = None,
    batch_loss_enabled: bool = False,
    batch_size: int = 0,
    batch_gradient_gating: str = "lower_half",
    dynamic_judge_max_active_supplements: int = 8,
    dynamic_judge_ttl_steps: int = 3,
    dynamic_judge_max_new_per_step: int = 2,
    dynamic_judge_max_criterion_chars: int = 320,
    dynamic_judge_dedup_threshold: float = 0.55,
    intent_enabled: bool = False,
    intent_llm: Any = None,
    raw_goal: str = "",
    pdf_filename_hints: dict[str, Any] | None = None,
    intent_json_path: Path | None = None,
) -> dict[str, Any]:
    """根据开关调度 extract_review 阶段。"""
    if not optimization_enabled or iterations <= 0:
        return run_extract_review_without_textgrad(
            goal,
            llm,
            output_dir,
            schema,
            target_files=target_files,
            review_max_retries=review_max_retries,
            output_language=output_language,
            max_workers=max_workers,
            section_max_workers=section_max_workers,
            use_pdf_upload=use_pdf_upload,
            pdf_text_min_chars=pdf_text_min_chars,
            pdf_ocr_enabled=pdf_ocr_enabled,
            llm_factory=llm_factory,
            stage_subdir=stage_subdir,
            substage_llms=substage_llms,
            skip_completed_documents=skip_completed_documents,
            seed_assets=seed_assets,
        )
    return run_extract_review_optimized(
        goal,
        llm,
        output_dir,
        schema,
        iterations,
        target_files=target_files,
        dynamic_judge_enabled=dynamic_judge_enabled,
        selection_rubric=selection_rubric,
        sample_files=sample_files,
        validation_files=validation_files,
        rejudge_train_for_diagnostics=rejudge_train_for_diagnostics,
        sample_section_count=sample_section_count,
        textgrad_artifact_mode=textgrad_artifact_mode,
        review_max_retries=review_max_retries,
        output_language=output_language,
        max_workers=max_workers,
        section_max_workers=section_max_workers,
        use_pdf_upload=use_pdf_upload,
        pdf_text_min_chars=pdf_text_min_chars,
        pdf_ocr_enabled=pdf_ocr_enabled,
        textgrad_context_max_chars=textgrad_context_max_chars,
        llm_factory=llm_factory,
        target_run_mode=target_run_mode,
        stage_subdir=stage_subdir,
        substage_llms=substage_llms,
        skip_completed_documents=skip_completed_documents,
        seed_assets=seed_assets,
        batch_loss_enabled=batch_loss_enabled,
        batch_size=batch_size,
        batch_gradient_gating=batch_gradient_gating,
        dynamic_judge_max_active_supplements=dynamic_judge_max_active_supplements,
        dynamic_judge_ttl_steps=dynamic_judge_ttl_steps,
        dynamic_judge_max_new_per_step=dynamic_judge_max_new_per_step,
        dynamic_judge_max_criterion_chars=dynamic_judge_max_criterion_chars,
        dynamic_judge_dedup_threshold=dynamic_judge_dedup_threshold,
        intent_enabled=intent_enabled,
        intent_llm=intent_llm,
        raw_goal=raw_goal,
        pdf_filename_hints=pdf_filename_hints,
        intent_json_path=intent_json_path,
    )


def run_extract_review_with_reused_assets(
    goal: str,
    llm: Any,
    output_dir: Path,
    schema: dict[str, Any],
    target_files: list[Path],
    review_max_retries: int = 1,
    max_workers: int = 1,
    section_max_workers: int = 1,
    use_pdf_upload: bool = False,
    pdf_text_min_chars: int = 80,
    pdf_ocr_enabled: bool = False,
    llm_factory: Any | None = None,
    target_run_mode: str = "both",
    stage_subdir: str = "extract_review",
    substage_llms: dict[str, Any] | None = None,
    skip_completed_documents: bool = False,
) -> dict[str, Any]:
    """复用已优化 prompts/assets，只对当前 target 文件执行抽取与 review。"""
    target_files = _require_files(target_files or [], "target_files")
    stage_root = output_dir / stage_subdir
    target_mode = _normalize_target_run_mode(target_run_mode)
    final_dir = stage_root / "final"
    best_dir = stage_root / "best"
    final_assets = _load_reused_extract_review_assets(final_dir, schema)
    best_assets = _load_reused_extract_review_assets(best_dir, schema)
    final_documents: list[dict[str, Any]] = []
    best_documents: list[dict[str, Any]] = []

    print_event(
        f"extract_review reuse: using optimized assets from {stage_root}; target_run_mode={target_mode}",
        module="paper_extract_agent.extract_review",
    )
    if target_mode in {"final", "both"}:
        final_documents = _run_document_batch(
            goal,
            llm,
            final_dir,
            "target_documents",
            schema,
            final_assets,
            target_files,
            review_max_retries=review_max_retries,
            max_workers=max_workers,
            section_max_workers=section_max_workers,
            use_pdf_upload=use_pdf_upload,
            pdf_text_min_chars=pdf_text_min_chars,
            pdf_ocr_enabled=pdf_ocr_enabled,
            llm_factory=llm_factory,
            substage_llms=substage_llms,
            skip_completed_documents=skip_completed_documents,
        )
        _write_json(final_dir / "target_documents_result.json", {"documents": final_documents})
    if target_mode in {"best", "both"}:
        best_documents = _run_document_batch(
            goal,
            llm,
            best_dir,
            "target_documents",
            schema,
            best_assets,
            target_files,
            review_max_retries=review_max_retries,
            max_workers=max_workers,
            section_max_workers=section_max_workers,
            use_pdf_upload=use_pdf_upload,
            pdf_text_min_chars=pdf_text_min_chars,
            pdf_ocr_enabled=pdf_ocr_enabled,
            llm_factory=llm_factory,
            substage_llms=substage_llms,
            skip_completed_documents=skip_completed_documents,
        )
        _write_json(best_dir / "target_documents_result.json", {"documents": best_documents})

    primary_assets = best_assets if target_mode == "best" else final_assets
    primary_documents = best_documents if target_mode == "best" else final_documents
    primary_output_dir = best_dir if target_mode == "best" else final_dir
    return {
        "assets": primary_assets,
        "schema": schema,
        "documents": primary_documents,
        "best_documents": best_documents,
        "iterations": [],
        "target_run_mode": target_mode,
        "mode": "optimized_reused",
        "reuse_source": str(stage_root),
        "output_dir": str(primary_output_dir),
    }


def run_extract_review_optimized(
    goal: str,
    llm: Any,
    output_dir: Path,
    schema: dict[str, Any],
    iterations: int,
    target_files: list[Path] | None = None,
    dynamic_judge_enabled: bool = False,
    selection_rubric: str = "final",
    sample_files: list[Path] | None = None,
    validation_files: list[Path] | None = None,
    rejudge_train_for_diagnostics: bool = False,
    sample_section_count: int = 0,
    textgrad_artifact_mode: str = "full_section",
    review_max_retries: int = 1,
    output_language: str = "auto",
    max_workers: int = 1,
    section_max_workers: int = 1,
    use_pdf_upload: bool = False,
    pdf_text_min_chars: int = 80,
    pdf_ocr_enabled: bool = False,
    llm_factory: Any | None = None,
    target_run_mode: str = "both",
    stage_subdir: str = "extract_review",
    substage_llms: dict[str, Any] | None = None,
    skip_completed_documents: bool = False,
    seed_assets: dict[str, Any] | None = None,
    textgrad_context_max_chars: int = 0,
    batch_loss_enabled: bool = False,
    batch_size: int = 0,
    batch_gradient_gating: str = "lower_half",
    dynamic_judge_max_active_supplements: int = 8,
    dynamic_judge_ttl_steps: int = 3,
    dynamic_judge_max_new_per_step: int = 2,
    dynamic_judge_max_criterion_chars: int = 320,
    dynamic_judge_dedup_threshold: float = 0.55,
    intent_enabled: bool = False,
    intent_llm: Any = None,
    raw_goal: str = "",
    pdf_filename_hints: dict[str, Any] | None = None,
    intent_json_path: Path | None = None,
) -> dict[str, Any]:
    """运行 extract_review 多轮提示词优化，并保存 best 抽取提示词。"""
    target_files = _require_files(target_files or [], "target_files")
    if selection_rubric not in {"first", "final"}:
        raise ValueError("selection_rubric must be 'first' or 'final'")
    stage_root = output_dir / stage_subdir
    stage_root.mkdir(parents=True, exist_ok=True)
    optimization_files = _require_files(sample_files or target_files, "sample_files or target_files")
    validation_files = _require_files(validation_files or [], "validation_files") if validation_files else []
    selection_score_source = "validation" if validation_files else "train"
    steps, resume_state = _load_completed_extract_review_steps(stage_root, schema)
    # --- dynamic judge supplement memory ---
    base_judge_rubric = ""
    base_fields_count = 0
    active_supplements: list[dict[str, Any]] = []
    archived_supplements: list[dict[str, Any]] = []
    # Frozen anchor context for supplement generation.
    goal_context: str = goal
    workflow_context: str = _EXTRACT_REVIEW_WORKFLOW_ROLE
    # Intent recompile guard: at most one recompile per TextGrad loop (only when
    # intent_enabled). A low-scoring iteration triggers recompile_intent_goal to
    # revise extraction_execution_goal (== goal_context here); from the next
    # iteration on, judge_rubric rendering uses the new goal_context.
    _intent_recompiled = False
    _intent_low_score_streak = 0
    _intent_low_score_feedbacks: list[str] = []
    if steps:
        base_assets = _normalize_extract_review_assets(dict(steps[0]["assets"]), schema)
        if isinstance(resume_state.get("next_prompts"), dict):
            prompts = _ensure_strategy_patch_blocks(resume_state["next_prompts"])
        else:
            prompts = _ensure_strategy_patch_blocks(steps[-1].get("prompts", {}))
        dj_state = resume_state.get("dynamic_judge") if isinstance(resume_state, dict) else None
        if isinstance(dj_state, dict) and dj_state.get("base_rubric"):
            base_judge_rubric = str(dj_state.get("base_rubric"))
            base_fields_count = int(dj_state.get("base_fields_count") or count_rubric_dimensions(base_judge_rubric))
            active_supplements = list(dj_state.get("active_supplements") or [])
            archived_supplements = list(dj_state.get("archived_supplements") or [])
            # Restore frozen goal/workflow context; warn if current config goal differs.
            if dj_state.get("goal_context"):
                stored_goal = str(dj_state["goal_context"])
                if stored_goal != goal:
                    print_event(
                        "Dynamic judge goal_context differs from current config goal; "
                        "using frozen resume_state goal_context",
                        level="WARNING",
                        module="paper_extract_agent.extract_review",
                    )
                goal_context = stored_goal
            if dj_state.get("workflow_context"):
                workflow_context = str(dj_state["workflow_context"])
        else:
            # Legacy resume_state: fall back to stored judge_rubric as frozen base.
            base_judge_rubric = str(resume_state.get("judge_rubric") or steps[-1].get("judge_rubric") or base_assets.get("judge_rubric", ""))
            base_fields_count = count_rubric_dimensions(base_judge_rubric)
        current_judge_rubric = render_effective_judge_rubric(base_judge_rubric, active_supplements, goal_context=goal_context, workflow_context=workflow_context)
        print_event(
            f"extract_review resume: loaded {len(steps)} completed iteration(s) from {stage_root} "
            f"(active supplements: {len(active_supplements)}, base fields: {base_fields_count})",
            module="paper_extract_agent.extract_review",
        )
    else:
        base_assets = dict(seed_assets) if seed_assets else _generate_extract_review_assets(
            goal,
            _substage_llm(substage_llms, "asset_generation", llm),
            output_language=output_language,
        )
        validate_seed_assets(base_assets, "extract_review")
        base_assets = _normalize_extract_review_assets(base_assets, schema)
        base_assets["initial_prompts"] = _ensure_strategy_patch_blocks(base_assets["initial_prompts"])
        prompts = dict(base_assets["initial_prompts"])
        # Freeze the initial judge_rubric as the immutable base for this run.
        base_judge_rubric = str(base_assets["judge_rubric"])
        base_fields_count = count_rubric_dimensions(base_judge_rubric)
        current_judge_rubric = render_effective_judge_rubric(base_judge_rubric, active_supplements, goal_context=goal_context, workflow_context=workflow_context)

    # Static baseline constraints; the goal-bound strategy constraint is appended
    # per-iteration inside the TextGrad step. Default to the baseline so trace/
    # resume/result records remain well-formed when no TextGrad step runs.
    effective_constraints = list(_TEXTGRAD_CONSTRAINTS)
    for index in range(len(steps), iterations):
        step_dir = stage_root / str(index)
        step_dir.mkdir(parents=True, exist_ok=True)
        assets = {**base_assets, "initial_prompts": dict(prompts), "judge_rubric": current_judge_rubric}
        _write_json(step_dir / "assets.json", assets)
        _write_json(step_dir / "schema.input.json", schema)
        sample_schema = _schema_subset(schema, sample_section_count)
        # When batch_size limits how many docs participate per iteration, only
        # extract+judge the round-robin subset so the other docs are not wasted.
        if batch_loss_enabled and batch_size > 0 and len(optimization_files) > batch_size:
            batch_start = (index * batch_size) % len(optimization_files)
            batch_ends = batch_start + batch_size
            if batch_ends <= len(optimization_files):
                iteration_files = optimization_files[batch_start:batch_ends]
            else:
                iteration_files = optimization_files[batch_start:] + optimization_files[:batch_ends - len(optimization_files)]
        else:
            iteration_files = optimization_files

        documents = _run_document_batch(
            goal,
            llm,
            step_dir,
            "sample_documents",
            sample_schema,
            assets,
            iteration_files,
            review_max_retries=review_max_retries,
            max_workers=max_workers,
            section_max_workers=section_max_workers,
            use_pdf_upload=use_pdf_upload,
            pdf_text_min_chars=pdf_text_min_chars,
            pdf_ocr_enabled=pdf_ocr_enabled,
            llm_factory=llm_factory,
            substage_llms=substage_llms,
        )
        batch_feedbacks: list[str] | None = None
        batch_artifacts: list[dict[str, Any]] | None = None
        gradient_gating_meta: dict[str, Any] | None = None
        if batch_loss_enabled and len(documents) > 1:
            # Per-document batch loss mode (original TextGrad paper: forward N
            # instances -> N losses -> tg.sum -> one step with concatenated
            # gradients). Judge each doc separately; each doc becomes its own
            # loss term sharing the same prompt_variables.
            batch_docs = documents
            judge_stage_llm = _substage_llm(substage_llms, "judge", llm)
            # Per-doc judge is independent per document — run in parallel
            # (same pattern as _run_document_batch), reusing max_workers.

            def _judge_one_doc(single_doc: dict[str, Any]) -> tuple[str, float]:
                thread_llm = _per_thread_llm(judge_stage_llm)
                fb = _judge_extract_review_single(
                    goal, thread_llm, assets, sample_schema, single_doc, textgrad_artifact_mode,
                )
                return fb, _parse_score(fb)

            judge_results: dict[int, tuple[str, float]] = {}
            n_workers = min(max_workers, len(batch_docs))
            if n_workers > 1:
                with ThreadPoolExecutor(max_workers=n_workers) as executor:
                    futures = {executor.submit(_judge_one_doc, doc): i for i, doc in enumerate(batch_docs)}
                    for future in as_completed(futures):
                        i = futures[future]
                        try:
                            judge_results[i] = future.result()
                        except Exception as exc:
                            print_event(
                                f"extract_review batch per-doc judge failed for doc {i}: "
                                f"{type(exc).__name__}: {exc}",
                                level="WARNING",
                                module="paper_extract_agent.extract_review",
                            )
                            judge_results[i] = ("", -1.0)
            else:
                for i, doc in enumerate(batch_docs):
                    try:
                        judge_results[i] = _judge_one_doc(doc)
                    except Exception as exc:
                        print_event(
                            f"extract_review batch per-doc judge failed for doc {i}: "
                            f"{type(exc).__name__}: {exc}",
                            level="WARNING",
                            module="paper_extract_agent.extract_review",
                        )
                        judge_results[i] = ("", -1.0)
            per_doc_feedbacks = [judge_results[i][0] for i in sorted(judge_results)]
            per_doc_scores = [judge_results[i][1] for i in sorted(judge_results)]
            if batch_gradient_gating == "lower_half":
                gated_indices = _lower_half_doc_indices(per_doc_scores)
            else:
                gated_indices = list(range(len(per_doc_feedbacks)))
            if not gated_indices:
                # No valid scores -> fall back to all documents so the run
                # still produces a gradient (matches plan_evo fallback).
                gated_indices = list(range(len(per_doc_feedbacks)))
            batch_feedbacks = [per_doc_feedbacks[i] for i in gated_indices]
            batch_docs_gated = [batch_docs[i] for i in gated_indices]
            gradient_gating_meta = {
                "mode": batch_gradient_gating,
                "n_total": len(batch_docs),
                "n_gated": len(gated_indices),
                "gated_doc_labels": [Path(doc.get("source_file", "")).stem for doc in batch_docs_gated],
                "excluded_doc_labels": [
                    Path(batch_docs[i].get("source_file", "")).stem
                    for i in range(len(batch_docs))
                    if i not in set(gated_indices)
                ],
            }
            print_event(
                f"extract_review batch gradient gating: kept {len(gated_indices)}/{len(per_doc_feedbacks)} "
                f"lowest-scoring doc(s) (mode={batch_gradient_gating})",
                module="paper_extract_agent.extract_review",
            )
            batch_artifacts = [
                {
                    "schema": schema,
                    "documents": _documents_artifact_for_textgrad([single_doc], _BACKWARD_ARTIFACT_MODE),
                    "textgrad_artifact_mode": _BACKWARD_ARTIFACT_MODE,
                }
                for single_doc in batch_docs_gated
            ]
            # Aggregate score: lower_half mode uses lower-half mean (so
            # high-scoring docs cannot mask collapsed docs); "all" mode restores
            # the pre-gating plain mean over valid scores. Fallback to -1 if
            # none parseable.
            if batch_gradient_gating == "all":
                valid_scores_all = [s for s in per_doc_scores if s >= 0]
                score = (sum(valid_scores_all) / len(valid_scores_all)) if valid_scores_all else -1.0
            else:
                score = _aggregate_batch_scores(per_doc_scores)
            judge_feedback = per_doc_feedbacks[0] if per_doc_feedbacks else ""
            gated_scores = [per_doc_scores[i] for i in gated_indices]
            score_label = "mean" if batch_gradient_gating == "all" else "lower_half_mean"
            print_event(
                f"extract_review iteration {index} batch loss mode: judged {len(batch_docs)} doc(s), "
                f"per_doc_scores={[round(s, 2) for s in per_doc_scores]} {score_label}={round(score, 2)}"
                + (
                    f"; gated_doc_labels={gradient_gating_meta['gated_doc_labels']} "
                    f"gated_scores={[round(s, 2) for s in gated_scores]}"
                    if gradient_gating_meta and gradient_gating_meta["mode"] == "lower_half"
                    else ""
                ),
                module="paper_extract_agent.extract_review",
            )
        else:
            judge_feedback = _judge_extract_review(
                goal,
                _substage_llm(substage_llms, "judge", llm),
                assets,
                sample_schema,
                documents,
                textgrad_artifact_mode,
            )
            score = _parse_score(judge_feedback)
        train_score = score
        validation_documents: list[dict[str, Any]] = []
        validation_expected_document_labels = [path.stem for path in validation_files]
        validation_judge_feedback = ""
        validation_score = None
        validation_per_doc_details: list[dict[str, Any]] = [
            {"doc": label, "score": None, "status": "pending", "error": "not yet rejudged"}
            for label in validation_expected_document_labels
        ]
        if validation_files:
            validation_documents = _run_document_batch(
                goal,
                llm,
                step_dir,
                "validation_documents",
                sample_schema,
                assets,
                validation_files,
                review_max_retries=review_max_retries,
                max_workers=max_workers,
                section_max_workers=section_max_workers,
                use_pdf_upload=use_pdf_upload,
                pdf_text_min_chars=pdf_text_min_chars,
                pdf_ocr_enabled=pdf_ocr_enabled,
                llm_factory=llm_factory,
                substage_llms=substage_llms,
            )
            print_event(
                f"extract_review iteration {index} validation: extracted {len(validation_documents)} held-out doc(s); "
                "judge deferred to final-rubric rejudge",
                module="paper_extract_agent.extract_review",
            )
        result_payload = {
            "judge_feedback": judge_feedback,
            "score": score,
            "train_score": train_score,
            "documents": documents,
            "selection_score_source": selection_score_source,
            "gradient_gating": gradient_gating_meta,
        }
        if validation_files:
            result_payload.update({
                "validation_score": None,
                "validation_judge_feedback": "",
                "validation_documents": validation_documents,
                "validation_expected_document_labels": validation_expected_document_labels,
                "validation_expected_document_count": len(validation_expected_document_labels),
                "validation_scored_document_count": 0,
                "validation_complete": False,
                "validation_per_doc_details": validation_per_doc_details,
            })
        _write_json(step_dir / "extract_review_result.json", result_payload)
        # Intent recompile: sustained low-scoring iterations -> refine the
        # compiled extraction_execution_goal (goal_context) from judge feedback.
        # Only once per loop, only when intent is enabled. Next iteration's
        # judge_rubric uses the refined goal.
        if score >= 0 and score < _INTENT_RECOMPILE_THRESHOLD:
            _intent_low_score_streak += 1
            _intent_low_score_feedbacks.append((judge_feedback or "")[:500])
        elif score >= 0:
            _intent_low_score_streak = 0
            _intent_low_score_feedbacks = []
        if (intent_enabled and intent_llm is not None and not _intent_recompiled
                and _intent_low_score_streak >= _INTENT_RECOMPILE_STREAK):
            feedback = "\n\n".join(_intent_low_score_feedbacks[-_INTENT_RECOMPILE_STREAK:])[:1000]
            new_goal = recompile_intent_goal(
                raw_goal=raw_goal or goal,
                field="extraction_execution_goal",
                current_value=goal_context,
                feedback=feedback,
                llm=intent_llm,
                output_language=output_language,
                pdf_filename_hints=pdf_filename_hints,
            )
            if new_goal and new_goal != goal_context:
                goal_context = new_goal
                current_judge_rubric = render_effective_judge_rubric(
                    base_judge_rubric, active_supplements,
                    goal_context=goal_context, workflow_context=workflow_context,
                )
                _intent_recompiled = True
                # Write the recompiled goal back to intent.json so downstream
                # variants can reuse notextgrad's evolved goal instead of the
                # original precomputed one.
                _persist_recompiled_intent(
                    intent_json_path, "extraction_execution_goal",
                    new_goal, from_score=score, round_index=index,
                )
                print_event(
                    f"extract_review iter {index}: refined extraction_execution_goal after "
                    f"{_intent_low_score_streak} consecutive low scores below "
                    f"{_INTENT_RECOMPILE_THRESHOLD}; new goal_context "
                    f"({len(goal_context)} chars) applies from next iteration",
                    module="paper_extract_agent.extract_review",
                )
        print_event(
            f"extract_review iteration {index} generated result: {step_dir / 'extract_review_result.json'}",
            module="paper_extract_agent.extract_review",
        )
        per_doc_details: list[dict[str, Any]] = []
        if batch_loss_enabled and len(documents) > 1:
            per_doc_details = [
                {
                    "doc": Path(doc.get("source_file", "")).stem,
                    "score": per_doc_scores[i],
                }
                for i, doc in enumerate(batch_docs)
            ]
        steps.append(
            {
                "index": index,
                "output_dir": str(step_dir),
                "assets": assets,
                "prompts": dict(prompts),
                "prompt_stats": _prompt_drift_stats(prompts),
                "documents": documents,
                "judge_feedback": judge_feedback,
                "dynamic_score": score,
                "score": score,
                "train_score": train_score,
                "judge_rubric": current_judge_rubric,
                "rejected_crash": False,  # set after rejudge
                "per_doc_details": per_doc_details,
                "selection_score_source": selection_score_source,
                "validation_documents": validation_documents,
                "validation_expected_document_labels": validation_expected_document_labels,
                "validation_expected_document_count": len(validation_expected_document_labels),
                "validation_scored_document_count": 0,
                "validation_complete": False if validation_expected_document_labels else None,
                "validation_score": None,
                "validation_judge_feedback": "",
                "validation_per_doc_details": validation_per_doc_details,
                "gradient_gating": gradient_gating_meta,
            },
        )
        if index >= iterations - 1:
            continue
        if dynamic_judge_enabled:
            active_supplements, archived_supplements, dj_meta = update_dynamic_judge_supplements(
                _substage_llm(substage_llms, "judge_update", llm),
                base_rubric=base_judge_rubric,
                active_supplements=active_supplements,
                archived_supplements=archived_supplements,
                judge_feedback=judge_feedback,
                step_index=index + 1,
                stage_name="extract_review",
                max_new_per_step=dynamic_judge_max_new_per_step,
                max_active=dynamic_judge_max_active_supplements,
                ttl_steps=dynamic_judge_ttl_steps,
                max_criterion_chars=dynamic_judge_max_criterion_chars,
                dedup_threshold=dynamic_judge_dedup_threshold,
                base_fields_count=base_fields_count,
                goal_context=goal_context,
                workflow_context=workflow_context,
            )
            active_supplements, consolidated_archived, consolidation_meta = _consolidate_active_supplements(
                active_supplements,
                step_index=index + 1,
                dedup_threshold=dynamic_judge_dedup_threshold,
            )
            archived_supplements.extend(consolidated_archived)
            dj_meta["consolidated_count"] = consolidation_meta["consolidated_count"]
            dj_meta["consolidated_details"] = consolidation_meta["consolidated_details"]
            dj_meta["active_count"] = len(active_supplements)
            dj_meta["archived"].extend([x["id"] for x in consolidated_archived])
            current_judge_rubric = render_effective_judge_rubric(base_judge_rubric, active_supplements, goal_context=goal_context, workflow_context=workflow_context)
            rejected_reasons: dict[str, int] = {}
            for _r in dj_meta["rejected"]:
                _k = str(_r.get("reason", "unknown"))
                rejected_reasons[_k] = rejected_reasons.get(_k, 0) + 1
            print_event(
                f"extract_review dynamic judge after round {index + 1}: "
                f"base={dj_meta['base_fields_count']} "
                f"accepted={dj_meta['accepted']} refreshed={dj_meta['refreshed']} "
                f"merged={dj_meta['merged_count']} archived={dj_meta['archived']} "
                f"active={dj_meta['active_count']} "
                f"rejected={len(dj_meta['rejected'])} reasons={rejected_reasons}",
                module="paper_extract_agent.extract_review",
            )
        optimization_base_prompts = prompts
        optimization_base_prompts = _ensure_strategy_patch_blocks(optimization_base_prompts)
        textgrad_batch_feedbacks = _filter_cross_document_feedbacks(batch_feedbacks) if batch_feedbacks is not None else None
        textgrad_feedback = (
            textgrad_batch_feedbacks[0]
            if textgrad_batch_feedbacks
            else judge_feedback
        )
        effective_constraints = [
            *_TEXTGRAD_CONSTRAINTS,
            _TEXTGRAD_STRATEGY_PATCH_GOAL_CONSTRAINT.format(goal=goal),
        ]
        proposed_prompts = _normalize_extract_review_prompts(optimize_prompt_bundle_with_textgrad(
            _substage_llm(substage_llms, "textgrad", llm),
            stage_name="extract_review",
            current_prompts=optimization_base_prompts,
            judge_feedback=textgrad_feedback,
            required_keys=["candidate_prompt", "resolve_prompt", "review_prompt"],
            artifact_context=(
                {
                    "schema": schema,
                    "documents": _documents_artifact_for_textgrad(documents, textgrad_artifact_mode),
                    "textgrad_artifact_mode": textgrad_artifact_mode,
                }
                if batch_feedbacks is None
                else batch_artifacts[0]
            ),
            artifact_forward_prompt=(
                "Generate the extract_review artifact for the optimization sample: extract each schema section "
                "by first collecting evidence candidates, then populating the section JSON using only those candidates, "
                "then reviewing the resolved section and returning reviewed extraction summaries."
            ),
            judge_rubric=current_judge_rubric,
            output_contract=assets["output_contract"],
            goal=goal,
            textgrad_context_max_chars=textgrad_context_max_chars,
            constraints=effective_constraints,
            batch_feedbacks=textgrad_batch_feedbacks,
            batch_artifacts=batch_artifacts,
        ))
        prompts = _apply_strategy_patch_updates(optimization_base_prompts, proposed_prompts)
        _write_json(
            stage_root / RESUME_STATE_FILENAME,
            {
                "stage_name": "extract_review",
                "mode": "optimized_resume_state",
                "next_index": index + 1,
                "iterations": iterations,
                "rejudge_train_for_diagnostics": rejudge_train_for_diagnostics,
                "batch_gradient_gating": batch_gradient_gating,
                "next_prompts": prompts,
                "textgrad_constraints": effective_constraints,
                "judge_rubric": current_judge_rubric,
                "last_completed_iteration": index,
                "dynamic_judge": {
                    "mode": "supplement_memory",
                    "base_rubric": base_judge_rubric,
                    "base_rubric_sha256": sha256_of(base_judge_rubric),
                    "base_fields_count": base_fields_count,
                    "active_supplements": active_supplements,
                    "archived_supplements": archived_supplements,
                    "last_update_step": index + 1,
                    "goal_context": goal_context,
                    "workflow_context": workflow_context,
                },
            },
        )

    # All steps completed and resume_state confirms it. Bypass the entire
    # rejudge + best/final selection + overwrite sequence — the previous run
    # already chose and persisted final/best. Matches plan_evo_optimizer.
    resume_completed = _resume_completed_matches_iterations(resume_state, len(steps), iterations)
    stored_selection_mode = str(resume_state.get("selection_rubric_mode", "final")) if isinstance(resume_state, dict) else "final"
    if resume_completed and stored_selection_mode != selection_rubric:
        print_event(
            f"extract_review completed run selection_rubric changed from {stored_selection_mode} to {selection_rubric}; "
            "bypassing final/best reuse and rejudging saved checkpoints",
            level="WARNING",
            module="paper_extract_agent.extract_review",
        )
        resume_completed = False
    if resume_completed and validation_files and not all(_validation_is_complete(step) for step in steps):
        print_event(
            "extract_review completed run has incomplete held-out validation metadata; "
            "bypassing legacy final/best reuse and rejudging saved checkpoints",
            level="WARNING",
            module="paper_extract_agent.extract_review",
        )
        resume_completed = False
    if resume_completed:
        final_dir = stage_root / "final"
        best_dir = stage_root / "best"
        final_assets = _read_json_if_exists(final_dir / "assets.json") or {}
        best_assets = _read_json_if_exists(best_dir / "assets.json") or {}
        # Extract final/best prompts from their respective assets
        final_prompts = final_assets.get("initial_prompts", base_assets.get("initial_prompts", {}))
        best_prompts = best_assets.get("initial_prompts", base_assets.get("initial_prompts", {}))
        print_event(
            f"extract_review fully completed ({len(steps)}/{iterations}); "
            f"skipping rejudge/selection, reusing final/best from disk",
            module="paper_extract_agent.extract_review",
        )
        # Return minimal result for downstream pipeline consumption
        return {
            "assets": {**base_assets, "initial_prompts": final_prompts},
            "schema": schema,
            "documents": [],
            "best_documents": [],
            "sample_documents": [],
            "mode": "optimized_resume_state",
            "output_dir": str(final_dir),
        }

    # Fair comparison: when dynamic_judge accumulated rubric drift across
    # iterations, re-judge every historical step under the single final rubric
    # so best/final selection and crash flags compare apples to apples.
    rejudge_train = not validation_files or rejudge_train_for_diagnostics
    rejudge_policy = (
        "train_and_validation_diagnostics"
        if validation_files and rejudge_train_for_diagnostics
        else "validation_only"
        if validation_files
        else "train_only"
    )
    print_event(
        "extract_review rejudge policy: "
        f"{rejudge_policy}; train_rejudge={str(rejudge_train).lower()}",
        module="paper_extract_agent.extract_review",
    )
    selection_judge_rubric = (
        base_judge_rubric if selection_rubric == "first" else current_judge_rubric
    )
    selection_rubric_source = "base" if selection_rubric == "first" else "final_dynamic"
    if (dynamic_judge_enabled and len(steps) > 1) or any(step.get("validation_documents") for step in steps):
        print_event(
            f"extract_review selection rejudge uses {selection_rubric_source} rubric "
            f"(mode={selection_rubric}, sha256={sha256_of(selection_judge_rubric)[:12]})",
            module="paper_extract_agent.extract_review",
        )
        _rejudge_steps_under_final_rubric(
            steps,
            _substage_llm(substage_llms, "judge", llm),
            selection_judge_rubric,
            goal,
            schema,
            textgrad_artifact_mode,
            substage_llms=substage_llms,
            rejudge_train=rejudge_train,
        )
    else:
        # No rejudge for the non-dynamic-judge path; still recompute crash flags
        # from forward scores so _final_step_after_crash_rollback can roll the
        # final checkpoint back to the latest non-crashed step, mirroring the
        # dj/resume paths.
        _recompute_crash_flags(steps)

    best = _select_best_step(steps)
    final = _final_step_after_crash_rollback(steps, best)
    best_score = _selection_score(best)
    final_score = _selection_score(final)
    best_idx = next((i for i, s in enumerate(steps) if s is best), -1)
    final_idx = next((i for i, s in enumerate(steps) if s is final), -1)
    best_equals_final = best_idx == final_idx
    if best_idx == final_idx:
        bf_relation = "same_checkpoint"
    elif best_score > final_score:
        bf_relation = "earlier_strictly_best"
    elif final_score > best_score:
        bf_relation = "final_strictly_best"
    elif best_score == final_score:
        bf_relation = "score_tie_earlier_best"
    else:
        bf_relation = "unknown"
    final_dir = stage_root / "final"
    best_dir = stage_root / "best"
    _copy_extract_review_candidate(final, final_dir, base_assets, schema)
    _copy_extract_review_candidate(best, best_dir, base_assets, schema)
    target_mode = _normalize_target_run_mode(target_run_mode)
    final_documents: list[dict[str, Any]] = []
    best_documents: list[dict[str, Any]] = []
    if target_mode in {"final", "both"}:
        cached_final = _load_target_documents_result(final_dir)
        if cached_final is not None and not skip_completed_documents:
            final_documents = cached_final
            print_event(
                f"extract_review resume: reused final target documents from {final_dir}",
                module="paper_extract_agent.extract_review",
            )
        else:
            final_documents = _run_document_batch(
                goal,
                llm,
                final_dir,
                "target_documents",
                schema,
                {**base_assets, "initial_prompts": final.get("prompts", {}), "judge_rubric": final.get("judge_rubric", base_assets.get("judge_rubric", ""))},
                target_files,
                review_max_retries=review_max_retries,
                max_workers=max_workers,
                section_max_workers=section_max_workers,
                use_pdf_upload=use_pdf_upload,
                pdf_text_min_chars=pdf_text_min_chars,
                pdf_ocr_enabled=pdf_ocr_enabled,
                llm_factory=llm_factory,
                substage_llms=substage_llms,
                skip_completed_documents=skip_completed_documents,
            )
            _write_json(final_dir / "target_documents_result.json", {"documents": final_documents})
    if target_mode in {"best", "both"}:
        # When best == final AND the final branch actually produced target
        # documents (target_mode was "final"/"both"), skip the redundant best
        # extraction and mirror final's results so external evaluation scripts
        # find best/ populated. When target_mode == "best", the final branch
        # never ran (final_documents is empty), so best must run its own
        # extraction.
        if bf_relation == "same_checkpoint" and final_documents:
            best_documents = list(final_documents)
            _write_json(best_dir / "target_documents_result.json", {"documents": best_documents})
            # Mirror the real per-document files so external scripts reading
            # best/target_documents/<doc>/reviewed_extraction.json work, not
            # just target_documents_result.json.
            final_docs_dir = final_dir / "target_documents"
            best_docs_dir = best_dir / "target_documents"
            if final_docs_dir.is_dir():
                if best_docs_dir.exists():
                    shutil.rmtree(best_docs_dir)
                shutil.copytree(final_docs_dir, best_docs_dir)
            (best_dir / "same_as_final.txt").write_text(
                f"best checkpoint is identical to final (step {best_idx}). "
                "External evaluation scripts should skip this directory.\n",
                encoding="utf-8",
            )
            print_event(
                f"extract_review: best == final, mirrored target documents + same_as_final.txt marker to {best_dir}",
                module="paper_extract_agent.extract_review",
            )
        else:
            cached_best = _load_target_documents_result(best_dir)
            if cached_best is not None and not skip_completed_documents:
                best_documents = cached_best
                print_event(
                    f"extract_review resume: reused best target documents from {best_dir}",
                    module="paper_extract_agent.extract_review",
                )
            else:
                best_documents = _run_document_batch(
                    goal,
                    llm,
                    best_dir,
                    "target_documents",
                    schema,
                    {**base_assets, "initial_prompts": best.get("prompts", {}), "judge_rubric": best.get("judge_rubric", base_assets.get("judge_rubric", ""))},
                    target_files,
                    review_max_retries=review_max_retries,
                    max_workers=max_workers,
                    section_max_workers=section_max_workers,
                    use_pdf_upload=use_pdf_upload,
                    pdf_text_min_chars=pdf_text_min_chars,
                    pdf_ocr_enabled=pdf_ocr_enabled,
                    llm_factory=llm_factory,
                    substage_llms=substage_llms,
                    skip_completed_documents=skip_completed_documents,
                )
                _write_json(best_dir / "target_documents_result.json", {"documents": best_documents})
    (best_dir / "tip.txt").write_text(f"best is copied from: {best['output_dir']}\n", encoding="utf-8")
    print_event(f"extract_review final assets generated: {final_dir / 'assets.json'}", module="paper_extract_agent.extract_review")
    print_event(f"extract_review best assets generated: {best_dir / 'assets.json'}", module="paper_extract_agent.extract_review")
    _write_json(
        stage_root / "optimization_trace.json",
        {
            "stage_name": "extract_review",
            "mode": "optimized",
            "dynamic_judge_enabled": dynamic_judge_enabled,
            "selection_rubric_mode": selection_rubric,
            "selection_rubric_source": selection_rubric_source,
            "selection_rubric_sha256": sha256_of(selection_judge_rubric),
            "rejudge_train_for_diagnostics": rejudge_train_for_diagnostics,
            "rejudge_policy": rejudge_policy,
            "sample_files": [str(path) for path in sample_files or []],
            "validation_files": [str(path) for path in validation_files or []],
            "target_files": [str(path) for path in target_files or []],
            "sample_section_count": sample_section_count,
            "textgrad_artifact_mode": textgrad_artifact_mode,
            "textgrad_context_max_chars": textgrad_context_max_chars,
            "textgrad_constraints": effective_constraints,
            "review_max_retries": review_max_retries,
            "max_workers": max_workers,
            "use_pdf_upload": use_pdf_upload,
            "target_run_mode": target_mode,
            "iterations": steps,
            "final_source": final["output_dir"],
            "best_source": best["output_dir"],
            "best_selection_policy": "highest_validation_score_earliest_tie" if validation_files else "highest_score_earliest_tie",
            "selection_score_source": selection_score_source,
            "best_score": best_score,
            "best_round": best_idx,
            "final_score": final_score,
            "final_round": final_idx,
            "best_equals_final": best_equals_final,
            "best_final_relation": bf_relation,
            "batch_loss_enabled": batch_loss_enabled,
            "batch_size": batch_size,
            "batch_gradient_gating": batch_gradient_gating,
            "dynamic_judge": {
                "mode": "supplement_memory",
                "base_rubric_sha256": sha256_of(base_judge_rubric),
                "base_fields_count": base_fields_count,
                "active_supplement_ids": [s.get("id") for s in active_supplements],
                "archived_supplement_ids": [s.get("id") for s in archived_supplements],
                "active_supplements": active_supplements,
                "archived_supplements": archived_supplements,
                "goal_context_sha256": sha256_of(goal_context),
                "workflow_context_sha256": sha256_of(workflow_context),
            },
        },
    )
    _write_json(
        stage_root / RESUME_STATE_FILENAME,
        {
            "stage_name": "extract_review",
            "mode": "optimized_resume_state",
            "completed": True,
            "iterations": iterations,
            "selection_rubric_mode": selection_rubric,
            "selection_rubric_source": selection_rubric_source,
            "selection_rubric_sha256": sha256_of(selection_judge_rubric),
            "rejudge_train_for_diagnostics": rejudge_train_for_diagnostics,
            "batch_gradient_gating": batch_gradient_gating,
            "textgrad_constraints": effective_constraints,
            "final_source": final["output_dir"],
            "best_source": best["output_dir"],
            "target_run_mode": target_mode,
            "dynamic_judge": {
                "mode": "supplement_memory",
                "base_rubric": base_judge_rubric,
                "base_rubric_sha256": sha256_of(base_judge_rubric),
                "base_fields_count": base_fields_count,
                "active_supplements": active_supplements,
                "archived_supplements": archived_supplements,
                "goal_context": goal_context,
                "workflow_context": workflow_context,
            },
        },
    )
    primary_step = best if target_mode == "best" else final
    primary_documents = best_documents if target_mode == "best" else final_documents
    primary_output_dir = best_dir if target_mode == "best" else final_dir
    return {
        "assets": {**base_assets, "initial_prompts": primary_step["prompts"], "judge_rubric": primary_step["judge_rubric"]},
        "schema": schema,
        "documents": primary_documents,
        "best_documents": best_documents,
        "sample_documents": final["documents"],
        "iterations": steps,
        "textgrad_constraints": effective_constraints,
        "final_source": final["output_dir"],
        "best_source": best["output_dir"],
        "target_run_mode": target_mode,
        "mode": "optimized",
        "output_dir": str(primary_output_dir),
    }


def _generate_extract_review_assets(
    goal: str,
    llm: Any,
    output_language: str = "auto",
) -> dict[str, Any]:
    """生成并校验 extract_review 阶段资产。"""
    user_prompt = EXTRACT_REVIEW_ASSET_USER_MINIMAL.format(goal=goal)
    user_prompt += _language_asset_instruction(output_language)
    assets = generate_stage_assets_with_retry(
        llm,
        user_prompt,
        system_prompt=ASSET_GENERATOR_SYSTEM_MINIMAL,
        expected_stage="extract_review",
    )
    assets["initial_prompts"] = _normalize_extract_review_prompts(assets["initial_prompts"])
    return assets


def _runtime_schema_output_contract(schema: dict[str, Any]) -> dict[str, Any]:
    """Machine contract for reviewed_extraction.json derived from runtime schema."""
    top_level_keys = [str(key) for key in dict(schema or {}).keys()]
    return {
        "final_artifact": "reviewed_extraction.json",
        "contract_source": "runtime_schema",
        "top_level_keys": top_level_keys,
    }


def _normalize_extract_review_assets(assets: dict[str, Any], schema: dict[str, Any]) -> dict[str, Any]:
    """Normalize generated assets so extract_review cannot override runtime schema."""
    normalized = dict(assets)
    generated_contract = normalized.get("output_contract")
    runtime_contract = _runtime_schema_output_contract(schema)
    if generated_contract and generated_contract != runtime_contract:
        normalized["llm_output_contract_original"] = generated_contract
    normalized["output_contract"] = runtime_contract
    return normalized


def _normalize_extract_review_prompts(prompts: dict[str, Any]) -> dict[str, str]:
    """Return generated/optimized extract prompts as-is (guards removed)."""
    normalized = {key: str(value or "").strip() for key, value in dict(prompts or {}).items()}
    normalized.setdefault("candidate_prompt", "")
    normalized.setdefault("resolve_prompt", "")
    normalized.setdefault("review_prompt", "")
    return normalized


def _prompt_drift_stats(prompts: dict[str, Any]) -> dict[str, dict[str, Any]]:
    """Record lightweight prompt-shape signals for analysis only."""
    stats: dict[str, dict[str, Any]] = {}
    schema_terms = ("provided schema", "runtime schema", "given schema", "schema")
    fixed_field_markers = ("fields:", "output fields:", "json fields:", "output json must contain")
    for key, value in _normalize_extract_review_prompts(prompts).items():
        text = str(value or "")
        lower = text.lower()
        stats[key] = {
            "chars": len(text),
            "mentions_schema": any(term in lower for term in schema_terms),
            "contains_fixed_field_list_hint": any(marker in lower for marker in fixed_field_markers),
        }
    return stats


def _language_asset_instruction(output_language: str) -> str:
    """把输出语言约束加入资产生成 meta-prompt。"""
    if str(output_language or "auto").strip().lower() == "english":
        return (
            "\n\nLanguage constraint: generated prompts, judge rules, output contract, "
            "extraction JSON, review feedback, and downstream artifacts must require English-only output."
        )
    return ""


def _extract_and_review_one_file(
    goal: str,
    llm: Any,
    stage_dir: Path,
    documents_dir_name: str,
    schema: dict[str, Any],
    assets: dict[str, Any],
    target_file: Path,
    review_max_retries: int = 1,
    use_pdf_upload: bool = False,
    pdf_text_min_chars: int = 80,
    pdf_ocr_enabled: bool = False,
    section_max_workers: int = 1,
    llm_factory: Any | None = None,
    substage_llms: dict[str, Any] | None = None,
    document_index: int = 1,
    document_total: int = 1,
) -> dict[str, Any]:
    """对单个目标文件按 section 执行 candidate -> resolve -> review。"""
    print_event(
        f"document {document_index}/{document_total} started: {target_file.name}",
        module="paper_extract_agent.extract_review",
    )
    doc_dir = stage_dir / documents_dir_name / _safe_stem(target_file)
    doc_dir.mkdir(parents=True, exist_ok=True)
    file_ref = _upload_document_if_supported(llm, target_file) if use_pdf_upload else ""
    text_result = None if file_ref else read_document_text(target_file, min_chars=pdf_text_min_chars, ocr_enabled=pdf_ocr_enabled)
    document_text = "" if file_ref else text_result.text
    if file_ref:
        print_event(
            f"document file input ready: {target_file.name}",
            module="paper_extract_agent.extract_review",
        )
    else:
        print_event(
            f"document text ready: {target_file.name} chars={text_result.quality.get('char_count', 0)} "
            f"ocr_used={str(text_result.ocr_used).lower()}",
            module="paper_extract_agent.extract_review",
        )
    prompts = assets["initial_prompts"]
    reviewed_extraction: dict[str, Any] = {}
    evaluation_log: dict[str, Any] = {
        "source_file": str(target_file),
        "source_sha256": hashlib.sha256(target_file.read_bytes()).hexdigest() if target_file and target_file.is_file() else "",
        "file_ref": file_ref,
        "file_id": "",
        "document_text_quality": text_result.quality if text_result else {},
        "document_text_warnings": text_result.warnings if text_result else [],
        "ocr_attempted": text_result.ocr_attempted if text_result else False,
        "ocr_used": text_result.ocr_used if text_result else False,
        "sections": {},
    }

    section_results = _run_document_sections(
        goal=goal,
        llm=llm,
        doc_dir=doc_dir,
        schema=schema,
        document_text=document_text,
        prompts=prompts,
        review_max_retries=review_max_retries,
        file_id=file_ref,
        section_max_workers=section_max_workers,
        llm_factory=llm_factory,
        substage_llms=substage_llms,
    )
    for section_name, section_result in section_results:
        reviewed_extraction[section_name] = section_result["value"]
        evaluation_log["sections"][section_name] = section_result["evaluation"]

    _finalize_extraction_outputs(doc_dir, reviewed_extraction)
    _write_json(doc_dir / "evaluation_log.json", evaluation_log)
    _append_evaluation_log(stage_dir / "file_eva.log", target_file, evaluation_log)
    print_event(
        f"reviewed extraction generated for {target_file.name}: {doc_dir / 'reviewed_extraction.json'}",
        module="paper_extract_agent.extract_review",
    )

    review_status = _overall_review_status(evaluation_log)
    verdict_counts = _count_section_verdicts(evaluation_log)
    print_event(
        f"document {document_index}/{document_total} done: {target_file.name} "
        f"PASS={verdict_counts['PASS']} MINOR_FIX={verdict_counts['MINOR_FIX']} "
        f"MAJOR_ERROR={verdict_counts['MAJOR_ERROR']} FAILED={verdict_counts['FAILED']}",
        module="paper_extract_agent.extract_review",
    )
    return {
        "source_file": str(target_file),
        "output_dir": str(doc_dir),
        "review_status": review_status,
        "review_issues": _collect_review_issues(evaluation_log),
        "reviewed_extraction": reviewed_extraction,
        "evaluation_log": evaluation_log,
    }


def _run_document_batch(
    goal: str,
    llm: Any,
    stage_dir: Path,
    documents_dir_name: str,
    schema: dict[str, Any],
    assets: dict[str, Any],
    target_files: list[Path],
    review_max_retries: int = 1,
    max_workers: int = 1,
    section_max_workers: int = 1,
    use_pdf_upload: bool = False,
    pdf_text_min_chars: int = 80,
    pdf_ocr_enabled: bool = False,
    llm_factory: Any | None = None,
    substage_llms: dict[str, Any] | None = None,
    skip_completed_documents: bool = False,
) -> list[dict[str, Any]]:
    """Run section-wise extract/review for a batch of target documents."""
    files = [Path(path) for path in target_files]
    if not files:
        return []

    if use_pdf_upload:
        llm_config = getattr(llm, "config", None)
        api_type = str(getattr(llm_config, "api_type", "") or "").strip().lower()
        use_responses_file_input = bool(getattr(llm_config, "use_responses_file_input", False))
        upload_supported = api_type == "gemini" or (api_type == "openai" and use_responses_file_input)
        print_event(
            f"document batch ({len(files)} file(s), documents_dir={documents_dir_name}): "
            f"use_pdf_upload={'supported' if upload_supported else 'unsupported -> local text extraction'}",
            module="paper_extract_agent.extract_review",
        )

    cached_results: list[dict[str, Any]] = []
    pending_files = files
    if skip_completed_documents:
        pending_files = []
        for path in files:
            cached = _load_completed_document_result(stage_dir, documents_dir_name, path)
            if cached is None:
                pending_files.append(path)
            else:
                cached_results.append(cached)
        if cached_results:
            print_event(
                f"extract_review resume: reused {len(cached_results)} completed document(s) from {stage_dir / documents_dir_name}",
                module="paper_extract_agent.extract_review",
            )
        if not pending_files:
            return sorted(cached_results, key=lambda item: item.get("source_file", ""))

    worker_count = max(1, int(max_workers))
    if worker_count == 1 or len(pending_files) == 1:
        results = []
        for doc_index, path in enumerate(pending_files, start=1):
            try:
                results.append(
                    _extract_and_review_one_file(
                        goal,
                        llm,
                        stage_dir,
                        documents_dir_name,
                        schema,
                        assets,
                        path,
                        review_max_retries=review_max_retries,
                        use_pdf_upload=use_pdf_upload,
                        pdf_text_min_chars=pdf_text_min_chars,
                        pdf_ocr_enabled=pdf_ocr_enabled,
                        section_max_workers=section_max_workers,
                        llm_factory=llm_factory,
                        substage_llms=substage_llms,
                        document_index=doc_index,
                        document_total=len(pending_files),
                    )
                )
            except Exception as exc:
                results.append(_record_failed_document(stage_dir, documents_dir_name, path, exc))
        return sorted([*cached_results, *results], key=lambda item: item.get("source_file", ""))

    results: list[dict[str, Any]] = []
    indexed_files = list(enumerate(pending_files, start=1))

    def run_one(doc_index: int, path: Path) -> dict[str, Any]:
        try:
            worker_llm = llm_factory() if callable(llm_factory) else _per_thread_llm(llm)
            return _extract_and_review_one_file(
                goal,
                worker_llm,
                stage_dir,
                documents_dir_name,
                schema,
                assets,
                path,
                review_max_retries=review_max_retries,
                use_pdf_upload=use_pdf_upload,
                pdf_text_min_chars=pdf_text_min_chars,
                pdf_ocr_enabled=pdf_ocr_enabled,
                section_max_workers=section_max_workers,
                llm_factory=llm_factory,
                substage_llms=substage_llms,
                document_index=doc_index,
                document_total=len(pending_files),
            )
        except Exception as exc:
            return _record_failed_document(stage_dir, documents_dir_name, path, exc)

    with ThreadPoolExecutor(max_workers=min(worker_count, len(pending_files))) as executor:
        futures = [executor.submit(run_one, doc_index, path) for doc_index, path in indexed_files]
        for future in as_completed(futures):
            results.append(future.result())
    return sorted([*cached_results, *results], key=lambda item: item.get("source_file", ""))


def _record_failed_document(
    stage_dir: Path,
    documents_dir_name: str,
    target_file: Path,
    exc: Exception,
) -> dict[str, Any]:
    """记录单个文档失败，保证批处理能继续处理其他文件。"""
    doc_dir = stage_dir / documents_dir_name / _safe_stem(target_file)
    doc_dir.mkdir(parents=True, exist_ok=True)
    error = f"{type(exc).__name__}: {exc}"
    evaluation_log = {
        "source_file": str(target_file),
        "source_sha256": hashlib.sha256(target_file.read_bytes()).hexdigest() if target_file and target_file.is_file() else "",
        "file_id": "",
        "document_error": error,
        "sections": {},
    }
    reviewed_extraction: dict[str, Any] = {}
    _finalize_extraction_outputs(doc_dir, reviewed_extraction)
    _write_json(doc_dir / "evaluation_log.json", evaluation_log)
    _append_evaluation_log(stage_dir / "file_eva.log", target_file, evaluation_log)
    print_event(
        f"document failed for {target_file.name}: {error}",
        level="ERROR",
        module="paper_extract_agent.extract_review",
    )
    return {
        "source_file": str(target_file),
        "output_dir": str(doc_dir),
        "review_status": "FAILED",
        "review_issues": [error],
        "reviewed_extraction": reviewed_extraction,
        "evaluation_log": evaluation_log,
    }


def _run_document_sections(
    goal: str,
    llm: Any,
    doc_dir: Path,
    schema: dict[str, Any],
    document_text: str,
    prompts: dict[str, Any],
    review_max_retries: int = 1,
    file_id: str = "",
    section_max_workers: int = 1,
    llm_factory: Any | None = None,
    substage_llms: dict[str, Any] | None = None,
) -> list[tuple[str, dict[str, Any]]]:
    """在单篇文档内部按 section 执行抽取；可配置 section 级并发。"""
    schema_items = list(schema.items())
    section_total = len(schema_items)
    if not schema_items:
        return []
    worker_count = max(1, int(section_max_workers or 1))

    def run_one(section_index: int, section_name: str, section_schema: dict[str, Any]) -> tuple[int, str, dict[str, Any]]:
        outer_attempts = max(2, int(review_max_retries) + 1)
        errors: list[str] = []
        section_result: dict[str, Any] | None = None
        for outer_attempt in range(outer_attempts):
            section_llm = llm_factory() if callable(llm_factory) and worker_count > 1 else llm
            try:
                section_result = _extract_review_section(
                    goal,
                    section_llm,
                    doc_dir,
                    section_name,
                    section_schema,
                    document_text,
                    prompts,
                    review_max_retries=review_max_retries,
                    file_id=file_id,
                    section_index=section_index,
                    section_total=section_total,
                    substage_llms=substage_llms,
                )
                break
            except Exception as exc:
                error = f"{type(exc).__name__}: {exc}"
                errors.append(error)
                if outer_attempt < outer_attempts - 1:
                    delay = _section_exception_retry_delay(error, outer_attempt)
                    print_event(
                        f"section {section_index}/{section_total} exception retry "
                        f"{outer_attempt + 1}/{outer_attempts - 1}: {section_name} "
                        f"wait={delay:.1f}s {error}",
                        level="WARNING",
                        module="paper_extract_agent.extract_review",
                    )
                    time.sleep(delay)
                    continue
                section_result = _record_failed_section(
                    doc_dir,
                    section_name,
                    section_index,
                    section_total,
                    exc,
                    errors=errors,
                )
        if section_result is None:
            section_result = _record_failed_section(
                doc_dir,
                section_name,
                section_index,
                section_total,
                RuntimeError("section execution produced no result"),
                errors=errors,
            )
        return section_index, section_name, section_result

    if worker_count == 1 or len(schema_items) == 1:
        return [
            (section_name, result)
            for _section_index, section_name, result in (
                run_one(index, name, section_schema)
                for index, (name, section_schema) in enumerate(schema_items, start=1)
            )
        ]

    results: list[tuple[int, str, dict[str, Any]]] = []
    with ThreadPoolExecutor(max_workers=min(worker_count, len(schema_items))) as executor:
        futures = [
            executor.submit(run_one, index, name, section_schema)
            for index, (name, section_schema) in enumerate(schema_items, start=1)
        ]
        for future in as_completed(futures):
            results.append(future.result())
    return [(section_name, result) for _index, section_name, result in sorted(results, key=lambda item: item[0])]


def _record_failed_section(
    doc_dir: Path,
    section_name: str,
    section_index: int,
    section_total: int,
    exc: Exception,
    errors: list[str] | None = None,
) -> dict[str, Any]:
    """记录单个 section 失败，保证同一文档其它 section 可以继续完成。"""
    error = f"{type(exc).__name__}: {exc}"
    label = f"section {section_index}/{section_total}"
    section_dir = doc_dir / "sections" / _safe_name(section_name)
    section_dir.mkdir(parents=True, exist_ok=True)
    all_errors = list(errors or [error])
    evaluation = {
        "final_verdict": "FAILED",
        "attempts": [
            {
                "attempt": index,
                "verdict": "FAILED",
                "issues": [item],
                "error_hints": "",
                "evaluation": item,
            }
            for index, item in enumerate(all_errors)
        ],
    }
    _write_json(section_dir / "section_failed.json", {"section_name": section_name, "error": error, "errors": all_errors})
    print_event(
        f"{label} failed: {section_name} {error}",
        level="ERROR",
        module="paper_extract_agent.extract_review",
    )
    return {"value": {}, "evaluation": evaluation}


def _section_exception_retry_delay(error: str, attempt_index: int) -> float:
    """给 section 级异常重试加退避，429/overload 等服务端限流等待更久。"""
    normalized = error.lower()
    if (
        "429" in normalized
        or "ratelimit" in normalized
        or "too many requests" in normalized
        or "toomanyrequests" in normalized
        or "serveroverloaded" in normalized
        or "overload" in normalized
    ):
        return min(120.0, 30.0 * (2 ** attempt_index))
    return min(20.0, 3.0 * (2 ** attempt_index))


def _extract_review_section(
    goal: str,
    llm: Any,
    doc_dir: Path,
    section_name: str,
    section_schema: dict[str, Any],
    document_text: str,
    prompts: dict[str, Any],
    review_max_retries: int = 1,
    file_id: str = "",
    section_index: int = 1,
    section_total: int = 1,
    substage_llms: dict[str, Any] | None = None,
    initial_retry_hint: str = "",
) -> dict[str, Any]:
    """对一个 schema section 执行 candidate、resolve、review，必要时重抽。

    ``initial_retry_hint`` 让外部 review（例如 standalone review 判 MAJOR_ERROR 后触发重抽）
    能把上一轮的具体问题传进来，避免重抽从空白 hint 起步、重复同样的错误。
    """
    label = f"section {section_index}/{section_total}"
    print_event(
        f"{label} started: {section_name}",
        module="paper_extract_agent.extract_review",
    )
    section_dir = doc_dir / "sections" / _safe_name(section_name)
    section_dir.mkdir(parents=True, exist_ok=True)
    attempts = []
    retry_hint = str(initial_retry_hint or "")
    resolved_value: Any = None
    final_verdict = "UNKNOWN"
    # 即使配置为 0，也至少给非法 JSON/重大错误一次自我修复机会。
    max_attempts = max(2, int(review_max_retries) + 1)

    for attempt in range(max_attempts):
        candidate_prompt = (
            "Extract evidence candidates for one schema section.\n\n"
            f"Goal:\n{goal}\n\n"
            f"Section name:\n{section_name}\n\n"
            f"Section schema:\n{json.dumps({section_name: section_schema}, ensure_ascii=False, indent=2)}\n\n"
            f"Document:\n{document_text}\n\n"
            f"Candidate instruction:\n{prompts.get('candidate_prompt', '')}\n\n"
            f"Retry hints:\n{retry_hint}\n\n"
            "Return ONLY JSON mapping sub-field names to evidence arrays."
        )
        raw_candidate = _generate_document_bound_text(
            _substage_llm(substage_llms, "candidate", llm),
            candidate_prompt,
            file_id,
            json_mode=True,
        )
        candidates = _parse_strict_object(raw_candidate)
        # candidate raw 永远先落盘,后续无论失败/成功都不重写,只追加 resolve/review。
        _write_text(section_dir / f"candidate_{attempt}.raw.txt", raw_candidate)
        if candidates is None:
            issue = f"candidate JSON parse failed on attempt {attempt}"
            _write_json(section_dir / f"candidate_{attempt}.json", {"parse_error": issue, "raw_text": raw_candidate})
            attempts.append(
                {
                    "attempt": attempt,
                    "verdict": "MAJOR_ERROR",
                    "issues": [issue],
                    "error_hints": "Return ONLY a valid JSON object for evidence candidates.",
                    "evaluation": issue,
                }
            )
            final_verdict = "MAJOR_ERROR"
            retry_hint = "Previous candidate output was not valid JSON. Return ONLY a valid JSON object."
            if attempt < max_attempts - 1:
                continue
            break
        _write_json(section_dir / f"candidate_{attempt}.json", candidates)
        print_event(
            f"{label} candidate done: {section_name}",
            module="paper_extract_agent.extract_review",
        )

        resolve_prompt = (
            "Resolve one schema section from evidence candidates.\n\n"
            f"Goal:\n{goal}\n\n"
            f"Section name:\n{section_name}\n\n"
            f"Section schema:\n{json.dumps({section_name: section_schema}, ensure_ascii=False, indent=2)}\n\n"
            f"Evidence candidates:\n{json.dumps(candidates, ensure_ascii=False, indent=2)}\n\n"
            f"Resolve instruction:\n{prompts.get('resolve_prompt', '')}\n\n"
            f"Retry hints:\n{retry_hint}\n\n"
            f"Return ONLY JSON shaped as {{\"{section_name}\": {{...}}}}."
        )
        raw_resolve = generate_text(_substage_llm(substage_llms, "resolve", llm), resolve_prompt, json_mode=True)
        resolved_object = _parse_strict_object(raw_resolve)
        _write_text(section_dir / f"resolve_{attempt}.raw.txt", raw_resolve)
        if resolved_object is None:
            issue = f"resolve JSON parse failed on attempt {attempt}"
            _write_json(section_dir / f"resolved_{attempt}.json", {"parse_error": issue, "raw_text": raw_resolve})
            attempts.append(
                {
                    "attempt": attempt,
                    "verdict": "MAJOR_ERROR",
                    "issues": [issue],
                    "error_hints": f'Return ONLY valid JSON shaped as {{"{section_name}": {{...}}}}.',
                    "evaluation": issue,
                }
            )
            final_verdict = "MAJOR_ERROR"
            retry_hint = "Previous resolve output was not valid JSON. Return ONLY a valid section JSON object."
            if attempt < max_attempts - 1:
                continue
            break
        resolved_value = resolved_object.get(section_name, resolved_object)
        _write_json(section_dir / f"resolved_{attempt}.json", {section_name: resolved_value})
        print_event(
            f"{label} resolve done: {section_name}",
            module="paper_extract_agent.extract_review",
        )

        review_prompt = (
            "Review one extracted schema section.\n\n"
            f"Goal:\n{goal}\n\n"
            f"Section name:\n{section_name}\n\n"
            f"Section schema:\n{json.dumps({section_name: section_schema}, ensure_ascii=False, indent=2)}\n\n"
            f"Extracted section:\n{json.dumps({section_name: resolved_value}, ensure_ascii=False, indent=2)}\n\n"
            f"Document:\n{document_text}\n\n"
            f"Review instruction:\n{prompts.get('review_prompt', '')}\n\n"
            "Return ONLY JSON with verdict, issues, fixed_json, error_hints, evaluation. "
            "verdict must be PASS, MINOR_FIX, or MAJOR_ERROR."
        )
        raw_review = _generate_document_bound_text(
            _substage_llm(substage_llms, "review", llm),
            review_prompt,
            file_id,
            json_mode=True,
        )
        review = _parse_strict_object(raw_review)
        if review is None:
            review = {
                "issues": ["review JSON parse failed"],
                "error_hints": "Return ONLY valid review JSON.",
                "evaluation": "review parse failed",
            }
            verdict = "MAJOR_ERROR"
        else:
            verdict = str(review.get("verdict", review.get("status", ""))).upper()
        if verdict not in {"PASS", "MINOR_FIX", "MAJOR_ERROR"}:
            review.setdefault("issues", []).append(f"invalid review verdict: {verdict or '<missing>'}")
            review["error_hints"] = "Return verdict as PASS, MINOR_FIX, or MAJOR_ERROR."
            review["evaluation"] = "review verdict invalid"
            verdict = "MAJOR_ERROR"

        _write_text(section_dir / f"review_{attempt}.raw.txt", raw_review)
        _write_json(section_dir / f"review_{attempt}.json", review)

        attempts.append(
            {
                "attempt": attempt,
                "verdict": verdict,
                "issues": review.get("issues", []),
                "error_hints": review.get("error_hints", ""),
                "evaluation": review.get("evaluation", ""),
            }
        )

        final_verdict = verdict
        print_event(
            f"{label} review done: {section_name} verdict={verdict} attempts={attempt + 1}",
            module="paper_extract_agent.extract_review",
        )
        if verdict == "PASS":
            break
        if verdict == "MINOR_FIX":
            fixed = review.get("fixed_json")
            if isinstance(fixed, dict) and fixed:
                resolved_value = fixed.get(section_name, fixed)
            break
        retry_hint = _build_retry_hint(review)
        if attempt >= max_attempts - 1:
            break

    return {
        "value": resolved_value,
        "evaluation": {
            "final_verdict": final_verdict,
            "attempts": attempts,
        },
    }


def _review_existing_section(
    llm: Any,
    doc_dir: Path,
    section_name: str,
    section_schema: dict[str, Any],
    extracted_value: Any,
    document_text: str,
    prompts: dict[str, Any],
    review_max_retries: int = 1,
) -> dict[str, Any]:
    """对已有抽取结果执行 section 级 review，不重新做 candidate/resolve。"""
    section_dir = doc_dir / "sections" / _safe_name(section_name)
    section_dir.mkdir(parents=True, exist_ok=True)
    attempts = []
    current_value = extracted_value
    final_verdict = "UNKNOWN"
    retry_hint = ""
    # standalone review 或普通 review 都至少重试一次，避免非法 JSON 被单次输出卡死。
    max_attempts = max(2, int(review_max_retries) + 1)
    for attempt in range(max_attempts):
        review_prompt = (
            "Review one existing extracted schema section.\n\n"
            f"Section name:\n{section_name}\n\n"
            f"Section schema:\n{json.dumps({section_name: section_schema}, ensure_ascii=False, indent=2)}\n\n"
            f"Extracted section:\n{json.dumps({section_name: current_value}, ensure_ascii=False, indent=2)}\n\n"
            f"Document:\n{document_text}\n\n"
            f"Review instruction:\n{prompts.get('review_prompt', '')}\n\n"
            f"Retry hints:\n{retry_hint}\n\n"
            "Return ONLY JSON with verdict, issues, fixed_json, error_hints, evaluation. "
            "verdict must be PASS, MINOR_FIX, or MAJOR_ERROR."
        )
        raw_review = _generate_document_bound_text(llm, review_prompt, json_mode=True)
        review = _parse_strict_object(raw_review)
        if review is None:
            review = {
                "issues": ["review JSON parse failed"],
                "error_hints": "Return ONLY valid review JSON.",
                "evaluation": "review parse failed",
            }
            verdict = "MAJOR_ERROR"
        else:
            verdict = str(review.get("verdict", review.get("status", ""))).upper()
        if verdict not in {"PASS", "MINOR_FIX", "MAJOR_ERROR"}:
            review.setdefault("issues", []).append(f"invalid review verdict: {verdict or '<missing>'}")
            review["error_hints"] = "Return verdict as PASS, MINOR_FIX, or MAJOR_ERROR."
            review["evaluation"] = "review verdict invalid"
            verdict = "MAJOR_ERROR"
        _write_text(section_dir / f"review_{attempt}.raw.txt", raw_review)
        _write_json(section_dir / f"review_{attempt}.json", review)
        attempts.append(
            {
                "attempt": attempt,
                "verdict": verdict,
                "issues": review.get("issues", []),
                "error_hints": review.get("error_hints", ""),
                "evaluation": review.get("evaluation", ""),
            }
        )
        final_verdict = verdict
        if verdict == "PASS":
            break
        if verdict == "MINOR_FIX":
            fixed = review.get("fixed_json")
            if isinstance(fixed, dict) and fixed:
                current_value = fixed.get(section_name, fixed)
            break
        retry_hint = _build_retry_hint(review)
        if attempt >= max_attempts - 1:
            break
    return {
        "value": current_value,
        "evaluation": {
            "final_verdict": final_verdict,
            "attempts": attempts,
        },
    }


def _schema_subset(schema: dict[str, Any], section_count: int) -> dict[str, Any]:
    """优化样本只取前 N 个 schema section；N<=0 时使用完整 schema。"""
    count = int(section_count or 0)
    if count <= 0:
        return schema
    return dict(list(schema.items())[:count])


def _upload_document_if_supported(llm: Any, target_file: Path) -> str:
    """按配置要求上传文件；如果当前配置不支持直接上传则返回空串走本地文本抽取。"""
    llm_config = getattr(llm, "config", None)
    api_type = str(getattr(llm_config, "api_type", "") or "").strip().lower()
    use_responses_file_input = bool(getattr(llm_config, "use_responses_file_input", False))
    can_direct_upload = api_type == "gemini" or (api_type == "openai" and use_responses_file_input)
    if not can_direct_upload:
        return ""
    uploader = getattr(llm, "upload_pdf_and_wait", None)
    if callable(uploader):
        return str(uploader(str(target_file)) or "")
    raise RuntimeError("use_pdf_upload=true requires llm.upload_pdf_and_wait(pdf_path)")


def _generate_document_bound_text(llm: Any, prompt: str, file_id: str = "", json_mode: bool = False) -> str:
    """有 file_id 时走文件上下文生成，否则走普通文本生成。"""
    if not file_id:
        return generate_text(llm, prompt, json_mode=json_mode)
    generator = getattr(llm, "generate_with_file", None)
    if callable(generator):
        return str(call_with_supported_kwargs(generator, file_id, prompt, json_mode=json_mode) or "")
    multi_generator = getattr(llm, "generate_with_files", None)
    if callable(multi_generator):
        return str(call_with_supported_kwargs(multi_generator, [file_id], prompt, json_mode=json_mode) or "")
    raise RuntimeError("use_pdf_upload=true requires llm.generate_with_file(...) or llm.generate_with_files(...)")


def _overall_review_status(evaluation_log: dict[str, Any]) -> str:
    """根据 section verdict 汇总文档级状态。"""
    if evaluation_log.get("document_error"):
        # Whole-document failure (e.g. _record_failed_document) leaves no
        # sections; the in-memory payload marks it FAILED, so the durable
        # evaluation_log must be read back as FAILED too — otherwise resume
        # would treat a crashed document as a completed cache and silently
        # reuse an empty extraction.
        return "FAILED"
    verdicts = [
        section.get("final_verdict", "UNKNOWN")
        for section in evaluation_log.get("sections", {}).values()
        if isinstance(section, dict)
    ]
    if not verdicts:
        return "UNKNOWN"
    if any(verdict == "FAILED" for verdict in verdicts):
        return "FAILED"
    if any(verdict == "MAJOR_ERROR" for verdict in verdicts):
        return "MAJOR_ERROR"
    if any(verdict == "MINOR_FIX" for verdict in verdicts):
        return "MINOR_FIX"
    if all(verdict == "PASS" for verdict in verdicts):
        return "PASS"
    return "UNKNOWN"


def _count_section_verdicts(evaluation_log: dict[str, Any]) -> dict[str, int]:
    """统计文档内各类 section verdict，供中等详细度日志汇总使用。"""
    counts = {"PASS": 0, "MINOR_FIX": 0, "MAJOR_ERROR": 0, "FAILED": 0, "UNKNOWN": 0}
    sections = evaluation_log.get("sections", {})
    if not isinstance(sections, dict):
        return counts
    for section in sections.values():
        verdict = "UNKNOWN"
        if isinstance(section, dict):
            verdict = str(section.get("final_verdict", "UNKNOWN")).upper()
        if verdict not in counts:
            verdict = "UNKNOWN"
        counts[verdict] += 1
    return counts


def _collect_review_issues(evaluation_log: dict[str, Any]) -> list[str]:
    """汇总所有 section review issue，方便上层 judge 看见问题。"""
    issues: list[str] = []
    for section_name, section in evaluation_log.get("sections", {}).items():
        for attempt in section.get("attempts", []):
            for issue in attempt.get("issues", []) or []:
                issues.append(f"{section_name}: {issue}")
    return issues


def _build_retry_hint(review: dict[str, Any]) -> str:
    """把 review 的 issues + error_hints + evaluation 合成给重抽用的 retry_hint。

    只传 error_hints 时，模型只知道"该往哪改"却不知道"具体哪里错了"，
    重抽容易重复同样的 MAJOR_ERROR。这里把 review 产出的三类信息都拼进去，
    让重抽既看到具体问题，也看到修复指导。
    """
    if not isinstance(review, dict):
        return ""
    parts: list[str] = []
    issues = review.get("issues", [])
    if isinstance(issues, list) and issues:
        joined = "; ".join(str(item) for item in issues if str(item).strip())
        if joined:
            parts.append(f"Previous issues: {joined}")
    error_hints = str(review.get("error_hints", "") or "").strip()
    if error_hints:
        parts.append(f"Fix guidance: {error_hints}")
    evaluation = str(review.get("evaluation", "") or "").strip()
    if evaluation:
        parts.append(f"Evaluation: {evaluation}")
    return "\n".join(parts)



def _judge_extract_review(
    goal: str,
    llm: Any,
    assets: dict[str, Any],
    schema: dict[str, Any],
    documents: list[dict[str, Any]],
    textgrad_artifact_mode: str = "full_section",
) -> str:
    """评价当前 extract/review 候选，作为下一轮 prompt 改写依据。"""
    document_artifact = _documents_artifact_for_textgrad(documents, textgrad_artifact_mode)
    prompt = (
        "Judge this extract_review candidate against the runtime schema below.\n\n"
        f"Runtime schema contract:\n{json.dumps(assets['output_contract'], ensure_ascii=False, indent=2)}\n\n"
        f"Runtime schema sample:\n{json.dumps(schema, ensure_ascii=False, indent=2)}\n\n"
        f"Task goal:\n{goal}\n\n"
        f"Document artifact mode: {textgrad_artifact_mode}\n"
        f"Document artifact:\n{json.dumps(document_artifact, ensure_ascii=False, indent=2, default=str)}\n\n"
        "Return ONLY JSON with this exact schema:\n"
        "{\n"
        '  "score": <0.0-10.0 with one decimal place>,\n'
        '  "failure_modes": [<specific failure categories observed in the extraction>],\n'
        '  "prompt_revision_instructions": [\n'
        "    <concrete, actionable instructions for rewriting the extract_review prompts "
        "(candidate_prompt, resolve_prompt, or review_prompt) to fix the observed failures. "
        "Each instruction must start with which prompt key it targets and what to change. "
        "Example: 'In candidate_prompt, add a requirement to extract all numeric values with "
        "their units from tables.' "
        "Do not evaluate the artifact here; describe what the prompt must say differently.>\n"
        "  ],\n"
        '  "do_not_change": [<parts of the prompts that are working well and must be preserved>],\n'
        '  "risk_if_revised": [<risks if prompt_revision_instructions are followed naively>]\n'
        "}\n\n"
        "Scoring: score from 0.0 to 10.0 with ONE decimal place (e.g. 7.5, 8.0, 4.5). "
        "10.0 means flawless extraction; 0.0 means completely unusable. "
        "Use the full range and the decimal granularity: 0.0-3.0 unusable, 4.0-5.0 partial, "
        "6.0-7.0 acceptable, 8.0-9.0 strong, 10.0 exceptional."
        f"{_JUDGE_STRICTNESS_CLAUSE}"
    )
    return generate_text(llm, prompt, system_prompt=_normalize_extract_review_judge_rubric(assets.get("judge_rubric", "")), json_mode=True)


def _normalize_extract_review_judge_rubric(rubric: Any) -> str:
    """Pass-through normalize for extract_review judge rubric."""
    return str(rubric or "").strip()


def _judge_extract_review_single(
    goal: str,
    llm: Any,
    assets: dict[str, Any],
    schema: dict[str, Any],
    single_doc: dict[str, Any],
    textgrad_artifact_mode: str = "full_section",
) -> str:
    """Per-document variant of ``_judge_extract_review`` for batch loss mode.

    Judges a single document so each sample PDF contributes its own loss term
    to the TextGrad ``tg.sum`` multi-loss aggregation (matches the original
    TextGrad paper's batch optimization: forward N instances → N losses →
    ``tg.sum`` → one ``step`` with concatenated gradients).
    """
    return _judge_extract_review(
        goal,
        llm,
        assets,
        schema,
        [single_doc],
        textgrad_artifact_mode,
    )



def _judge_documents_individually(
    goal: str,
    llm: Any,
    assets: dict[str, Any],
    schema: dict[str, Any],
    documents: list[dict[str, Any]],
    textgrad_artifact_mode: str = "full_section",
    max_workers: int = 1,
    substage_llms: dict[str, Any] | None = None,
) -> tuple[list[str], list[float]]:
    """Judge each document independently and in parallel.

    Returns (feedbacks, scores) aligned to ``documents`` order. A failed
    judge call yields an empty feedback and score -1.0. Reused by the
    forward validation scoring path and the final-rubric rejudge path so
    validation/train docs are scored consistently. Mirrors the forward
    batch-loss judge pattern (per-thread LLM clone + ThreadPoolExecutor).
    """
    feedbacks: list[str] = [""] * len(documents)
    scores: list[float] = [-1.0] * len(documents)
    if not documents:
        return feedbacks, scores
    judge_stage_llm = _substage_llm(substage_llms, "judge", llm)

    def _judge_one(idx: int, doc: dict[str, Any]) -> tuple[int, str, float]:
        thread_llm = _per_thread_llm(judge_stage_llm)
        fb = _judge_extract_review_single(goal, thread_llm, assets, schema, doc, textgrad_artifact_mode)
        return idx, fb, _parse_score(fb)

    worker_count = min(max_workers if max_workers > 1 else 4, len(documents))
    if worker_count > 1:
        with ThreadPoolExecutor(max_workers=worker_count) as executor:
            futures = {executor.submit(_judge_one, i, doc): i for i, doc in enumerate(documents)}
            for future in as_completed(futures):
                i, fb, s = future.result()
                feedbacks[i] = fb
                if s >= 0:
                    scores[i] = s
    else:
        for i, doc in enumerate(documents):
            _, fb, s = _judge_one(i, doc)
            feedbacks[i] = fb
            if s >= 0:
                scores[i] = s
    return feedbacks, scores


def _validation_is_complete(step: dict[str, Any]) -> bool:
    """Return whether a validation-configured step scored every held-out document."""
    if str(step.get("selection_score_source", "train")) != "validation":
        return True
    expected = [str(label) for label in step.get("validation_expected_document_labels", [])]
    details = step.get("validation_per_doc_details")
    if not expected or not isinstance(details, list) or len(details) != len(expected):
        return False
    if [str(item.get("doc", "")) for item in details if isinstance(item, dict)] != expected:
        return False
    try:
        score = step.get("validation_score")
        return (
            score is not None
            and float(score) >= 0
            and all(
                isinstance(item, dict)
                and item.get("score") is not None
                and float(item["score"]) >= 0
                for item in details
            )
        )
    except (TypeError, ValueError):
        return False


def _validation_eligible_steps(steps: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Filter candidates that may participate in held-out selection."""
    eligible = [step for step in steps if _validation_is_complete(step)]
    if not eligible:
        labels = next(
            (step.get("validation_expected_document_labels", []) for step in steps if step.get("selection_score_source") == "validation"),
            [],
        )
        raise RuntimeError(
            "No extract_review checkpoint completed held-out validation for every configured document "
            f"({labels or 'validation set unavailable'}). Resume or retry validation; "
            "train scores cannot select best/final when validation is configured."
        )
    return eligible


def _selection_score(step: dict[str, Any]) -> float:
    """Score used for selection, never falling back from held-out validation."""
    if str(step.get("selection_score_source", "train")) == "validation":
        if not _validation_is_complete(step):
            return -1.0
        return float(step["validation_score"])
    return float(step.get("score", -1.0))


def _select_best_step(steps: list[dict[str, Any]]) -> dict[str, Any]:
    """选择分数最高的候选;并列时选最早出现的（和 final 错开）。"""
    if not steps:
        raise ValueError("optimization produced no extract_review candidates")
    candidates = _validation_eligible_steps(steps) if any(
        step.get("selection_score_source") == "validation" for step in steps
    ) else steps
    return max(enumerate(candidates), key=lambda item: (_selection_score(item[1]), -item[0]))[1]


def _rejudge_steps_under_final_rubric(
    steps: list[dict[str, Any]],
    llm: Any,
    final_rubric: str,
    goal: str,
    schema: dict[str, Any],
    textgrad_artifact_mode: str = "full_section",
    substage_llms: dict[str, Any] | None = None,
    rejudge_train: bool = True,
) -> None:
    """用同一份最终 rubric 重新给所有历史 step 打分,消除 dynamic judge 累积偏差。

    dynamic_judge 每轮追加 rubric,导致早期 step 在宽松 rubric 下打分、后期 step
    在累积严苛 rubric 下打分,score 之间不可比——best 几乎总是第 1 轮,TextGrad
    的优化成果在 score 上体现不出来。这里在循环结束后,用最后一份 rubric 把每个
    step 的 documents 重新判一遍,把 ``score`` 更新为 rejudged 分数,原始分数保留
    在 ``raw_score`` 供审计。打分失败的 step 沿用原分。

    Per-doc scoring: each step is scored against every sample document in
    parallel (ThreadPoolExecutor) and the per-doc scores are averaged. This
    keeps rejudge aligned with the batch-loss forward judge's per-document
    evaluation instead of a single aggregate call.

    只在 dynamic_judge 开启且 step 数 > 1 时调用(否则 rubric 没有累积漂移)。
    """
    if len(steps) <= 1 and not any(step.get("validation_documents") for step in steps):
        return
    final_rubric_normalized = str(_normalize_extract_review_judge_rubric(final_rubric))
    has_validation = any(step.get("validation_documents") for step in steps)

    print_event(
        f"extract_review rejudge: {len(steps)} step(s), "
        f"{len(steps[0].get('documents') or [])} train doc(s) each"
        + (f", validation docs present" if has_validation else ""),
        module="paper_extract_agent.extract_review",
    )

    for sidx, step in enumerate(steps):
        raw_score = float(step.get("score", -1.0))
        step["raw_score"] = raw_score
        assets = dict(step.get("assets") or {})
        assets["judge_rubric"] = final_rubric_normalized

        # Train docs: rejudge for auditability when dynamic judge drifted.
        documents = step.get("documents")
        if rejudge_train and isinstance(documents, list) and documents:
            feedbacks, scores = _judge_documents_individually(
                goal, llm, assets, schema, documents,
                textgrad_artifact_mode=textgrad_artifact_mode,
                max_workers=4, substage_llms=substage_llms,
            )
            valid_scores = [s for s in scores if s >= 0]
            if valid_scores:
                rejudged = sum(valid_scores) / len(valid_scores)
                step["rejudge_feedback"] = "\n\n---\n\n".join(fb for fb in feedbacks if fb)
                step["rejudge_per_doc_scores"] = valid_scores
                step["score"] = rejudged
                print_event(
                    f"extract_review rejudge step {sidx + 1}/{len(steps)} train: "
                    f"per_doc_scores={[round(s, 2) for s in valid_scores]} mean={round(rejudged, 2)}",
                    module="paper_extract_agent.extract_review",
                )

        # Validation docs: rejudge under the same final rubric so selection is
        # not biased by per-iteration rubric drift. validation_score drives
        # best/final selection when validation is configured.
        validation_documents = step.get("validation_documents")
        if isinstance(validation_documents, list) and validation_documents:
            expected_labels = [str(label) for label in step.get("validation_expected_document_labels", [])]
            if not expected_labels:
                expected_labels = [Path(doc.get("source_file", "")).stem for doc in validation_documents]
            documents_by_label = {
                Path(doc.get("source_file", "")).stem: doc
                for doc in validation_documents
            }
            judged_documents = [documents_by_label[label] for label in expected_labels if label in documents_by_label]
            step["validation_expected_document_labels"] = expected_labels
            raw_validation_score = step.get("validation_score")
            step["raw_validation_score"] = raw_validation_score
            v_feedbacks, judged_scores = _judge_documents_individually(
                goal, llm, assets, schema, judged_documents,
                textgrad_artifact_mode=textgrad_artifact_mode,
                max_workers=4, substage_llms=substage_llms,
            )
            scores_by_label = {
                Path(doc.get("source_file", "")).stem: judged_scores[index]
                for index, doc in enumerate(judged_documents)
                if index < len(judged_scores)
            }
            details = [
                {
                    "doc": label,
                    "score": scores_by_label.get(label) if scores_by_label.get(label, -1.0) >= 0 else None,
                    "status": "scored" if scores_by_label.get(label, -1.0) >= 0 else "failed",
                    "error": "" if scores_by_label.get(label, -1.0) >= 0 else (
                        "validation document extraction missing" if label not in documents_by_label
                        else "validation judge returned no valid score"
                    ),
                }
                for label in expected_labels
            ]
            step["validation_rejudge_feedback"] = "\n\n---\n\n".join(fb for fb in v_feedbacks if fb)
            step["validation_per_doc_details"] = details
            step["validation_expected_document_count"] = len(expected_labels)
            step["validation_scored_document_count"] = sum(detail["status"] == "scored" for detail in details)
            complete = len(details) == len(expected_labels) and all(
                detail["status"] == "scored" for detail in details
            )
            step["validation_complete"] = complete
            if complete:
                validation_scores = [float(detail["score"]) for detail in details]
                step["validation_rejudge_per_doc_scores"] = validation_scores
                step["validation_score"] = sum(validation_scores) / len(validation_scores)
                print_event(
                    f"extract_review rejudge step {sidx + 1}/{len(steps)} validation complete: "
                    f"per_doc_scores={[round(s, 2) for s in validation_scores]} mean={round(float(step['validation_score']), 2)}",
                    module="paper_extract_agent.extract_review",
                )
            else:
                step["validation_score"] = None
                print_event(
                    f"extract_review rejudge step {sidx + 1}/{len(steps)} validation incomplete: "
                    f"{step['validation_scored_document_count']}/{step['validation_expected_document_count']} scored; "
                    "checkpoint is ineligible for held-out selection",
                    level="WARNING",
                    module="paper_extract_agent.extract_review",
                )
    _recompute_crash_flags(steps)
    scores = [_selection_score(s) for s in steps]
    raw_scores = [float(s.get("raw_score", s.get("score", -1.0))) for s in steps]
    print_event(
        f"extract_review rejudge under final rubric complete. "
        f"raw_scores={[round(x, 2) for x in raw_scores]} -> "
        f"selection_scores={[round(x, 2) for x in scores]}",
        module="paper_extract_agent.extract_review",
    )


def _final_step_after_crash_rollback(steps: list[dict[str, Any]], best: dict[str, Any]) -> dict[str, Any]:
    """Pick the `final` checkpoint after applying the score-crash rollback.

    Walk backwards from the last step and return the most recent step that was
    NOT rejected as a score crash. This preserves the latest non-crashed
    optimization progress instead of jumping back to the global best. If every
    step was rejected as a crash, fall back to `best` so final is never worse
    than best.
    """
    if not steps:
        raise ValueError("optimization produced no extract_review candidates")
    candidates = _validation_eligible_steps(steps) if any(
        step.get("selection_score_source") == "validation" for step in steps
    ) else steps
    for step in reversed(candidates):
        if not step.get("rejected_crash"):
            if step is not steps[-1]:
                print_event(
                    "extract_review final step was a score-crash; final checkpoint rolls back to "
                    f"the most recent non-crashed step (index {step.get('index')})",
                    level="WARNING",
                    module="paper_extract_agent.extract_review",
                )
            return step
    print_event(
        "extract_review all steps were score-crashes; final checkpoint falls back to best step",
        level="WARNING",
        module="paper_extract_agent.extract_review",
    )
    return best


def _documents_summary(documents: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """把完整文档抽取结果压成轻量摘要,只保留 verdict 与关键指标。

    完整 documents 包含每个 section 的全部 extracted JSON + evaluation_log
    (含所有 attempts 的 issues/hints),在 TextGrad optimizer.step() 全量拼装
    时轻松突破 1M token 的模型上下文上限。这里只保留每篇文档的 source_file、
    review_status、section verdict 汇总和 review issues,把 token 开销压到
    原来的 ~5% 以内,同时保留 judge 信号。
    """
    summary: list[dict[str, Any]] = []
    for doc in documents:
        if not isinstance(doc, dict):
            continue
        evaluation = doc.get("evaluation_log", {})
        sections = evaluation.get("sections", {}) if isinstance(evaluation, dict) else {}
        section_verdicts: dict[str, str] = {}
        for section_name, section in sections.items():
            if isinstance(section, dict):
                section_verdicts[section_name] = str(section.get("final_verdict", "UNKNOWN"))
        summary.append({
            "source_file": doc.get("source_file", ""),
            "review_status": doc.get("review_status", "UNKNOWN"),
            "section_verdicts": section_verdicts,
            "review_issues": doc.get("review_issues", []),
        })
    return summary


def _documents_artifact_for_textgrad(documents: list[dict[str, Any]], mode: str) -> Any:
    """按配置选择进入 TextGrad loss / judge 的 sample section artifact 详细程度。"""
    normalized = str(mode or "summary").strip().lower()
    if normalized == "summary":
        return _documents_summary(documents)
    if normalized == "compact_full":
        return _compact_json_value(documents, max_string_chars=1200, max_list_items=30, max_depth=8)
    if normalized == "full_section":
        return documents
    raise ValueError("textgrad_artifact_mode must be 'summary', 'compact_full', or 'full_section'")


def _compact_json_value(
    value: Any,
    max_string_chars: int,
    max_list_items: int,
    max_depth: int,
) -> Any:
    """递归压缩 JSON-like artifact，保留结构并裁剪长文本。"""
    if max_depth <= 0:
        return "... [truncated: max depth reached]"
    if isinstance(value, str):
        return _truncate_text(value, max_string_chars)
    if isinstance(value, (int, float, bool)) or value is None:
        return value
    if isinstance(value, list):
        compact_items = [
            _compact_json_value(item, max_string_chars, max_list_items, max_depth - 1)
            for item in value[:max_list_items]
        ]
        if len(value) > max_list_items:
            compact_items.append(f"... [truncated list: {len(value) - max_list_items} more items]")
        return compact_items
    if isinstance(value, dict):
        compact: dict[str, Any] = {}
        for key, item in value.items():
            key_text = str(key)
            if _is_noisy_artifact_key(key_text):
                compact[key_text] = "... [omitted long raw text for compact_full mode]"
            else:
                compact[key_text] = _compact_json_value(item, max_string_chars, max_list_items, max_depth - 1)
        return compact
    return str(value)


def _is_noisy_artifact_key(key: str) -> bool:
    """识别 compact_full 中应省略的超长原文类字段。"""
    lowered = key.lower()
    noisy_markers = ("raw_text", "full_text", "document_text", "pdf_text", "source_text", "page_text")
    return any(marker in lowered for marker in noisy_markers)


def _truncate_text(text: str, max_chars: int) -> str:
    """裁剪进入 judge/rubric 更新的长文本，避免优化反馈链路爆上下文。"""
    text = str(text or "")
    if len(text) <= max_chars:
        return text
    return text[:max_chars] + "\n... [truncated for optimization feedback]"


def _normalize_target_run_mode(value: str) -> str:
    """校验 optimized extract/review 结束后运行哪些 target 抽取。"""
    normalized = str(value or "both").strip().lower()
    if normalized not in {"final", "best", "both"}:
        raise ValueError("target_run_mode must be 'final', 'best', or 'both'")
    return normalized


def _load_reused_extract_review_assets(directory: Path, schema: dict[str, Any]) -> dict[str, Any]:
    """读取已优化的 extract_review assets，并确认 schema 未变。"""
    assets_path = directory / "assets.json"
    schema_path = directory / "schema.input.json"
    if not assets_path.exists():
        raise ValueError(f"missing reusable assets: {assets_path}")
    if not schema_path.exists():
        raise ValueError(f"missing reusable schema.input.json: {schema_path}")
    assets = json.loads(assets_path.read_text(encoding="utf-8"))
    saved_schema = normalize_schema(json.loads(schema_path.read_text(encoding="utf-8")))
    if saved_schema != normalize_schema(schema):
        raise ValueError(f"reusable extract_review assets do not match current schema: {directory}")
    prompts = assets.get("initial_prompts")
    if not isinstance(prompts, dict) or not prompts:
        raise ValueError(f"reusable extract_review assets have no initial_prompts: {assets_path}")
    assets["initial_prompts"] = _normalize_extract_review_prompts(prompts)
    return assets


def _require_files(files: list[Path] | None, name: str) -> list[Path]:
    """确保需要真实运行的文件列表非空。"""
    normalized = [Path(path) for path in files or []]
    if not normalized:
        raise ValueError(f"{name} must contain at least one file")
    return normalized


def _copy_extract_review_candidate(
    source: dict[str, Any],
    target_dir: Path,
    base_assets: dict[str, Any],
    schema: dict[str, Any],
) -> None:
    """把某个 extract_review 候选复制为 final 或 best 摘要。"""
    target_dir.mkdir(parents=True, exist_ok=True)
    assets = {
        **base_assets,
        "initial_prompts": _normalize_extract_review_prompts(source.get("prompts", {})),
        "judge_rubric": source.get("judge_rubric", base_assets.get("judge_rubric", "")),
    }
    _write_json(target_dir / "assets.json", assets)
    _write_json(target_dir / "schema.input.json", schema)
    result_payload = {
        "judge_feedback": source.get("judge_feedback", ""),
        "score": _coerce_score(source.get("score", -1.0)),
        "train_score": _coerce_score(source.get("train_score", source.get("score", -1.0))),
        "documents": source.get("documents", []),
        "selection_score_source": source.get("selection_score_source", "train"),
    }
    if source.get("validation_documents"):
        result_payload.update({
            "validation_score": source.get("validation_score"),
            "validation_judge_feedback": source.get("validation_rejudge_feedback", source.get("validation_judge_feedback", "")),
            "validation_documents": source.get("validation_documents", []),
            "validation_expected_document_labels": source.get("validation_expected_document_labels", []),
            "validation_expected_document_count": source.get("validation_expected_document_count", 0),
            "validation_scored_document_count": source.get("validation_scored_document_count", 0),
            "validation_complete": source.get("validation_complete", False),
            "validation_per_doc_details": source.get("validation_per_doc_details", []),
        })
    _write_json(target_dir / "extract_review_result.json", result_payload)


def _load_completed_extract_review_steps(stage_root: Path, schema: dict[str, Any]) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Load complete consecutive optimized extract_review iteration directories."""
    if not stage_root.exists():
        return [], {}
    expected_schema = normalize_schema(schema)
    indexed_dirs = sorted(
        (
            (int(path.name), path)
            for path in stage_root.iterdir()
            if path.is_dir() and path.name.isdigit()
        ),
        key=lambda item: item[0],
    )
    steps: list[dict[str, Any]] = []
    expected_index = 0
    for index, directory in indexed_dirs:
        if index != expected_index:
            break
        try:
            assets = _read_json_file(directory / "assets.json")
            saved_schema = normalize_schema(_read_json_file(directory / "schema.input.json"))
            if saved_schema != expected_schema:
                break
            result = _read_json_file(directory / "extract_review_result.json")
            prompts = _normalize_extract_review_prompts(assets.get("initial_prompts", {}))
            steps.append(
                {
                    "index": index,
                    "output_dir": str(directory),
                    "assets": assets,
                    "prompts": prompts,
                    "documents": result.get("documents", []),
                    "judge_feedback": result.get("judge_feedback", ""),
                    "score": _coerce_score(result.get("score", -1.0)) if isinstance(result, dict) else -1.0,
                    "train_score": _coerce_score(result.get("train_score", result.get("score", -1.0))) if isinstance(result, dict) else -1.0,
                    "judge_rubric": assets.get("judge_rubric", result.get("judge_rubric", "")),
                    "selection_score_source": result.get("selection_score_source", "train") if isinstance(result, dict) else "train",
                    "validation_documents": result.get("validation_documents", []) if isinstance(result, dict) else [],
                    "validation_expected_document_labels": result.get("validation_expected_document_labels", []) if isinstance(result, dict) else [],
                    "validation_expected_document_count": int(result.get("validation_expected_document_count", 0)) if isinstance(result, dict) else 0,
                    "validation_scored_document_count": int(result.get("validation_scored_document_count", 0)) if isinstance(result, dict) else 0,
                    "validation_complete": bool(result.get("validation_complete", False)) if isinstance(result, dict) else False,
                    "validation_score": (
                        _coerce_score(result.get("validation_score", -1.0))
                        if isinstance(result, dict) and result.get("validation_score") is not None
                        else None
                    ),
                    "validation_judge_feedback": result.get("validation_judge_feedback", "") if isinstance(result, dict) else "",
                    "validation_per_doc_details": result.get("validation_per_doc_details", []) if isinstance(result, dict) else [],
                    "gradient_gating": result.get("gradient_gating") if isinstance(result, dict) else None,
                }
            )
            expected_index += 1
        except (OSError, ValueError, json.JSONDecodeError, TypeError):
            break
    resume_state = _read_json_if_exists(stage_root / RESUME_STATE_FILENAME)
    if not isinstance(resume_state, dict):
        resume_state = {}
    if not resume_state:
        # A per-iteration result is written before the TextGrad update and its
        # durable resume-state commit. Numeric step directories without either
        # that commit or a materialized best/final checkpoint are therefore an
        # interrupted prefix, not completed optimization work.
        has_materialized_checkpoint = any(
            (stage_root / name / "assets.json").is_file()
            for name in ("best", "final")
        )
        if not has_materialized_checkpoint:
            if steps:
                print_event(
                    f"extract_review resume: discarding {len(steps)} uncommitted iteration result(s) "
                    f"from {stage_root}; resume_state.json was not committed",
                    level="WARNING",
                    module="paper_extract_agent.extract_review",
                )
            steps = []
    if isinstance(resume_state.get("next_prompts"), dict):
        resume_state["next_prompts"] = _normalize_extract_review_prompts(resume_state["next_prompts"])
    next_index = resume_state.get("next_index")
    if isinstance(next_index, int) and next_index >= 0:
        # resume_state["next_index"] is only advanced AFTER that iteration's
        # TextGrad step completes. A step whose extract_review_result.json was
        # written before its dj/textgrad finished (result file is persisted
        # earlier in the loop) but whose next_index was never advanced is NOT
        # complete: resuming on it would silently skip the failed iteration and
        # lose its prompt update. Cap loaded steps to the confirmed prefix.
        steps = [step for step in steps if step["index"] < next_index]
    _recompute_crash_flags(steps)
    return steps, resume_state


def _recompute_crash_flags(steps: list[dict[str, Any]]) -> None:
    """Recompute rejected_crash flags for steps loaded from disk (resume).

    Steps loaded by _load_completed_*_steps do not carry the rejected_crash
    flag (older runs never wrote it). Recompute it from scores so that
    _final_step_after_crash_rollback behaves consistently across resume.
    """
    best_so_far = -1.0
    for step in steps:
        score = _selection_score(step)
        if score >= 0 and best_so_far >= score + _SCORE_CRASH_DROP_THRESHOLD:
            step["rejected_crash"] = True
        else:
            step["rejected_crash"] = False
        if score > best_so_far:
            best_so_far = score


def _load_target_documents_result(directory: Path) -> list[dict[str, Any]] | None:
    """Return cached target documents if the target branch completed."""
    result = _read_json_if_exists(directory / "target_documents_result.json")
    if isinstance(result, dict) and isinstance(result.get("documents"), list):
        return result["documents"]
    return None


def _load_completed_document_result(stage_dir: Path, documents_dir_name: str, target_file: Path) -> dict[str, Any] | None:
    """Load one completed target document result if its durable outputs exist."""
    doc_dir = stage_dir / documents_dir_name / _safe_stem(target_file)
    reviewed = _read_json_if_exists(doc_dir / "reviewed_extraction.json")
    evaluation_log = _read_json_if_exists(doc_dir / "evaluation_log.json")
    if not isinstance(reviewed, dict) or not isinstance(evaluation_log, dict):
        return None
    review_status = _overall_review_status(evaluation_log)
    if review_status == "FAILED":
        return None
    return {
        "source_file": str(target_file),
        "output_dir": str(doc_dir),
        "review_status": review_status,
        "review_issues": _collect_review_issues(evaluation_log),
        "reviewed_extraction": reviewed,
        "evaluation_log": evaluation_log,
    }





def _parse_strict_object(raw: str) -> dict[str, Any] | None:
    """严格解析 JSON 对象；非法输出交给上层重试或标记失败。"""
    from .json_utils import extract_json_object

    parsed = extract_json_object(raw)
    return parsed if isinstance(parsed, dict) else None


def _safe_stem(path: Path) -> str:
    """Sanitize filename stem into safe output dir name; length-capped for Windows MAX_PATH."""
    cleaned = re.sub(r"[^0-9A-Za-z_\-\u4e00-\u9fff]+", "_", path.stem).strip("_") or "document"
    if len(cleaned) <= 60:
        return cleaned
    digest = hashlib.sha1(path.stem.encode("utf-8")).hexdigest()[:8]
    return f"{cleaned[:50]}_{digest}"


def _safe_name(name: str) -> str:
    """Sanitize schema section name into safe dir name; length-capped for Windows MAX_PATH."""
    cleaned = re.sub(r"[^0-9A-Za-z_\-\u4e00-\u9fff]+", "_", name).strip("_") or "section"
    if len(cleaned) <= 60:
        return cleaned
    digest = hashlib.sha1(name.encode("utf-8")).hexdigest()[:8]
    return f"{cleaned[:50]}_{digest}"

def _write_text(path: Path, text: str) -> None:
    """写入文本文件。"""
    path.write_text(text, encoding="utf-8")


def _write_json(path: Path, data: Any) -> None:
    """用统一格式写入 JSON 文件。"""
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")


def _read_json_file(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _read_json_if_exists(path: Path) -> Any | None:
    if not path.exists():
        return None
    try:
        return _read_json_file(path)
    except (OSError, json.JSONDecodeError):
        return None


def _append_evaluation_log(path: Path, source_file: Path, evaluation_log: dict[str, Any]) -> None:
    """追加文档级评价聚合日志，兼容旧项目批量查看习惯。"""
    record = {
        "pdf_name": source_file.name,
        "source_file": str(source_file),
        "source_sha256": hashlib.sha256(source_file.read_bytes()).hexdigest() if source_file and source_file.is_file() else "",
        "evaluation_log": evaluation_log,
    }
    with _EVALUATION_LOG_LOCK:
        with path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")


def _compact_empty_null(value: Any, json_path: str = "$") -> tuple[Any, list[dict[str, Any]]]:
    """Recursively remove null, empty string, empty list, and empty dict fields.

    Returns (cleaned_value, missing_fields) where missing_fields is a list of
    {json_path, original_type, section} records for every field that was removed.

    Valid values that are NOT removed: 0, 0.0, False, "0", and other falsy-but-meaningful values.
    """
    missing: list[dict[str, Any]] = []

    if isinstance(value, dict):
        cleaned: dict[str, Any] = {}
        for key, item in value.items():
            child_path = f"{json_path}.{key}"
            cleaned_child, child_missing = _compact_empty_null(item, child_path)
            missing.extend(child_missing)
            if _is_empty_or_null_value(cleaned_child):
                missing.append(
                    {
                        "json_path": child_path,
                        "original_type": type(item).__name__,
                        "section": json_path.lstrip("$.").split(".")[-1] if json_path != "$" else "",
                    }
                )
            else:
                cleaned[key] = cleaned_child
        # Remove the dict itself if all children were removed
        if not cleaned and json_path != "$":
            missing.append(
                {
                    "json_path": json_path,
                    "original_type": "dict",
                    "section": json_path.lstrip("$.").split(".")[-1] if json_path != "$" else "",
                }
            )
            return None, missing
        return cleaned, missing

    if isinstance(value, list):
        cleaned_list: list[Any] = []
        for idx, item in enumerate(value):
            child_path = f"{json_path}[{idx}]"
            cleaned_child, child_missing = _compact_empty_null(item, child_path)
            missing.extend(child_missing)
            if not _is_empty_or_null_value(cleaned_child):
                cleaned_list.append(cleaned_child)
        return cleaned_list, missing

    return value, missing


_MISSING_VALUE_MARKERS = {
    "not reported",
    "not_reported",
    "not applicable",
    "not_applicable",
    "n/a",
    "na",
    "unknown",
    "missing",
    "none",
    "null",
    "unclear",
    "unspecified",
    "not specified",
    "not measured",
    "not provided",
    "not available",
}


def _is_empty_or_null_value(value: Any) -> bool:
    """Check whether a value should be removed as empty/null.

    Returns True for None, empty string, empty list, empty dict, and string
    missing-value markers (e.g. "not reported", "N/A", "unknown"). These markers
    carry no extractable content and are removed so downstream post-processing
    can drop absent fields uniformly.
    Returns False for 0, 0.0, False, "0", and any other falsy-but-meaningful value.
    """
    if value is None:
        return True
    if isinstance(value, str):
        if value == "":
            return True
        if value.strip().lower() in _MISSING_VALUE_MARKERS:
            return True
        return False
    if isinstance(value, list) and len(value) == 0:
        return True
    if isinstance(value, dict) and len(value) == 0:
        return True
    return False


def _finalize_extraction_outputs(doc_dir: Path, reviewed_extraction: dict[str, Any]) -> None:
    """Save raw and compact versions of the reviewed extraction, plus missing_fields.json.

    - reviewed_extraction.raw.json: unmodified original
    - reviewed_extraction.compact.json: with empty/null fields recursively removed
    - missing_fields.json: audit log of removed fields
    - reviewed_extraction.json: points to the compact version for downstream consumers
    """
    # Always save raw first
    _write_json(doc_dir / "reviewed_extraction.raw.json", reviewed_extraction)

    compact, missing = _compact_empty_null(reviewed_extraction)
    if not isinstance(compact, dict):
        compact = {}

    _write_json(doc_dir / "reviewed_extraction.compact.json", compact)
    _write_json(doc_dir / "missing_fields.json", missing)

    # Default reviewed_extraction.json points to compact for downstream consumers.
    # Evaluation scripts that need raw data should read reviewed_extraction.raw.json.
    _write_json(doc_dir / "reviewed_extraction.json", compact)
