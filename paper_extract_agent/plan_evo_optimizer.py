"""第一阶段：plan + evo。

当前实现提供两条路径：
1. LLM 生成 plan_evo 阶段资产。
2. 用 `plan_prompt` 生成 framework.json。
3. 把 framework 转成 initial schema。
4. 用 `evo_prompt` 生成/修订 schema.json。

开启优化时，会运行多轮“生成 -> 评价 -> TextGrad backward/step 更新 prompt”的
原生 TextGrad 优化循环，并保存每轮 schema/framework、final 与 best。
"""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

from .assets import call_with_supported_kwargs, generate_stage_assets_with_retry, generate_text, validate_seed_assets
from .dynamic_judge_supplements import (
    count_rubric_dimensions,
    render_effective_judge_rubric,
    sha256_of,
    update_dynamic_judge_supplements,
)
from .framework import format_key_elements_description, parse_framework_output
from .intent_compiler import recompile_intent_goal
from .json_utils import _aggregate_batch_scores, _coerce_score, _lower_half_doc_indices, _parse_score, extract_json_value
from .logging_utils import print_event
from .pdf_text import read_document_text
from .prompts import ASSET_GENERATOR_SYSTEM_MINIMAL, PLAN_EVO_ASSET_USER_MINIMAL
from .schema import framework_to_initial_schema, normalize_schema, validate_schema
from .textgrad_adapter import optimize_prompt_bundle_with_textgrad

SCHEMA_FILENAME = "schema.json"
RESUME_STATE_FILENAME = "resume_state.json"
FORWARD_CHECKPOINT_FILENAME = "forward_checkpoint.json"
FORWARD_CHECKPOINT_VERSION = 1

# Judge strictness clause appended to every judge prompt — plan_evo and
# extract_review alike. Prevents score ceiling (all 10s) by telling the judge
# to use the full range and avoid courtesy scores that make best/final
# selection degenerate.
_JUDGE_STRICTNESS_CLAUSE = (
    "\n\nJUDGE STRICTNESS:\n"
    "Use the full 0-10 range and judge strictly. "
    "Reserve high scores for artifacts without major omissions, unsupported claims, or usability defects. "
    "Distinguish artifacts of different quality."
)

# TextGrad optimization is non-monotonic. A step whose judge score drops by at
# least this much below the best score seen so far is treated as a crash: the
# step is flagged and prompts roll back to the best-so-far. 4.0 only catches
# severe crashes (e.g. 8->4 or worse); smaller drops are treated as normal
# optimization noise and do not trigger a rollback. Mirrors
# extract_review_optimizer._SCORE_CRASH_DROP_THRESHOLD.
_SCORE_CRASH_DROP_THRESHOLD = 4.0

# Intent recompile trigger: two consecutive iterations below this threshold
# feed judge feedback back to recompile the goal. Mirrors extract_review.
_INTENT_RECOMPILE_THRESHOLD = 5.0
_INTENT_RECOMPILE_STREAK = 2

# Frozen anchor contexts for dynamic judge supplements.  These are shown
# to the LLM alongside the base rubric so it remembers the overall task
# framing every round, reducing the risk of producing overly local or
# field-prescription-style supplements.
_PLAN_EVO_WORKFLOW_ROLE = (
    "plan_evo produces framework.json and schema.json for downstream extract_review."
)

_STRATEGY_PATCH_HEADER = "[Strategy patch]"
_STRATEGY_PATCH_PLACEHOLDER = "- No additional strategy rules."
_MAX_STRATEGY_PATCH_RULES = 5
_MAX_STRATEGY_PATCH_RULE_CHARS = 240

def _split_strategy_patch(prompt: str) -> tuple[str, list[str]]:
    """Split a prompt into immutable body and bounded strategy-patch rules."""
    text = str(prompt or "").strip()
    if _STRATEGY_PATCH_HEADER not in text:
        return text, []
    body, patch = text.split(_STRATEGY_PATCH_HEADER, 1)
    rules: list[str] = []
    for line in patch.splitlines():
        stripped = line.strip()
        if not stripped or stripped == _STRATEGY_PATCH_HEADER:
            continue
        if stripped == _STRATEGY_PATCH_PLACEHOLDER:
            continue
        if stripped.startswith(("-", "*")):
            stripped = "- " + stripped[1:].strip()
        else:
            stripped = "- " + stripped
        if stripped != "-" and stripped not in rules:
            rules.append(stripped[:_MAX_STRATEGY_PATCH_RULE_CHARS])
    return body.strip(), rules[:_MAX_STRATEGY_PATCH_RULES]


def _format_strategy_patch_prompt(body: str, rules: list[str]) -> str:
    patch_rules = rules[:_MAX_STRATEGY_PATCH_RULES] or [_STRATEGY_PATCH_PLACEHOLDER]
    return f"{str(body or '').strip()}\n\n{_STRATEGY_PATCH_HEADER}\n" + "\n".join(patch_rules)


def _ensure_strategy_patch_blocks(prompts: dict[str, Any]) -> dict[str, str]:
    normalized = _normalize_plan_evo_prompts(prompts)
    return {
        key: _format_strategy_patch_prompt(*_split_strategy_patch(value))
        for key, value in normalized.items()
    }


def _restore_plan_evo_prompts(prompts: dict[str, Any]) -> dict[str, str]:
    """Restore the exact prompt strings committed in ``resume_state``.

    These prompts were already normalized before the state was atomically
    written. Re-normalizing them can change generated bullet text and thereby
    invalidate a valid per-round forward-checkpoint fingerprint.
    """
    if not isinstance(prompts, dict):
        raise ValueError("plan_evo resume prompts must be an object")
    restored: dict[str, str] = {}
    for key in ("plan_prompt", "evo_prompt"):
        value = prompts.get(key)
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"plan_evo resume prompts missing non-empty {key}")
        restored[key] = value
    return restored


def _apply_strategy_patch_updates(base_prompts: dict[str, Any], proposed_prompts: dict[str, Any]) -> dict[str, str]:
    """Keep plan_evo prompt bodies frozen; only accept proposed patch rules."""
    base = _ensure_strategy_patch_blocks(base_prompts)
    proposed = _normalize_plan_evo_prompts(proposed_prompts)
    merged: dict[str, str] = {}
    for key, base_prompt in base.items():
        base_body, base_rules = _split_strategy_patch(base_prompt)
        proposed_text = str(proposed.get(key, ""))
        if _STRATEGY_PATCH_HEADER not in proposed_text:
            proposed_rules: list[str] = []
        else:
            _proposed_body, proposed_rules = _split_strategy_patch(proposed_text)
        merged[key] = _format_strategy_patch_prompt(base_body, proposed_rules or base_rules)
    return merged


_FRAMEWORK_SCHEMA_MEANING_CONTEXT = (
    "framework/schema meaning:\n"
    "- framework.json: high-level outline of information categories needed for the goal.\n"
    "- schema.json: extraction contract used by extract_review."
)


def _plan_evo_judge_pipeline_context() -> str:
    return (
        "Pipeline context: plan_evo produces framework.json and schema.json for extract_review; "
        "judge feedback should target whether plan_prompt/evo_prompt fulfill this stage responsibility."
    )


def _substage_llm(substage_llms: dict[str, Any] | None, name: str, default_llm: Any) -> Any:
    """Return the LLM configured for a substage, falling back to the stage LLM."""
    return (substage_llms or {}).get(name, default_llm)


def run_plan_evo_without_textgrad(
    goal: str,
    llm: Any,
    output_dir: Path,
    reference_files: list[Path] | None = None,
    schema_rounds: int = 1,
    output_language: str = "auto",
    use_pdf_upload: bool = False,
    pdf_text_min_chars: int = 80,
    pdf_ocr_enabled: bool = False,
    schema_reference_mode: str = "round_robin",
    reference_context_max_chars: int = 0,
    substage_llms: dict[str, Any] | None = None,
    seed_assets: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """不启用 TextGrad，单次生成 framework 和 schema。"""
    _validate_schema_rounds(reference_files or [], schema_rounds, schema_reference_mode)
    stage_dir = output_dir / "plan_evo" / "final"
    stage_dir.mkdir(parents=True, exist_ok=True)

    reference_status = _prepare_reference_contexts(
        llm,
        reference_files or [],
        use_pdf_upload,
        pdf_text_min_chars=pdf_text_min_chars,
        pdf_ocr_enabled=pdf_ocr_enabled,
    )
    reference_texts = _reference_texts(reference_status)
    reference_file_ids = _reference_file_ids(reference_status)
    assets_path = stage_dir / "assets.json"
    if seed_assets:
        assets = dict(seed_assets)
    elif assets_path.exists():
        assets = _read_json_file(assets_path)
    else:
        assets = _generate_plan_evo_assets(
            goal,
            _substage_llm(substage_llms, "asset_generation", llm),
            output_language=output_language,
        )
    validate_seed_assets(assets, "plan_evo")
    assets["initial_prompts"] = _normalize_plan_evo_prompts(assets["initial_prompts"])
    assets["judge_rubric"] = _normalize_plan_evo_judge_rubric(assets.get("judge_rubric", ""))
    # Persist the exact checkpoint inputs before interruptible LLM work so a
    # retry does not regenerate dynamic assets and invalidate the checkpoint.
    _write_json(assets_path, assets)
    raw_framework, framework, raw_schema, schema = _run_plan_evo_forward(
        goal,
        llm,
        assets["initial_prompts"],
        reference_texts=reference_texts,
        reference_file_ids=reference_file_ids,
        reference_status=reference_status,
        schema_rounds=schema_rounds,
        schema_reference_mode=schema_reference_mode,
        reference_context_max_chars=reference_context_max_chars,
        output_language=output_language,
        substage_llms=substage_llms,
        checkpoint_path=stage_dir / FORWARD_CHECKPOINT_FILENAME,
    )
    _write_json(stage_dir / "reference_files_status.json", reference_status)
    _write_json(stage_dir / "framework.json", framework)
    _write_json(stage_dir / SCHEMA_FILENAME, schema)
    (stage_dir / "key_elements_description.txt").write_text(
        format_key_elements_description(framework),
        encoding="utf-8",
    )
    print_event(f"plan_evo assets/framework/schema generated: {stage_dir}", module="paper_extract_agent.plan_evo")

    return {
        "assets": assets,
        "framework": framework,
        "schema": schema,
        "reference_files_status": reference_status,
        "output_dir": str(stage_dir),
    }


def run_plan_evo_stage(
    goal: str,
    llm: Any,
    output_dir: Path,
    optimization_enabled: bool,
    iterations: int,
    dynamic_judge_enabled: bool = False,
    selection_rubric: str = "final",
    reference_files: list[Path] | None = None,
    sample_files: list[Path] | None = None,
    validation_files: list[Path] | None = None,
    schema_rounds: int = 1,
    output_language: str = "auto",
    use_pdf_upload: bool = False,
    pdf_text_min_chars: int = 80,
    pdf_ocr_enabled: bool = False,
    schema_reference_mode: str = "round_robin",
    reference_context_max_chars: int = 0,
    textgrad_context_max_chars: int = 0,
    substage_llms: dict[str, Any] | None = None,
    seed_assets: dict[str, Any] | None = None,
    multi_sample_judge_enabled: bool = False,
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
    """根据开关调度 plan_evo 阶段。"""
    if not optimization_enabled or iterations <= 0:
        result = run_plan_evo_without_textgrad(
            goal,
            llm,
            output_dir,
            reference_files=reference_files,
            schema_rounds=schema_rounds,
            output_language=output_language,
            use_pdf_upload=use_pdf_upload,
            pdf_text_min_chars=pdf_text_min_chars,
            pdf_ocr_enabled=pdf_ocr_enabled,
            schema_reference_mode=schema_reference_mode,
            reference_context_max_chars=reference_context_max_chars,
            substage_llms=substage_llms,
            seed_assets=seed_assets,
        )
        result["mode"] = "no_textgrad"
        return result
    return run_plan_evo_optimized(
        goal,
        llm,
        output_dir,
        iterations,
        dynamic_judge_enabled=dynamic_judge_enabled,
        selection_rubric=selection_rubric,
        reference_files=reference_files,
        sample_files=sample_files,
        validation_files=validation_files,
        schema_rounds=schema_rounds,
        output_language=output_language,
        use_pdf_upload=use_pdf_upload,
        pdf_text_min_chars=pdf_text_min_chars,
        pdf_ocr_enabled=pdf_ocr_enabled,
        schema_reference_mode=schema_reference_mode,
        reference_context_max_chars=reference_context_max_chars,
        textgrad_context_max_chars=textgrad_context_max_chars,
        substage_llms=substage_llms,
        seed_assets=seed_assets,
        multi_sample_judge_enabled=multi_sample_judge_enabled,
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


def run_plan_evo_optimized(
    goal: str,
    llm: Any,
    output_dir: Path,
    iterations: int,
    dynamic_judge_enabled: bool = False,
    selection_rubric: str = "final",
    reference_files: list[Path] | None = None,
    sample_files: list[Path] | None = None,
    validation_files: list[Path] | None = None,
    schema_rounds: int = 1,
    output_language: str = "auto",
    use_pdf_upload: bool = False,
    pdf_text_min_chars: int = 80,
    pdf_ocr_enabled: bool = False,
    schema_reference_mode: str = "round_robin",
    reference_context_max_chars: int = 0,
    textgrad_context_max_chars: int = 0,
    substage_llms: dict[str, Any] | None = None,
    seed_assets: dict[str, Any] | None = None,
    multi_sample_judge_enabled: bool = False,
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
    """运行 plan_evo 多轮提示词优化，并选择 best schema。"""
    _validate_schema_rounds(reference_files or [], schema_rounds, schema_reference_mode)
    if selection_rubric not in {"first", "final"}:
        raise ValueError("selection_rubric must be 'first' or 'final'")
    stage_root = output_dir / "plan_evo"
    stage_root.mkdir(parents=True, exist_ok=True)
    reference_status = _prepare_reference_contexts(
        llm,
        reference_files or [],
        use_pdf_upload,
        pdf_text_min_chars=pdf_text_min_chars,
        pdf_ocr_enabled=pdf_ocr_enabled,
    )
    reference_texts = _reference_texts(reference_status)
    reference_file_ids = _reference_file_ids(reference_status)
    if sample_files:
        sample_status = _prepare_reference_contexts(
            llm,
            sample_files,
            use_pdf_upload,
            pdf_text_min_chars=pdf_text_min_chars,
            pdf_ocr_enabled=pdf_ocr_enabled,
        )
    else:
        sample_status = reference_status
    sample_texts = _reference_texts(sample_status)
    sample_file_ids = _reference_file_ids(sample_status)
    sample_judge_inputs = _judgeable_reference_inputs(sample_status)
    validation_status = []
    validation_texts = []
    validation_file_ids = []
    validation_judge_inputs: list[dict[str, str]] = []
    selection_score_source = "validation" if validation_files else "train"
    if validation_files:
        validation_status = _prepare_reference_contexts(
            llm,
            list(validation_files),
            use_pdf_upload,
            pdf_text_min_chars=pdf_text_min_chars,
            pdf_ocr_enabled=pdf_ocr_enabled,
        )
        validation_texts = _reference_texts(validation_status)
        validation_file_ids = _reference_file_ids(validation_status)
        validation_judge_inputs = _judgeable_reference_inputs(validation_status)
    steps = _load_completed_plan_evo_steps(stage_root)
    resume_state = _read_json_if_exists(stage_root / RESUME_STATE_FILENAME)
    # --- dynamic judge supplement memory ---
    # base_judge_rubric is frozen at run start (the initial judge_rubric from
    # asset generation). active/archived supplements are managed as a working
    # memory; the effective rubric fed to the judge is base + render(active).
    base_judge_rubric = ""
    base_fields_count = 0
    active_supplements: list[dict[str, Any]] = []
    archived_supplements: list[dict[str, Any]] = []
    # Frozen anchor context for supplement generation.  These are NOT part of
    # the supplement memory — they are fixed background shown alongside the
    # base rubric so the LLM remembers the overall task every round.
    goal_context: str = goal
    workflow_context: str = _PLAN_EVO_WORKFLOW_ROLE
    # Intent recompile guard: at most one recompile per TextGrad loop (only when
    # intent_enabled). A low-scoring iteration triggers recompile_intent_goal to
    # revise schema_design_goal (== goal_context here); from the next iteration
    # on, judge_rubric rendering uses the new goal_context.
    _intent_recompiled = False
    _intent_low_score_streak = 0
    _intent_low_score_feedbacks: list[str] = []
    if steps:
        assets = dict(steps[0].get("assets") or {})
        if not assets:
            raise RuntimeError(f"Cannot resume plan_evo because {steps[0].get('output_dir')} has no assets")
        if isinstance(resume_state, dict) and isinstance(resume_state.get("next_prompts"), dict):
            prompts = _restore_plan_evo_prompts(resume_state["next_prompts"])
        else:
            prompts = _ensure_strategy_patch_blocks(steps[-1].get("prompts", {}))
        # Restore frozen base rubric + supplement memory from resume_state.
        dj_state = resume_state.get("dynamic_judge") if isinstance(resume_state, dict) else None
        if isinstance(dj_state, dict) and dj_state.get("base_rubric"):
            base_judge_rubric = _normalize_plan_evo_judge_rubric(dj_state.get("base_rubric"))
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
                        module="paper_extract_agent.plan_evo",
                    )
                goal_context = stored_goal
            if dj_state.get("workflow_context"):
                workflow_context = str(dj_state["workflow_context"])
        else:
            # Legacy resume_state (pre-supplement-memory): fall back to the
            # stored judge_rubric as the frozen base, no supplements.
            base_judge_rubric = _normalize_plan_evo_judge_rubric(
                str(assets.get("judge_rubric", ""))
            )
        current_judge_rubric = render_effective_judge_rubric(base_judge_rubric, active_supplements, goal_context=goal_context, workflow_context=workflow_context)
        print_event(
            f"plan_evo resume: loaded {len(steps)} completed iteration(s) from {stage_root} "
            f"(active supplements: {len(active_supplements)}, base fields: {base_fields_count})",
            module="paper_extract_agent.plan_evo",
        )
    else:
        assets = dict(seed_assets) if seed_assets else _generate_plan_evo_assets(
            goal,
            _substage_llm(substage_llms, "asset_generation", llm),
            output_language=output_language,
        )
        validate_seed_assets(assets, "plan_evo")
        assets["initial_prompts"] = _normalize_plan_evo_prompts(assets["initial_prompts"])
        assets["judge_rubric"] = _normalize_plan_evo_judge_rubric(assets.get("judge_rubric", ""))
        prompts = _ensure_strategy_patch_blocks(assets["initial_prompts"])
        # Freeze the initial judge_rubric as the immutable base for this run.
        base_judge_rubric = str(assets["judge_rubric"])
        base_fields_count = count_rubric_dimensions(base_judge_rubric)
        current_judge_rubric = render_effective_judge_rubric(base_judge_rubric, active_supplements, goal_context=goal_context, workflow_context=workflow_context)

    for index in range(len(steps), iterations):
        step_dir = stage_root / str(index)
        step_dir.mkdir(parents=True, exist_ok=True)
        step_assets = {**assets, "judge_rubric": current_judge_rubric, "initial_prompts": dict(prompts)}
        # Schema structure guard: initialize from the first iteration's schema
        # or from the last stored step when resuming.
        if index == len(steps) and steps:
            last_schema = steps[-1].get("schema", {})
            guard_prev_fields = _count_schema_fields(last_schema) if isinstance(last_schema, dict) else 0
            guard_prev_prompts = dict(steps[-1].get("prompts", prompts))
        elif index == 0:
            guard_prev_fields = 0
            guard_prev_prompts = dict(prompts)
        raw_framework, framework, raw_schema, schema = _run_plan_evo_forward(
            goal,
            llm,
            prompts,
            reference_texts=reference_texts,
            reference_file_ids=reference_file_ids,
            reference_status=reference_status,
            schema_rounds=schema_rounds,
            schema_reference_mode=schema_reference_mode,
            reference_context_max_chars=reference_context_max_chars,
            output_language=output_language,
            substage_llms=substage_llms,
            checkpoint_path=step_dir / FORWARD_CHECKPOINT_FILENAME,
        )
        judge_llm = _substage_llm(substage_llms, "judge", llm)
        gradient_gating_meta: dict[str, Any] | None = None
        if multi_sample_judge_enabled and len(sample_judge_inputs) > 1:
            # Each sample is judged independently, whether it is available as
            # local text, an inline PDF reference, or a mixed fallback record.
            max_workers = len(sample_judge_inputs)
            per_doc_scores: dict[int, float] = {}
            per_doc_feedbacks: dict[int, str] = {}
            _shared_config = getattr(judge_llm, "config", None)
            _usage_tracker = getattr(judge_llm, "usage_tracker", None)

            def _judge_one(idx: int, sample_input: dict[str, str]) -> tuple[str, float]:
                thread_llm = _substage_llm(substage_llms, "judge", llm)
                if _shared_config is not None and thread_llm is judge_llm:
                    # Clone a per-thread client when the stage LLM would be
                    # shared across threads.
                    from .llm import LLMClient as _LLMClient
                    thread_llm = _LLMClient(_shared_config, usage_tracker=_usage_tracker)
                fb = _judge_plan_evo_single(
                    goal, thread_llm, step_assets, framework, schema,
                    sample_input["text"], sample_input["file_ref"] or None,
                    reference_context_max_chars=reference_context_max_chars,
                )
                return fb, _parse_score(fb)

            with ThreadPoolExecutor(max_workers=max_workers) as executor:
                futures = {
                    executor.submit(_judge_one, i, sample_input): (i, sample_input)
                    for i, sample_input in enumerate(sample_judge_inputs)
                }
                for future in as_completed(futures):
                    i, sample_input = futures[future]
                    try:
                        fb, s = future.result()
                    except Exception as exc:  # noqa: BLE001 - preserve other sample scores
                        print_event(
                            f"plan_evo iteration {index} train multi-judge failed for "
                            f"{sample_input['label']}: {type(exc).__name__}: {exc}",
                            level="WARNING",
                            module="paper_extract_agent.plan_evo",
                        )
                        continue
                    per_doc_feedbacks[i] = fb
                    if s >= 0:
                        per_doc_scores[i] = s

            all_indices = sorted(per_doc_feedbacks)
            score_indices = sorted(per_doc_scores)
            valid_scores = [per_doc_scores[i] for i in score_indices]
            # Aggregate score: lower_half mode uses lower-half mean (gradient
            # gating focus matches it); "all" mode restores the pre-gating plain
            # mean over valid scores. Fallback to -1 if none parseable.
            if batch_gradient_gating == "all":
                score = (sum(valid_scores) / len(valid_scores)) if valid_scores else -1.0
            else:
                score = _aggregate_batch_scores(valid_scores) if valid_scores else -1.0
            # Gradient gating: only the lowest-scoring half of documents drives
            # the TextGrad update, so the gradient focus matches the lower-half
            # mean scoring. Invalid scores are excluded by _lower_half_doc_indices;
            # documents without a valid score still keep their feedback in "all"
            # mode (matching pre-gating behavior).
            if batch_gradient_gating == "lower_half":
                gated_positions = _lower_half_doc_indices(valid_scores)
                if gated_positions:
                    gated_indices = [score_indices[pos] for pos in gated_positions]
                else:
                    gated_indices = all_indices
            else:
                gated_indices = all_indices
            all_feedbacks = [per_doc_feedbacks[i] for i in gated_indices if per_doc_feedbacks[i]]
            judge_feedback = "\n\n---\n\n".join(all_feedbacks)
            gated_set = set(gated_indices)
            gradient_gating_meta = {
                "mode": batch_gradient_gating,
                "n_total": len(all_indices),
                "n_gated": len(gated_indices),
                "gated_doc_labels": [
                    sample_judge_inputs[i].get("label", str(i)) for i in gated_indices if i < len(sample_judge_inputs)
                ],
                "excluded_doc_labels": [
                    sample_judge_inputs[i].get("label", str(i))
                    for i in all_indices
                    if i < len(sample_judge_inputs) and i not in gated_set
                ],
            }
            score_label = "mean" if batch_gradient_gating == "all" else "lower_half_mean"
            print_event(
                f"plan_evo iteration {index} train multi-judge: {len(valid_scores)}/{len(sample_judge_inputs)} scored, "
                f"kept {len(all_feedbacks)}/{len(all_indices)} lowest-scoring doc(s) (mode={batch_gradient_gating}), "
                f"per_doc_scores={[round(s, 2) for s in valid_scores]} {score_label}={round(score, 2)}"
                + (
                    f"; gated_doc_labels={gradient_gating_meta['gated_doc_labels']} "
                    f"gated_scores={[round(per_doc_scores[i], 2) for i in gated_indices if i in per_doc_scores]}"
                    if gradient_gating_meta and gradient_gating_meta["mode"] == "lower_half"
                    else ""
                ),
                module="paper_extract_agent.plan_evo",
            )
        else:
            judge_feedback = _judge_plan_evo(
                goal,
                judge_llm,
                step_assets,
                framework,
                schema,
                sample_texts,
                sample_file_ids,
                reference_context_max_chars=reference_context_max_chars,
            )
            score = _parse_score(judge_feedback)
        train_score = score
        validation_judge_feedback = ""
        validation_score = -1.0
        validation_expected_document_labels = [item["label"] for item in validation_judge_inputs]
        validation_per_doc_details: list[dict[str, Any]] = [
            {"doc": label, "score": None, "status": "pending", "error": "not yet rejudged"}
            for label in validation_expected_document_labels
        ]
        _save_plan_evo_candidate(
            step_dir,
            step_assets,
            prompts,
            framework,
            schema,
            raw_framework,
            raw_schema,
            judge_feedback,
            score,
            reference_status,
            sample_status,
            train_score=train_score,
            validation_score=validation_score if validation_judge_inputs else None,
            validation_judge_feedback=validation_judge_feedback,
            validation_expected_document_labels=validation_expected_document_labels if validation_judge_inputs else None,
            validation_per_doc_details=validation_per_doc_details if validation_judge_inputs else None,
            selection_score_source=selection_score_source,
            gradient_gating=gradient_gating_meta,
        )
        # Intent recompile: two consecutive low-scoring iterations revise
        # schema_design_goal from their combined judge feedback. Only once per
        # loop and only when intent is enabled; the new goal applies next round.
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
                field="schema_design_goal",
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
                # variants (textgrad1/textgrad2/...) can reuse notextgrad's
                # evolved goal instead of the original precomputed one.
                _persist_recompiled_intent(
                    intent_json_path, "schema_design_goal",
                    new_goal, from_score=score, round_index=index,
                )
                print_event(
                    f"plan_evo iter {index}: recompiled schema_design_goal after "
                    f"{_intent_low_score_streak} consecutive scores below {_INTENT_RECOMPILE_THRESHOLD}; "
                    f"new goal_context ({len(goal_context)} chars) applies from next iteration",
                    module="paper_extract_agent.plan_evo",
                )
        print_event(
            f"plan_evo iteration {index} generated {SCHEMA_FILENAME}: {step_dir / SCHEMA_FILENAME}",
            module="paper_extract_agent.plan_evo",
        )
        steps.append(
            {
                "index": index,
                "output_dir": str(step_dir),
                "assets": step_assets,
                "prompts": dict(prompts),
                "framework": framework,
                "schema": schema,
                "judge_feedback": judge_feedback,
                "dynamic_score": score,
                "score": score,
                "train_score": train_score,
                "judge_rubric": current_judge_rubric,
                "reference_files_status": reference_status,
                "sample_files_status": sample_status,
                "selection_score_source": selection_score_source,
                "validation_expected_document_labels": validation_expected_document_labels,
                "validation_per_doc_details": validation_per_doc_details,
                "validation_complete": False if validation_expected_document_labels else None,
                "gradient_gating": gradient_gating_meta,
            }
        )
        # Schema structure guard: if total field count drops sharply, roll back
        current_fields = _count_schema_fields(schema)
        if current_fields < guard_prev_fields * 0.6 and index > 0:
            print_event(
                f"plan_evo schema structure guard: field count dropped from "
                f"{guard_prev_fields} to {current_fields}; rolling back prompt update",
                level="WARNING", module="paper_extract_agent.plan_evo",
            )
            prompts = dict(guard_prev_prompts)
        else:
            guard_prev_fields = current_fields
            guard_prev_prompts = dict(prompts)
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
                stage_name="plan_evo",
                max_new_per_step=dynamic_judge_max_new_per_step,
                max_active=dynamic_judge_max_active_supplements,
                ttl_steps=dynamic_judge_ttl_steps,
                max_criterion_chars=dynamic_judge_max_criterion_chars,
                dedup_threshold=dynamic_judge_dedup_threshold,
                base_fields_count=base_fields_count,
                goal_context=goal_context,
                workflow_context=workflow_context,
            )
            current_judge_rubric = render_effective_judge_rubric(base_judge_rubric, active_supplements, goal_context=goal_context, workflow_context=workflow_context)
            rejected_reasons: dict[str, int] = {}
            for _r in dj_meta["rejected"]:
                _k = str(_r.get("reason", "unknown"))
                rejected_reasons[_k] = rejected_reasons.get(_k, 0) + 1
            print_event(
                f"plan_evo dynamic judge after round {index + 1}: "
                f"base={dj_meta['base_fields_count']} "
                f"accepted={dj_meta['accepted']} refreshed={dj_meta['refreshed']} "
                f"merged={dj_meta['merged_count']} archived={dj_meta['archived']} "
                f"active={dj_meta['active_count']} "
                f"rejected={len(dj_meta['rejected'])} reasons={rejected_reasons}",
                module="paper_extract_agent.plan_evo",
            )
        proposed_prompts = _normalize_plan_evo_prompts(optimize_prompt_bundle_with_textgrad(
            _substage_llm(substage_llms, "textgrad", llm),
            stage_name="plan_evo",
            current_prompts=prompts,
            judge_feedback=judge_feedback,
            required_keys=["plan_prompt", "evo_prompt"],
            artifact_context=_plan_evo_textgrad_artifact_context(framework, schema, raw_framework, raw_schema),
            artifact_forward_prompt=(
                "Generate the plan_evo artifact for this goal: first produce a framework JSON "
                "with domain_name, role_description, key_elements, then produce a schema.json "
                "compatible with that framework. Use the framework/schema meaning from artifact context. "
                "Keep the response compact but structurally faithful."
            ),
            judge_rubric=current_judge_rubric,
            output_contract=step_assets["output_contract"],
            goal=goal,
            textgrad_context_max_chars=textgrad_context_max_chars,
            constraints=[
                "Only update the [Strategy patch] block in each prompt; keep the base prompt body unchanged.",
                f"Keep at most {_MAX_STRATEGY_PATCH_RULES} short strategy rules per prompt.",
            ],
        ))
        prompts = _apply_strategy_patch_updates(prompts, proposed_prompts)
        _write_json(
            stage_root / RESUME_STATE_FILENAME,
            {
                "stage_name": "plan_evo",
                "mode": "optimized_resume_state",
                "next_index": index + 1,
                "iterations": iterations,
                "batch_gradient_gating": batch_gradient_gating,
                "next_prompts": prompts,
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

    # Fair comparison: when dynamic_judge accumulated rubric drift across
    # iterations, re-judge every historical step under the single final rubric
    # so best/final selection and crash flags compare apples to apples.
    # All steps completed and resume_state confirms it. Bypass the entire
    # rejudge + best/final selection + overwrite sequence — the previous run
    # already chose and persisted final/best.
    resume_completed = isinstance(resume_state, dict) and resume_state.get("completed") and len(steps) >= int(resume_state.get("iterations", iterations))
    stored_selection_mode = str(resume_state.get("selection_rubric_mode", "final")) if isinstance(resume_state, dict) else "final"
    if resume_completed and stored_selection_mode != selection_rubric:
        print_event(
            f"plan_evo completed run selection_rubric changed from {stored_selection_mode} to {selection_rubric}; "
            "bypassing final/best reuse and rejudging saved checkpoints",
            level="WARNING",
            module="paper_extract_agent.plan_evo",
        )
        resume_completed = False
    if resume_completed and validation_judge_inputs and not all(_validation_is_complete(step) for step in steps):
        print_event(
            "plan_evo completed run has incomplete held-out validation metadata; "
            "bypassing legacy final/best reuse and rejudging saved checkpoints",
            level="WARNING",
            module="paper_extract_agent.plan_evo",
        )
        resume_completed = False
    if resume_completed:
        final_candidate = _load_plan_evo_candidate(stage_root / "final")
        best_dir_path = stage_root / "best"
        best_candidate = _load_plan_evo_candidate(best_dir_path) if best_dir_path.exists() else final_candidate
        print_event(
            f"plan_evo fully completed ({len(steps)}/{iterations}); skipping rejudge/selection, reusing final/best from disk",
            module="paper_extract_agent.plan_evo",
        )
        return {
            "assets": {**assets, "initial_prompts": final_candidate["assets"]["initial_prompts"],
                       "judge_rubric": final_candidate["assets"].get("judge_rubric", assets.get("judge_rubric", ""))},
            "framework": final_candidate["framework"],
            "schema": final_candidate["schema"],
            "best_framework": best_candidate["framework"],
            "best_schema": best_candidate["schema"],
            "reference_files_status": reference_status,
            "sample_files_status": sample_status,
            "iterations": steps,
            "final_source": str(stage_root / "final"),
            "best_source": str(stage_root / "best"),
            "mode": "optimized",
            "output_dir": str(stage_root / "final"),
        }

    selection_judge_rubric = (
        base_judge_rubric if selection_rubric == "first" else current_judge_rubric
    )
    selection_rubric_source = "base" if selection_rubric == "first" else "final_dynamic"
    if (dynamic_judge_enabled and len(steps) > 1) or validation_judge_inputs:
        print_event(
            f"plan_evo selection rejudge uses {selection_rubric_source} rubric "
            f"(mode={selection_rubric}, sha256={sha256_of(selection_judge_rubric)[:12]})",
            module="paper_extract_agent.plan_evo",
        )
        _rejudge_steps_under_final_rubric(
            steps,
            _substage_llm(substage_llms, "judge", llm),
            selection_judge_rubric,
            goal,
            reference_texts=reference_texts,
            reference_file_ids=reference_file_ids,
            reference_context_max_chars=reference_context_max_chars,
            output_language=output_language,
            sample_texts=sample_texts,
            sample_file_ids=sample_file_ids,
            sample_judge_inputs=sample_judge_inputs,
            substage_llms=substage_llms,
            validation_texts=validation_texts or None,
            validation_file_ids=validation_file_ids or None,
            validation_judge_inputs=validation_judge_inputs or None,
            rejudge_train=(not validation_judge_inputs) and dynamic_judge_enabled and len(steps) > 1,
        )

    best = _select_best_step(steps)
    initial_best_idx = next((i for i, s in enumerate(steps) if s is best), -1)
    final = _final_step_after_crash_rollback(steps, best)
    best_score = _selection_score(best)
    final_score = _selection_score(final)
    # Re-select best under the rule:
    # - If final is (tied-)highest: best = earliest among top-scoring steps, EXCLUDING final
    #   (so best != final; best/final stay distinct checkpoints).
    # - If final is NOT highest: best = latest among top-scoring steps (tie -> latest).
    # The initial best (from _select_best_step) is kept as the crash-rollback baseline
    # for _final_step_after_crash_rollback; we only adjust the reported best here.
    max_score = max((_selection_score(s) for s in steps), default=-1.0)
    final_is_top = final_score >= max_score
    top_candidates = [
        s for s in steps
        if _selection_score(s) >= max_score and (not final_is_top or s is not final)
    ]
    if top_candidates:
        if final_is_top:
            best = top_candidates[0]          # earliest among top-scoring (excl. final)
        else:
            best = top_candidates[-1]         # latest among top-scoring
    # else: only final reaches max -> keep initial best
    best_score = _selection_score(best)
    best_idx = next((i for i, s in enumerate(steps) if s is best), -1)
    final_idx = next((i for i, s in enumerate(steps) if s is final), -1)
    policy_metadata = _best_final_policy_metadata(max_score, final_score, best_idx != initial_best_idx)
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
    _copy_plan_evo_candidate(final, final_dir, assets)
    _copy_plan_evo_candidate(best, best_dir, assets)
    (best_dir / "tip.txt").write_text(f"best is copied from: {best['output_dir']}\n", encoding="utf-8")
    if bf_relation == "same_checkpoint":
        (best_dir / "same_as_final.txt").write_text(
            f"best checkpoint is identical to final (step {best_idx}). "
            "External evaluation scripts should skip this directory.\n",
            encoding="utf-8",
        )
    print_event(f"plan_evo final schema generated: {final_dir / SCHEMA_FILENAME}", module="paper_extract_agent.plan_evo")
    print_event(f"plan_evo best schema generated: {best_dir / SCHEMA_FILENAME}", module="paper_extract_agent.plan_evo")
    _write_json(
        stage_root / "optimization_trace.json",
        {
            "stage_name": "plan_evo",
            "mode": "optimized",
            "dynamic_judge_enabled": dynamic_judge_enabled,
            "selection_rubric_mode": selection_rubric,
            "selection_rubric_source": selection_rubric_source,
            "selection_rubric_sha256": sha256_of(selection_judge_rubric),
            "schema_rounds": schema_rounds,
            "schema_reference_mode": schema_reference_mode,
            "reference_context_max_chars": reference_context_max_chars,
            "textgrad_context_max_chars": textgrad_context_max_chars,
            "reference_files": [str(path) for path in reference_files or []],
            "sample_files": [str(path) for path in sample_files or []],
            "reference_files_status": reference_status,
            "sample_files_status": sample_status,
            "use_pdf_upload": use_pdf_upload,
            "batch_gradient_gating": batch_gradient_gating,
            "iterations": steps,
            "final_source": final["output_dir"],
            "best_source": best["output_dir"],
            **policy_metadata,
            "best_score": best_score,
            "best_round": best_idx,
            "final_score": final_score,
            "final_round": final_idx,
            "best_equals_final": best_equals_final,
            "best_final_relation": bf_relation,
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
            "stage_name": "plan_evo",
            "mode": "optimized_resume_state",
            "completed": True,
            "iterations": len(steps),
            "completed_iterations": len(steps),
            "selection_rubric_mode": selection_rubric,
            "selection_rubric_source": selection_rubric_source,
            "selection_rubric_sha256": sha256_of(selection_judge_rubric),
            "batch_gradient_gating": batch_gradient_gating,
            "final_source": final["output_dir"],
            "best_source": best["output_dir"],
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
    return {
        "assets": {**assets, "initial_prompts": final["prompts"], "judge_rubric": final["judge_rubric"]},
        "framework": final["framework"],
        "schema": final["schema"],
        "best_framework": best["framework"],
        "best_schema": best["schema"],
        "reference_files_status": reference_status,
        "sample_files_status": sample_status,
        "iterations": steps,
        "final_source": final["output_dir"],
        "best_source": best["output_dir"],
        "mode": "optimized",
        "output_dir": str(final_dir),
        "schema_reference_mode": schema_reference_mode,
        "reference_context_max_chars": reference_context_max_chars,
        "textgrad_context_max_chars": textgrad_context_max_chars,
    }


def _generate_plan_evo_assets(
    goal: str,
    llm: Any,
    output_language: str = "auto",
) -> dict[str, Any]:
    """生成并校验 plan_evo 阶段资产。"""
    user_prompt = PLAN_EVO_ASSET_USER_MINIMAL.format(goal=goal)
    user_prompt += _language_asset_instruction(output_language)
    return generate_stage_assets_with_retry(
        llm,
        user_prompt,
        system_prompt=ASSET_GENERATOR_SYSTEM_MINIMAL,
        expected_stage="plan_evo",
    )


def _project_schema_contract_instruction() -> str:
    """Short schema-format reminder for prompts and judges."""
    return (
        "PROJECT SCHEMA CONTRACT: This project uses an internal extraction schema "
        "format, not JSON Schema draft-07. Do not require `$schema` or JSON Schema "
        "`required` arrays."
    )


def _plan_evo_textgrad_artifact_context(
    framework: dict[str, Any],
    schema: dict[str, Any],
    raw_framework: str,
    raw_schema: str,
) -> dict[str, Any]:
    return {
        "framework_schema_meaning": _FRAMEWORK_SCHEMA_MEANING_CONTEXT,
        "framework": framework,
        "schema": schema,
        "raw_framework": raw_framework,
        "raw_schema": raw_schema,
    }



def _normalize_plan_evo_judge_rubric(rubric: Any) -> str:
    """Append the project schema contract to judge rubrics unless already present."""
    text = str(rubric or "").strip()
    contract = _project_schema_contract_instruction()
    if not text:
        return contract
    if "project-specific extraction schema format" in text and "not JSON Schema draft-07" in text:
        return text
    return f"{text.rstrip()}\n\n{contract}"


def _normalize_plan_evo_prompts(prompts: dict[str, Any]) -> dict[str, str]:
    """Force plan_evo output contracts after asset generation or TextGrad updates."""
    normalized = {key: str(value or "").strip() for key, value in dict(prompts or {}).items()}
    normalized.setdefault("plan_prompt", "")
    normalized.setdefault("evo_prompt", "")
    plan_guard = (
        "\n\nNON-NEGOTIABLE CONTRACT: plan_prompt must generate only a reusable "
        "framework JSON from the user goal. The framework "
        "JSON must have top-level keys `domain_name`, `role_description`, and "
        "`key_elements`. `key_elements` must be a non-empty array of objects with "
        "`name`, `description`, and `sub_fields`. Do not output a wrapper key "
        "named `framework`."
    )
    evo_guard = (
        "\n\nNON-NEGOTIABLE CONTRACT: evo_prompt must evolve the provided internal "
        "framework into a comprehensive extraction schema. Return only the schema "
        "object itself. Do not wrap the result under `schema`, `schema.json`, "
        "`final_schema`, `sections`, or metadata keys.\n"
        f"{_project_schema_contract_instruction()}"
    )
    if "NON-NEGOTIABLE CONTRACT: plan_prompt" not in normalized["plan_prompt"]:
        normalized["plan_prompt"] += plan_guard
    if "NON-NEGOTIABLE CONTRACT: evo_prompt" not in normalized["evo_prompt"]:
        normalized["evo_prompt"] += evo_guard
    return normalized


def _language_asset_instruction(output_language: str) -> str:
    """把输出语言约束加入资产生成 meta-prompt。"""
    if str(output_language or "auto").strip().lower() == "english":
        return (
            "\n\nLanguage constraint: generated prompts, judge rules, output contract, "
            "framework.json, schema.json, and downstream artifacts must require English-only output."
        )
    return ""


def _runtime_language_instruction(output_language: str) -> str:
    """把语言约束加入真实 forward 调用，避免中文 goal 把 artifact 拉回中文。"""
    if str(output_language or "auto").strip().lower() == "english":
        return (
            "\nLanguage requirement: write all JSON keys, names, section names, descriptions, "
            "rubric-like text, and artifact content in English only. If the user goal or source "
            "references are Chinese, translate the resulting field names and descriptions into English.\n"
        )
    return ""


def _forward_reference_identity(reference_status: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Return stable reference identities without storing PDF contents."""
    identities: list[dict[str, Any]] = []
    for record in reference_status:
        path_text = str(record.get("path") or record.get("file_ref") or "")
        identity: dict[str, Any] = {
            "path": str(Path(path_text).resolve()) if path_text else "",
            "mode": str(record.get("mode") or ""),
        }
        if path_text:
            path = Path(path_text)
            try:
                stat = path.stat()
            except OSError:
                pass
            else:
                identity["size"] = stat.st_size
                identity["mtime_ns"] = stat.st_mtime_ns
        identities.append(identity)
    return identities


def _forward_llm_identity(llm: Any, substage_llms: dict[str, Any] | None) -> dict[str, Any]:
    """Fingerprint routing settings that can change forward output semantics."""
    identities: dict[str, Any] = {}
    for name in ("framework", "schema_evolution"):
        selected = _substage_llm(substage_llms, name, llm)
        config = getattr(selected, "config", None)
        identities[name] = {
            "api_type": str(getattr(config, "api_type", "") or ""),
            "base_url": str(getattr(config, "base_url", "") or ""),
            "model": str(getattr(config, "model", "") or ""),
            "temperature": getattr(config, "temperature", None),
            "max_tokens": getattr(config, "max_tokens", None),
            "use_responses_file_input": getattr(config, "use_responses_file_input", None),
            "use_json_mode": getattr(config, "use_json_mode", None),
        }
    return identities


def _forward_checkpoint_inputs(
    goal: str,
    prompts: dict[str, Any],
    reference_status: list[dict[str, Any]],
    reference_texts: list[str],
    reference_file_ids: list[str],
    schema_rounds: int,
    schema_reference_mode: str,
    reference_context_max_chars: int,
    output_language: str,
    llm: Any,
    substage_llms: dict[str, Any] | None,
) -> dict[str, Any]:
    inputs = {
        "goal": goal,
        "plan_prompt": str(prompts["plan_prompt"]),
        "evo_prompt": str(prompts["evo_prompt"]),
        "references": _forward_reference_identity(reference_status),
        "fallback_reference_text_sha256": [sha256_of(text) for text in reference_texts] if not reference_status else [],
        "fallback_reference_file_ids": [str(value) for value in reference_file_ids] if not reference_status else [],
        "schema_rounds": max(1, int(schema_rounds)),
        "schema_reference_mode": str(schema_reference_mode or "round_robin").strip().lower(),
        "reference_context_max_chars": int(reference_context_max_chars),
        "output_language": str(output_language or "auto").strip().lower(),
        "llms": _forward_llm_identity(llm, substage_llms),
    }
    encoded = json.dumps(inputs, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return {"fingerprint": hashlib.sha256(encoded).hexdigest(), "inputs": inputs}


def _write_json_atomic(path: Path, data: Any) -> None:
    """Atomically replace a JSON file so interrupted writes remain recoverable."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=str(path.parent))
    temp_path = Path(temp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            json.dump(data, handle, ensure_ascii=False, indent=2)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temp_path, path)
    except BaseException:
        temp_path.unlink(missing_ok=True)
        raise


def _forward_checkpoint_inputs_equivalent(saved: Any, current: Any) -> bool:
    """Allow only the legacy strategy-bullet normalization drift on resume."""
    if not isinstance(saved, dict) or not isinstance(current, dict):
        return False

    def canonical(inputs: dict[str, Any]) -> dict[str, Any]:
        result = dict(inputs)
        try:
            prompts = _ensure_strategy_patch_blocks({
                "plan_prompt": str(result["plan_prompt"]),
                "evo_prompt": str(result["evo_prompt"]),
            })
        except (KeyError, TypeError, ValueError):
            return result
        result.update(prompts)
        return result

    return canonical(saved) == canonical(current)


def _save_forward_checkpoint(
    checkpoint_path: Path,
    checkpoint_identity: dict[str, Any],
    *,
    raw_framework: str,
    framework: dict[str, Any],
    raw_schema: str,
    schema: dict[str, Any],
    completed_rounds: int,
    latest_reference_paths: list[str] | None = None,
    format_corrected: bool = False,
) -> None:
    payload = {
        "version": FORWARD_CHECKPOINT_VERSION,
        "stage_name": "plan_evo_forward",
        **checkpoint_identity,
        "completed_rounds": int(completed_rounds),
        "latest_reference_paths": latest_reference_paths or [],
        "format_corrected": bool(format_corrected),
        "raw_framework": raw_framework,
        "framework": framework,
        "raw_schema": raw_schema,
        "schema": schema,
    }
    _write_json_atomic(checkpoint_path, payload)


def _load_forward_checkpoint(
    checkpoint_path: Path,
    checkpoint_identity: dict[str, Any],
    max_rounds: int,
) -> dict[str, Any] | None:
    if not checkpoint_path.exists():
        return None
    try:
        checkpoint = json.loads(checkpoint_path.read_text(encoding="utf-8"))
        if not isinstance(checkpoint, dict):
            raise ValueError("checkpoint root is not an object")
        if checkpoint.get("version") != FORWARD_CHECKPOINT_VERSION:
            raise ValueError("unsupported checkpoint version")
        if checkpoint.get("stage_name") != "plan_evo_forward":
            raise ValueError("unexpected checkpoint stage")
        if checkpoint.get("fingerprint") != checkpoint_identity["fingerprint"]:
            if _forward_checkpoint_inputs_equivalent(
                checkpoint.get("inputs"), checkpoint_identity.get("inputs")
            ):
                print_event(
                    "plan_evo forward checkpoint accepted after legacy strategy-patch "
                    f"normalization compatibility check: {checkpoint_path}",
                    level="WARNING",
                    module="paper_extract_agent.plan_evo",
                )
            else:
                print_event(
                    f"plan_evo forward checkpoint ignored: input fingerprint mismatch: {checkpoint_path}",
                    level="WARNING",
                    module="paper_extract_agent.plan_evo",
                )
                return None
        completed_rounds = int(checkpoint.get("completed_rounds", -1))
        if completed_rounds < 0 or completed_rounds > max_rounds:
            raise ValueError(f"invalid completed_rounds={completed_rounds}")
        framework = checkpoint.get("framework")
        schema = checkpoint.get("schema")
        if not isinstance(framework, dict) or not isinstance(schema, dict):
            raise ValueError("checkpoint framework/schema is not an object")
        validate_schema(schema)
        return checkpoint
    except Exception as exc:
        print_event(
            f"plan_evo forward checkpoint ignored: {type(exc).__name__}: {exc}: {checkpoint_path}",
            level="WARNING",
            module="paper_extract_agent.plan_evo",
        )
        return None


def _run_plan_evo_forward(
    goal: str,
    llm: Any,
    prompts: dict[str, Any],
    reference_texts: list[str] | None = None,
    reference_file_ids: list[str] | None = None,
    reference_status: list[dict[str, Any]] | None = None,
    schema_rounds: int = 1,
    schema_reference_mode: str = "round_robin",
    reference_context_max_chars: int = 0,
    output_language: str = "auto",
    substage_llms: dict[str, Any] | None = None,
    checkpoint_path: Path | None = None,
) -> tuple[str, dict[str, Any], str, dict[str, Any]]:
    """Generate framework/schema and resume from the last committed schema round."""
    reference_status = reference_status or []
    reference_texts = reference_texts if reference_texts is not None else _reference_texts(reference_status)
    reference_file_ids = reference_file_ids if reference_file_ids is not None else _reference_file_ids(reference_status)
    max_rounds = max(1, int(schema_rounds))
    checkpoint_identity = _forward_checkpoint_inputs(
        goal,
        prompts,
        reference_status,
        reference_texts,
        reference_file_ids,
        max_rounds,
        schema_reference_mode,
        reference_context_max_chars,
        output_language,
        llm,
        substage_llms,
    )
    checkpoint = (
        _load_forward_checkpoint(checkpoint_path, checkpoint_identity, max_rounds)
        if checkpoint_path is not None
        else None
    )
    if checkpoint is not None:
        raw_framework = str(checkpoint.get("raw_framework", ""))
        framework = dict(checkpoint["framework"])
        raw_schema = str(checkpoint.get("raw_schema", ""))
        schema = dict(checkpoint["schema"])
        start_round = int(checkpoint["completed_rounds"])
        print_event(
            f"plan_evo forward checkpoint loaded; resuming schema evolution at round "
            f"{start_round + 1}/{max_rounds}" if start_round < max_rounds else
            f"plan_evo forward checkpoint loaded; all {max_rounds} schema evolution rounds are complete",
            module="paper_extract_agent.plan_evo",
        )
    else:
        raw_framework, framework = _generate_framework_with_retry(
            goal,
            _substage_llm(substage_llms, "framework", llm),
            str(prompts["plan_prompt"]),
            output_language=output_language,
        )
        schema = framework_to_initial_schema(framework)
        raw_schema = ""
        start_round = 0
        if checkpoint_path is not None:
            _save_forward_checkpoint(
                checkpoint_path,
                checkpoint_identity,
                raw_framework=raw_framework,
                framework=framework,
                raw_schema=raw_schema,
                schema=schema,
                completed_rounds=0,
            )
            print_event(
                f"plan_evo forward checkpoint committed after framework generation: {checkpoint_path}",
                module="paper_extract_agent.plan_evo",
            )

    round_status: list[dict[str, Any]] = []
    round_reference_texts = reference_texts
    round_reference_file_ids = reference_file_ids
    for round_index in range(start_round, max_rounds):
        round_status = _select_schema_round_reference(
            reference_status,
            round_index,
            max_rounds,
            schema_reference_mode,
        )
        round_reference_texts = _reference_texts(round_status) if round_status else reference_texts
        round_reference_file_ids = _reference_file_ids(round_status) if round_status else reference_file_ids
        _log_schema_round_reference(round_index, max_rounds, round_status)
        raw_schema, schema = _generate_schema_with_retry(
            goal,
            _substage_llm(substage_llms, "schema_evolution", llm),
            framework,
            schema,
            str(prompts["evo_prompt"]),
            reference_texts=round_reference_texts,
            reference_file_ids=round_reference_file_ids,
            round_index=round_index,
            max_rounds=max_rounds,
            reference_context_max_chars=reference_context_max_chars,
            output_language=output_language,
        )
        if checkpoint_path is not None:
            latest_paths = [str(record.get("path") or record.get("file_ref") or "") for record in round_status]
            _save_forward_checkpoint(
                checkpoint_path,
                checkpoint_identity,
                raw_framework=raw_framework,
                framework=framework,
                raw_schema=raw_schema,
                schema=schema,
                completed_rounds=round_index + 1,
                latest_reference_paths=latest_paths,
            )
            print_event(
                f"plan_evo forward checkpoint committed after schema evolution round "
                f"{round_index + 1}/{max_rounds}: {checkpoint_path}",
                module="paper_extract_agent.plan_evo",
            )
    validate_schema(schema)
    # ── post-generation format guard ──────────────────────────────────
    # TextGrad optimization can corrupt the schema prompt to the point
    # where the LLM emits a JSON-Schema-draft-07 wrapper ({"items": …},
    # {"type": "object", "properties": …}) instead of the project format.
    # When this happens, re-run the final evolution round with a format
    # hint injected into the prompt so the LLM self-corrects.
    try:
        _assert_project_schema_format(schema)
    except ValueError as exc:
        final_round_index = max_rounds - 1
        round_status = _select_schema_round_reference(
            reference_status,
            final_round_index,
            max_rounds,
            schema_reference_mode,
        )
        round_reference_texts = _reference_texts(round_status) if round_status else reference_texts
        round_reference_file_ids = _reference_file_ids(round_status) if round_status else reference_file_ids
        _log_schema_round_reference(final_round_index, max_rounds, round_status)
        print_event(
            f"schema after round {final_round_index} has invalid project format: {exc}; "
            "retrying final round with format correction hint",
            level="WARNING",
            module="paper_extract_agent.plan_evo",
        )
        raw_schema, schema = _generate_schema_with_retry(
            goal,
            _substage_llm(substage_llms, "schema_evolution", llm),
            framework,
            schema,
            str(prompts["evo_prompt"]),
            reference_texts=round_reference_texts,
            reference_file_ids=round_reference_file_ids,
            round_index=final_round_index,
            max_rounds=max_rounds,
            reference_context_max_chars=reference_context_max_chars,
            output_language=output_language,
            _format_correction_hint=str(exc),
        )
        validate_schema(schema)
        if checkpoint_path is not None:
            latest_paths = [str(record.get("path") or record.get("file_ref") or "") for record in round_status]
            _save_forward_checkpoint(
                checkpoint_path,
                checkpoint_identity,
                raw_framework=raw_framework,
                framework=framework,
                raw_schema=raw_schema,
                schema=schema,
                completed_rounds=max_rounds,
                latest_reference_paths=latest_paths,
                format_corrected=True,
            )
            print_event(
                f"plan_evo forward checkpoint committed after final format correction: {checkpoint_path}",
                module="paper_extract_agent.plan_evo",
            )
    return raw_framework, framework, raw_schema, schema


def _validate_schema_rounds(reference_files: list[Path], schema_rounds: int, schema_reference_mode: str = "round_robin") -> None:
    """校验 schema_rounds 与 reference 使用模式是否匹配。"""
    reference_count = len(reference_files)
    rounds = max(1, int(schema_rounds))
    mode = str(schema_reference_mode or "round_robin").strip().lower()
    if mode not in {"round_robin", "chunked"}:
        raise ValueError("plan_evo.schema_reference_mode must be one of: chunked/round_robin")
    if reference_count == 0:
        return
    if mode == "round_robin" and rounds % reference_count != 0:
        raise ValueError(
            "plan_evo.schema_rounds must be divisible by the number of plan_evo.reference_pdfs "
            f"when schema_reference_mode='round_robin': schema_rounds={rounds}, reference_pdfs={reference_count}"
        )
    if mode == "chunked" and reference_count % rounds != 0:
        raise ValueError(
            "the number of plan_evo.reference_pdfs must be divisible by plan_evo.schema_rounds "
            f"when schema_reference_mode='chunked': reference_pdfs={reference_count}, schema_rounds={rounds}"
        )


def _assert_project_schema_format(schema: dict[str, Any]) -> None:
    """Lightweight check that schema top-level keys are project-format sections.

    Catches TextGrad-drift cases where the LLM emits a JSON-Schema-draft-07
    wrapper (e.g. ``{"items": …}`` or ``{"$schema": …}``) instead of the
    project-specific section dict.  Raises ValueError with a description
    suitable for injection as a format correction hint.

    This is a soft bound — it does *not* replace validate_schema() (which
    checks structural contract), but catches drift *before* the malformed
    schema enters the downstream pipeline.
    """
    if not isinstance(schema, dict):
        raise ValueError("schema is not a dict")
    if not schema:
        raise ValueError("schema is empty")
    keys = list(schema.keys())

    # 1. detect JSON-Schema-draft wrappers
    draft_keys = {"$schema", "$id", "$defs", "$ref", "definitions", "title"}
    found_draft = [k for k in keys if k in draft_keys]
    if found_draft:
        raise ValueError(
            f"top-level keys contain JSON-Schema-Draft meta-keys: {found_draft}. "
            "Top-level keys must be scientific section names only."
        )

    # 2. detect collapsed-wrappers — single section named after a draft-ism
    wrapper_names = {"items", "properties", "schema", "final_schema", "schema_json"}
    if len(keys) == 1 and keys[0] in wrapper_names:
        raise ValueError(
            f"schema has a single top-level key '{keys[0]}' which looks like a JSON-Schema "
            "wrapper. Each top-level key must be a meaningful scientific section "
            "(e.g. section_name_1, section_name_2, section_name_3)."
        )

    # 3. detect pathologically narrow schemas (< 3 sections)
    if len(keys) < 3:
        raise ValueError(
            f"schema has only {len(keys)} top-level section(s), which is too few for meaningful "
            "scientific extraction. A reasonable schema requires at least 3 sections covering "
            "section_name_1, section_name_2, section_name_3, or similar."
        )


def _select_schema_round_reference(
    reference_status: list[dict[str, Any]],
    round_index: int,
    max_rounds: int,
    schema_reference_mode: str = "round_robin",
) -> list[dict[str, Any]]:
    """选择当前 schema 演化轮使用的 reference 文献。"""
    if not reference_status:
        return []
    mode = str(schema_reference_mode or "round_robin").strip().lower()
    if mode == "chunked":
        chunk_size = max(1, len(reference_status) // max(1, int(max_rounds)))
        start = round_index * chunk_size
        end = start + chunk_size
        return reference_status[start:end]
    return [reference_status[round_index % len(reference_status)]]


def _log_schema_round_reference(round_index: int, max_rounds: int, round_status: list[dict[str, Any]]) -> None:
    """记录每轮 schema 演化实际使用的 reference 文件。"""
    if not round_status:
        return
    names = [
        Path(str(record.get("path", ""))).name or "<unknown>"
        for record in round_status
    ]
    print_event(
        "schema evolution round "
        f"{round_index + 1}/{max_rounds}: using reference {', '.join(names)}",
        module="paper_extract_agent.plan_evo",
    )


def _generate_framework_with_retry(
    goal: str,
    llm: Any,
    plan_prompt: str,
    reference_texts: list[str] | None = None,
    reference_file_ids: list[str] | None = None,
    output_language: str = "auto",
) -> tuple[str, dict[str, Any]]:
    """生成 framework；旧流程语义要求 framework 只来自用户 goal，不读取 PDF。"""
    if reference_texts or reference_file_ids:
        print_event(
            "framework generation ignores reference PDF context; reference PDFs are used only for schema evolution",
            level="INFO",
            module="paper_extract_agent.plan_evo",
        )
    last_raw = ""
    last_error = ""
    retry_instruction = ""
    for attempt in range(2):
        raw = generate_text(
            llm,
            (
                f"Goal:\n{goal}\n\n"
                f"Instruction:\n{plan_prompt}\n\n"
                "Return ONLY valid JSON with top-level keys: domain_name, role_description, key_elements.\n"
                "key_elements must be a non-empty array of objects with name, description, sub_fields.\n"
                f"{_runtime_language_instruction(output_language)}"
                f"{retry_instruction}"
            ),
            json_mode=True,
        )
        last_raw = raw
        try:
            return raw, parse_framework_output(goal, raw)
        except ValueError as exc:
            last_error = str(exc)
            try:
                repaired_raw = _repair_plan_evo_json(
                    llm,
                    kind="framework",
                    goal=goal,
                    bad_raw=raw,
                    error=last_error,
                    output_language=output_language,
                )
                last_raw = repaired_raw
                return repaired_raw, parse_framework_output(goal, repaired_raw)
            except ValueError as repair_exc:
                last_error = f"{last_error}; repair failed: {repair_exc}"
            retry_instruction = (
                "\nRETRY INSTRUCTION:\n"
                "The previous response was invalid. Do not explain. Do not use markdown. "
                "Return one JSON object only."
            )
            if attempt == 0:
                continue
    raise RuntimeError(
        "Failed to generate valid framework JSON after 2 attempts. "
        f"Last error: {last_error}. Last response preview: {last_raw[:800]}"
    )


def _generate_schema_with_retry(
    goal: str,
    llm: Any,
    framework: dict[str, Any],
    initial_schema: dict[str, Any],
    evo_prompt: str,
    reference_texts: list[str] | None = None,
    reference_file_ids: list[str] | None = None,
    round_index: int = 0,
    max_rounds: int = 1,
    reference_context_max_chars: int = 0,
    output_language: str = "auto",
    _format_correction_hint: str = "",
) -> tuple[str, dict[str, Any]]:
    """生成 schema.json；若第一次不是合法 schema，则重试一次。

    Args:
        _format_correction_hint: When set (non-empty), prepends a format
            correction directive to the prompt. Used by the post-generation
            guard in _run_plan_evo_forward when TextGrad drift produces a
            schema that is structurally valid but has an invalid top-level
            format (e.g. wrapped under ``items`` or JSON-Schema meta-keys).
    """
    last_raw = ""
    last_error = ""
    retry_instruction = ""
    format_hint_block = (
        f"\n\nFORMAT CORRECTION HINT:\n{_format_correction_hint}\n"
        "Revise the schema so that every top-level key is a meaningful scientific "
        "section name (e.g. section_name_1, section_name_2, section_name_3).\n"
        if _format_correction_hint else ""
    )
    base_prompt = (
        "Goal:\n"
        + goal
        + "\n\nFramework:\n"
        + json.dumps(framework, ensure_ascii=False, indent=2)
        + "\n\nInitial schema:\n"
        + json.dumps(initial_schema, ensure_ascii=False, indent=2)
        + "\n\n"
        + _format_reference_context(reference_texts or [], max_chars=reference_context_max_chars)
        + f"\n\nSchema evolution round: {round_index + 1}/{max_rounds}\n"
        + "\n\nInstruction:\n"
        + evo_prompt
        + _runtime_language_instruction(output_language)
        + format_hint_block
    )
    for attempt in range(2):
        raw = _generate_with_reference_files(llm, base_prompt + retry_instruction, reference_file_ids or [], json_mode=True)
        last_raw = raw
        parsed = extract_json_value(raw)
        try:
            if not isinstance(parsed, (dict, list)):
                raise ValueError("schema response is not a JSON object or section list")
            schema = normalize_schema(parsed)
            return raw, schema
        except ValueError as exc:
            last_error = str(exc)
            try:
                repaired_raw = _repair_plan_evo_json(
                    llm,
                    kind="schema",
                    goal=goal,
                    bad_raw=raw,
                    error=last_error,
                    framework=framework,
                    initial_schema=initial_schema,
                    output_language=output_language,
                    reference_file_ids=reference_file_ids,
                )
                last_raw = repaired_raw
                repaired = extract_json_value(repaired_raw)
                if not isinstance(repaired, (dict, list)):
                    raise ValueError("repaired schema response is not a JSON object or section list")
                return repaired_raw, normalize_schema(repaired)
            except ValueError as repair_exc:
                last_error = f"{last_error}; repair failed: {repair_exc}"
            retry_instruction = (
                "\n\nRETRY INSTRUCTION:\n"
                "The previous schema was invalid. Return a non-empty JSON object where each top-level "
                "section has type='object' and properties={...}. Do not include metadata keys or wrapper keys."
            )
            if attempt == 0:
                continue
    raise RuntimeError(
        "Failed to generate valid schema JSON after 2 attempts. "
        f"Last error: {last_error}. Last response preview: {last_raw[:800]}"
    )


def _repair_plan_evo_json(
    llm: Any,
    kind: str,
    goal: str,
    bad_raw: str,
    error: str,
    framework: dict[str, Any] | None = None,
    initial_schema: dict[str, Any] | None = None,
    output_language: str = "auto",
    reference_file_ids: list[str] | None = None,
) -> str:
    """Ask the LLM to repair a malformed plan_evo JSON artifact before rerunning the whole substep."""
    normalized_kind = str(kind).strip().lower()
    if normalized_kind == "framework":
        contract = (
            "Repair invalid framework JSON. Return ONLY one JSON object with top-level keys "
            "domain_name, role_description, key_elements. key_elements must be a non-empty array "
            "of objects with name, description, sub_fields. Do not wrap under framework."
        )
    elif normalized_kind == "schema":
        contract = (
            "Repair invalid schema JSON. Return ONLY the schema object itself. Do not wrap under "
            "schema, schema.json, final_schema, sections, metadata, or schema_metadata. Each top-level "
            "section must be an object section with type='object' and non-empty properties."
        )
    else:
        raise ValueError(f"unsupported plan_evo repair kind: {kind}")
    context = ""
    if framework is not None:
        context += "\n\nFramework:\n" + json.dumps(framework, ensure_ascii=False, indent=2)
    if initial_schema is not None:
        context += "\n\nInitial schema:\n" + json.dumps(initial_schema, ensure_ascii=False, indent=2)
    repair_prompt = (
        f"{contract}\n\n"
        f"Goal:\n{goal}"
        f"{context}\n\n"
        f"Parser error:\n{error}\n\n"
        f"Invalid JSON/text to repair:\n{bad_raw}\n"
        f"{_runtime_language_instruction(output_language)}"
    )
    return _generate_with_reference_files(
        llm,
        repair_prompt,
        reference_file_ids or [],
        json_mode=True,
    )


def _judge_plan_evo(
    goal: str,
    llm: Any,
    assets: dict[str, Any],
    framework: dict[str, Any],
    schema: dict[str, Any],
    reference_texts: list[str] | None = None,
    reference_file_ids: list[str] | None = None,
    reference_context_max_chars: int = 0,
) -> str:
    """评价当前 framework/schema 候选，作为下一轮 prompt 改写依据。"""
    return _generate_with_reference_files(
        llm,
        "Judge this plan_evo candidate.\n\n"
        f"Goal:\n{goal}\n\n"
        f"{_plan_evo_judge_pipeline_context()}\n\n"
        f"{_project_schema_contract_instruction()}\n\n"
        f"Output contract:\n{json.dumps(assets['output_contract'], ensure_ascii=False, indent=2)}\n\n"
        f"{_format_reference_context(reference_texts or [], max_chars=reference_context_max_chars)}"
        f"Framework:\n{json.dumps(framework, ensure_ascii=False, indent=2)}\n\n"
        f"Schema:\n{json.dumps(schema, ensure_ascii=False, indent=2)}\n\n"
        "Return ONLY JSON with this exact schema:\n"
        "{\n"
        '  "score": <0.0-10.0 with one decimal place>,\n'
        '  "failure_modes": [<list of specific failure categories observed in this artifact>],\n'
        '  "prompt_revision_instructions": [\n'
        "    <concrete, actionable instructions for rewriting the plan_evo prompts "
        "to fix the observed failures. Each instruction must be a sentence that starts "
        "with which prompt key it targets (plan_prompt or evo_prompt) and what to change. "
        "Example: 'In plan_prompt, add a constraint that key_elements must cover all "
        "major domain dimensions even if no reference PDF mentions them.' "
        "Do not evaluate the artifact here; describe what the prompt must say differently.>\n"
        "  ],\n"
        '  "do_not_change": [<parts of the prompts that are working well and must be preserved>],\n'
        '  "risk_if_revised": [<risks if prompt_revision_instructions are followed naively>]\n'
        "}\n\n"
        "Scoring: score from 0.0 to 10.0 with ONE decimal place (e.g. 7.5, 8.0, 4.5). "
        "10.0 means flawless schema with zero failures; 0.0 means completely unusable. "
        "Use the full range and the decimal granularity: 0.0-3.0 unusable, 4.0-5.0 partial, "
        "6.0-7.0 acceptable, 8.0-9.0 strong, 10.0 exceptional. If the artifact drops a "
        "framework key_element or has paper-specific field names, score at most 6.0."
        f"{_JUDGE_STRICTNESS_CLAUSE}",
        reference_file_ids or [],
        system_prompt=str(assets.get("judge_rubric", "") or "").strip(),
        json_mode=True,
    )


def _judge_plan_evo_single(
    goal: str,
    llm: Any,
    assets: dict[str, Any],
    framework: dict[str, Any],
    schema: dict[str, Any],
    single_reference_text: str,
    single_reference_file_id: str | None = None,
    reference_context_max_chars: int = 0,
) -> str:
    """Per-reference-document variant of ``_judge_plan_evo``.

    Judges the schema against a SINGLE reference PDF. When called in parallel
    for each sample PDF and the scores are averaged, different optimization
    steps produce differentiated scores (schema that covers more papers scores
    higher), breaking the score ceiling that afflicts the single all-papers
    judge.
    """
    context_text = (
        single_reference_text
        if int(reference_context_max_chars) <= 0
        else single_reference_text[:reference_context_max_chars]
    )
    reference_block = (
        f"Reference document excerpt:\n{context_text}\n\n"
        if context_text else ""
    )
    return _generate_with_reference_files(
        llm,
        "Judge this plan_evo candidate against the provided reference document.\n\n"
        f"Goal:\n{goal}\n\n"
        f"{_plan_evo_judge_pipeline_context()}\n\n"
        f"{_project_schema_contract_instruction()}\n\n"
        f"{reference_block}"
        f"Framework:\n{json.dumps(framework, ensure_ascii=False, indent=2)}\n\n"
        f"Schema:\n{json.dumps(schema, ensure_ascii=False, indent=2)}\n\n"
        "Evaluate whether this schema captures all the key information categories "
        "present in THIS reference document. A schema that misses categories the "
        "paper covers should score lower.\n\n"
        "Return ONLY JSON with this exact schema:\n"
        "{\n"
        '  "score": <0.0-10.0 with one decimal place>,\n'
        '  "failure_modes": [<specific failure categories>],\n'
        '  "prompt_revision_instructions": [<instructions targeting plan_prompt or evo_prompt>],\n'
        '  "do_not_change": [<well-working parts>],\n'
        '  "risk_if_revised": [<risks>]\n'
        "}\n\n"
        "Scoring: score from 0.0 to 10.0 with ONE decimal place (e.g. 7.5, 8.0, 4.5). "
        "10.0 means the schema can represent all key information in THIS document; "
        "0.0 means completely unusable. Use the full range and the decimal granularity: "
        "0.0-3.0 unusable, 4.0-5.0 partial, 6.0-7.0 acceptable, 8.0-9.0 strong, 10.0 exceptional."
        f"{_JUDGE_STRICTNESS_CLAUSE}",
        [single_reference_file_id] if single_reference_file_id else [],
        system_prompt=str(assets.get("judge_rubric", "") or "").strip(),
        json_mode=True,
    )





def _best_final_policy_metadata(max_score: float, final_score: float, best_adjusted: bool) -> dict[str, Any]:
    """Describe the final-aware best checkpoint reporting policy."""
    return {
        "best_selection_policy": "highest_score_distinct_from_final_when_possible",
        "best_selection_policy_note": (
            "Select a high-scoring checkpoint for best while keeping best and final "
            "distinct when possible; if final is top-scoring, report the earliest "
            "other top-scoring checkpoint as best."
        ),
        "max_score": float(max_score),
        "final_is_top_score": float(final_score) >= float(max_score),
        "reported_best_adjusted_for_distinct_checkpoint": bool(best_adjusted),
    }


def _validation_is_complete(step: dict[str, Any]) -> bool:
    """Return whether a validation-configured step scored every held-out PDF."""
    if str(step.get("selection_score_source", "train")) != "validation":
        return True
    expected = [str(label) for label in step.get("validation_expected_document_labels", [])]
    details = step.get("validation_per_doc_details")
    if not expected or not isinstance(details, list) or len(details) != len(expected):
        return False
    if [str(item.get("doc", "")) for item in details if isinstance(item, dict)] != expected:
        return False
    try:
        scores_complete = all(
            isinstance(item, dict)
            and item.get("score") is not None
            and float(item["score"]) >= 0
            for item in details
        )
        score = step.get("validation_score")
        return scores_complete and score is not None and float(score) >= 0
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
            "No plan_evo checkpoint completed held-out validation for every configured document "
            f"({labels or 'validation set unavailable'}). Resume or retry validation; "
            "train scores cannot select best/final when validation is configured."
        )
    return eligible


def _selection_score(step: dict[str, Any]) -> float:
    """Return the comparable score, never falling back from held-out validation."""
    if str(step.get("selection_score_source", "train")) == "validation":
        if not _validation_is_complete(step):
            return -1.0
        return float(step["validation_score"])
    return float(step.get("score", -1.0))


def _select_best_step(steps: list[dict[str, Any]]) -> dict[str, Any]:
    """选择分数最高的候选;并列时选最早出现的（和 final 错开）。

    Validation-configured runs must select only checkpoints with a complete
    held-out score; they never fall back to a train score.
    """
    if not steps:
        raise ValueError("optimization produced no plan_evo candidates")
    candidates = _validation_eligible_steps(steps) if any(
        step.get("selection_score_source") == "validation" for step in steps
    ) else steps
    return max(enumerate(candidates), key=lambda item: (_selection_score(item[1]), -item[0]))[1]


def _rejudge_steps_under_final_rubric(
    steps: list[dict[str, Any]],
    llm: Any,
    final_rubric: str,
    goal: str,
    reference_texts: list[str] | None = None,
    reference_file_ids: list[str] | None = None,
    reference_context_max_chars: int = 0,
    output_language: str = "auto",
    sample_texts: list[str] | None = None,
    sample_file_ids: list[str] | None = None,
    sample_judge_inputs: list[dict[str, str]] | None = None,
    substage_llms: dict[str, Any] | None = None,
    validation_texts: list[str] | None = None,
    validation_file_ids: list[str] | None = None,
    validation_judge_inputs: list[dict[str, str]] | None = None,
    rejudge_train: bool = True,
) -> None:
    """用同一份最终 rubric 重新给所有历史 step 打分,消除 dynamic judge 累积偏差。

    dynamic_judge 每轮追加 rubric,导致早期 step 在宽松 rubric 下打分、后期 step
    在累积严苛 rubric 下打分,score 之间不可比——best 几乎总是第 1 轮,TextGrad
    的优化成果在 score 上体现不出来。这里在循环结束后,用最后一份 rubric 把每个
    step 的 framework/schema 重新判一遍,把 ``score`` 更新为 rejudged 分数,原始
    分数保留在 ``raw_score`` 供审计。打分失败的 step 沿用原分。

    只在 dynamic_judge 开启且 step 数 > 1 时调用(否则 rubric 没有累积漂移)。

    Scoring mirrors the forward multi-sample judge: each step is scored against
    every sample PDF in parallel (ThreadPoolExecutor, max_workers=4) and the
    per-doc scores are averaged. This keeps rejudge scoring aligned with the
    forward judge's per-document scoring, so rejudged scores are directly
    comparable to forward scores (instead of the old single-call all-PDFs score
    that used a different judging口径).
    """
    if len(steps) <= 1 and not (validation_texts or validation_judge_inputs):
        return
    rejudged_rubric = _normalize_plan_evo_judge_rubric(final_rubric)
    # Prefer status-derived inputs so text fallback and PDF references stay
    # aligned. The legacy lists remain a compatibility fallback for callers.
    sample_judge_inputs = sample_judge_inputs or _legacy_judge_inputs(sample_texts, sample_file_ids)
    validation_judge_inputs = validation_judge_inputs or _legacy_judge_inputs(
        validation_texts, validation_file_ids
    )
    doc_inputs = sample_judge_inputs or _legacy_judge_inputs(reference_texts, reference_file_ids)
    use_per_doc = bool(doc_inputs)
    max_workers = len(doc_inputs) if use_per_doc else 1
    _shared_config = getattr(llm, "config", None)
    _usage_tracker = getattr(llm, "usage_tracker", None)

    def _judge_one_doc(step: dict[str, Any], doc_input: dict[str, str]) -> tuple[dict[str, Any], str, float]:
        """Judge one step against one document. Returns (step, feedback, score)."""
        # Each thread gets its own LLMClient to avoid sharing SDK-internal
        # connection state across threads (mirrors forward multi-sample judge).
        thread_llm = llm
        if substage_llms is not None:
            thread_llm = _substage_llm(substage_llms, "judge", llm)
        if _shared_config is not None and thread_llm is llm:
            from .llm import LLMClient as _LLMClient
            thread_llm = _LLMClient(_shared_config, usage_tracker=_usage_tracker)
        assets = dict(step.get("assets") or {})
        assets["judge_rubric"] = rejudged_rubric
        framework = step.get("framework")
        schema = step.get("schema")
        if use_per_doc:
            fb = _judge_plan_evo_single(
                goal, thread_llm, assets, framework, schema,
                doc_input["text"], doc_input["file_ref"] or None,
                reference_context_max_chars=reference_context_max_chars,
            )
        else:
            fb = _judge_plan_evo(
                goal, thread_llm, assets, framework, schema,
                reference_texts=reference_texts,
                reference_file_ids=reference_file_ids,
                reference_context_max_chars=reference_context_max_chars,
            )
        return step, fb, _parse_score(fb)

    # Snapshot raw scores before rejudge overwrites them.
    for step in steps:
        step["raw_score"] = float(step.get("score", -1.0))

    if rejudge_train and use_per_doc:
        # Per-document parallel rejudge: submit (step, doc) pairs to the pool.
        jobs = []
        for step in steps:
            framework = step.get("framework")
            schema = step.get("schema")
            if not isinstance(framework, dict) or not isinstance(schema, dict):
                continue
            for di in range(len(doc_inputs)):
                jobs.append((step, di))
        per_step_scores: dict[int, list[float]] = {}
        per_step_feedbacks: dict[int, list[str]] = {}
        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            futures = {
                executor.submit(_judge_one_doc, step, doc_inputs[di]): (step, di)
                for (step, di) in jobs
            }
            for future in as_completed(futures):
                step, di = futures[future]
                try:
                    _, fb, s = future.result()
                except Exception as exc:  # noqa: BLE001 - best-effort per-doc
                    print_event(
                        f"plan_evo rejudge per-doc failed for step {step.get('index')} doc {di}: "
                        f"{type(exc).__name__}: {exc}",
                        level="WARNING",
                        module="paper_extract_agent.plan_evo",
                    )
                    continue
                sidx = step.get("index", -1)
                per_step_scores.setdefault(sidx, []).append(s)
                per_step_feedbacks.setdefault(sidx, []).append(fb)
        for step in steps:
            sidx = step.get("index", -1)
            scores_for_step = [s for s in per_step_scores.get(sidx, []) if s >= 0]
            if scores_for_step:
                step["rejudge_feedback"] = "\n\n---\n\n".join(per_step_feedbacks.get(sidx, []))
                step["rejudge_per_doc_scores"] = list(per_step_scores.get(sidx, []))
                step["score"] = sum(scores_for_step) / len(scores_for_step)
            # else: keep raw score (all per-doc calls failed)
    elif rejudge_train:
        # Fallback: single-call rejudge per step (legacy path).
        for step in steps:
            framework = step.get("framework")
            schema = step.get("schema")
            if not isinstance(framework, dict) or not isinstance(schema, dict):
                continue
            assets = dict(step.get("assets") or {})
            assets["judge_rubric"] = rejudged_rubric
            try:
                feedback = _judge_plan_evo(
                    goal,
                    llm,
                    assets,
                    framework,
                    schema,
                    reference_texts=reference_texts,
                    reference_file_ids=reference_file_ids,
                    reference_context_max_chars=reference_context_max_chars,
                )
                rejudged = _parse_score(feedback)
            except Exception as exc:  # noqa: BLE001 - rejudge 是 best-effort,不阻断主流程
                print_event(
                    f"plan_evo rejudge failed for step {step.get('index')}; keeping raw score. "
                    f"{type(exc).__name__}: {exc}",
                    level="WARNING",
                    module="paper_extract_agent.plan_evo",
                )
                continue
            if rejudged >= 0:
                step["rejudge_feedback"] = feedback
                step["score"] = rejudged
    # Rejudge validation docs under final rubric when validation exists.
    # Symmetric to extract_review rejudge: each step with validation data
    # gets its validation_score recomputed under the final rubric so that
    # best/final selection is not biased by per-iteration rubric drift.
    has_validation = bool(validation_judge_inputs)
    if validation_judge_inputs:
        for step in steps:
            v_score = step.get("validation_score")
            if v_score is not None and float(v_score) >= 0:
                step["raw_validation_score"] = float(v_score)
            framework = step.get("framework")
            schema = step.get("schema")
            if framework is None or schema is None:
                continue
            assets = dict(step.get("assets") or {})
            assets["judge_rubric"] = rejudged_rubric
            expected_labels = [item["label"] for item in validation_judge_inputs]
            step["validation_expected_document_labels"] = expected_labels
            v_per_doc_details: list[dict[str, Any]] = []
            v_feedbacks: list[str] = []
            for doc_input in validation_judge_inputs:
                detail: dict[str, Any] = {
                    "doc": doc_input["label"],
                    "score": None,
                    "status": "failed",
                    "error": "",
                }
                for attempt in range(2):
                    try:
                        fb = _judge_plan_evo_single(
                            goal, llm, assets, framework, schema,
                            doc_input["text"], doc_input["file_ref"] or None,
                            reference_context_max_chars=reference_context_max_chars,
                        )
                        s = _parse_score(fb)
                        if s < 0:
                            raise ValueError("validation judge returned no valid score")
                        v_feedbacks.append(fb)
                        detail.update({"score": s, "status": "scored", "error": ""})
                        break
                    except Exception as exc:  # noqa: BLE001 - best-effort final validation
                        detail["error"] = f"{type(exc).__name__}: {exc}"
                        if attempt == 0:
                            print_event(
                                f"plan_evo validation rejudge retry 1/1 for step {step.get('index')} "
                                f"{doc_input['label']}: {detail['error']}",
                                level="WARNING",
                                module="paper_extract_agent.plan_evo",
                            )
                        else:
                            print_event(
                                f"plan_evo validation rejudge failed after retry for step {step.get('index')} "
                                f"{doc_input['label']}: {detail['error']}",
                                level="WARNING",
                                module="paper_extract_agent.plan_evo",
                            )
                v_per_doc_details.append(detail)
            step["validation_rejudge_feedback"] = "\n\n---\n\n".join(fb for fb in v_feedbacks if fb)
            step["validation_per_doc_details"] = v_per_doc_details
            step["validation_expected_document_count"] = len(expected_labels)
            step["validation_scored_document_count"] = sum(
                detail["status"] == "scored" for detail in v_per_doc_details
            )
            complete = _validation_is_complete({
                **step,
                "validation_expected_document_labels": expected_labels,
                "validation_per_doc_details": v_per_doc_details,
                "validation_score": 0.0 if len(v_per_doc_details) == len(expected_labels) and all(
                    detail["status"] == "scored" for detail in v_per_doc_details
                ) else None,
            })
            step["validation_complete"] = complete
            if complete:
                validation_scores = [float(detail["score"]) for detail in v_per_doc_details]
                step["validation_rejudge_per_doc_scores"] = validation_scores
                step["validation_score"] = sum(validation_scores) / len(validation_scores)
                print_event(
                    f"plan_evo rejudge step {step.get('index')} validation complete: "
                    f"per_doc_scores={[round(s, 2) for s in validation_scores]} "
                    f"mean={round(float(step['validation_score']), 2)}",
                    module="paper_extract_agent.plan_evo",
                )
            else:
                step["validation_score"] = None
                print_event(
                    f"plan_evo rejudge step {step.get('index')} validation incomplete: "
                    f"{step['validation_scored_document_count']}/{step['validation_expected_document_count']} scored; "
                    "checkpoint is ineligible for held-out selection",
                    level="WARNING",
                    module="paper_extract_agent.plan_evo",
                )
    _compute_crash_flags_after_rejudge(steps)
    selection_scores = [_selection_score(step) for step in steps]
    if has_validation:
        validation_scores = [float(step.get("validation_score", -1.0)) for step in steps]
        raw_validation_scores = [
            float(step.get("raw_validation_score", step.get("validation_score", -1.0)))
            for step in steps
        ]
        print_event(
            f"plan_evo validation rejudge under final rubric complete. "
            f"raw_validation_scores={[round(x, 2) for x in raw_validation_scores]} -> "
            f"validation_scores={[round(x, 2) for x in validation_scores]}; "
            f"selection_scores={[round(x, 2) for x in selection_scores]}",
            module="paper_extract_agent.plan_evo",
        )
    else:
        scores = [float(s.get("score", -1.0)) for s in steps]
        raw_scores = [float(s.get("raw_score", s.get("score", -1.0))) for s in steps]
        print_event(
            f"plan_evo train rejudge under final rubric complete. "
            f"raw_scores={[round(x, 2) for x in raw_scores]} -> "
            f"train_rejudged_scores={[round(x, 2) for x in scores]}; "
            f"selection_scores={[round(x, 2) for x in selection_scores]}",
            module="paper_extract_agent.plan_evo",
        )


def _count_schema_fields(schema: dict[str, Any]) -> int:
    """Count total fields in a schema, including nested and array items.

    A section may organise its data as ``{entries: [{...}, {...}]}`` where each
    entry is an object with its own fields.  The previous implementation only
    counted the top-level ``entries`` key (1 field) and missed every field
    inside ``items.properties``.  This made legitimately rich schemas look
    collapsed and triggered false schema-structure-guard rollbacks.

    Now we descend into:
      - section.properties.*            (direct fields)
      - section.properties.*.properties (nested object fields)
      - section.properties.*.items.properties (array-of-object fields)
    """
    def _count_properties(props: Any) -> int:
        if not isinstance(props, dict):
            return 0
        n = 0
        for p_data in props.values():
            if not isinstance(p_data, dict):
                continue
            n += 1  # the field itself
            # Nested object
            nested = p_data.get("properties")
            if isinstance(nested, dict):
                n += _count_properties(nested)
            # Array of objects: count fields inside items.properties
            items = p_data.get("items")
            if isinstance(items, dict):
                item_props = items.get("properties")
                if isinstance(item_props, dict):
                    n += _count_properties(item_props)
        return n

    count = 0
    for sec_name, sec_data in schema.items():
        if not isinstance(sec_data, dict):
            continue
        props = sec_data.get("properties", {})
        count += _count_properties(props)
    return count


def _schema_health_check(
    schema: dict[str, Any],
    best_schema: dict[str, Any],
) -> tuple[bool, str]:
    """Check whether a schema is structurally healthy relative to best.

    Returns (healthy, reason).  A schema is unhealthy when:
    - section count < 60% of best section count
    - total fields < 60% of best total fields
    - or the schema degenerated into a single wrapper key (e.g. ``items``).
    """
    if not isinstance(schema, dict) or not schema:
        return False, "not a valid dict"
    sec_count = len(schema)
    field_count = _count_schema_fields(schema)
    best_sec = len(best_schema)
    best_field = _count_schema_fields(best_schema)

    # Degenerate single-key wrapper check.  A schema that wraps everything
    # under a JSON Schema draft-07 keyword (e.g. ``{"items": {...}}`` or
    # ``{"properties": {...}}``) instead of using section-name keys has
    # likely collapsed due to prompt drift.
    _WRAPPER_KEYS: frozenset[str] = frozenset({"items", "$schema", "definitions", "type", "properties"})
    if sec_count == 1 and next(iter(schema)) in _WRAPPER_KEYS:
        return False, f"degenerated to single wrapper key '{next(iter(schema))}'"

    threshold_sec = max(1, int(best_sec * 0.6))
    threshold_field = max(1, int(best_field * 0.6))
    if sec_count < threshold_sec:
        return False, f"section count {sec_count} < {threshold_sec} (60% of best={best_sec})"
    if field_count < threshold_field:
        return False, f"field count {field_count} < {threshold_field} (60% of best={best_field})"
    return True, "healthy"


def _final_step_after_crash_rollback(
    steps: list[dict[str, Any]],
    best: dict[str, Any],
) -> dict[str, Any]:
    """Pick the `final` checkpoint after score-crash rollback AND schema health check.

    Walks backwards from the last step and returns the most recent step that
    passes BOTH:
    1. Not rejected as a score crash (``rejected_crash`` is false).
    2. Schema health check (section/field count >= 60% of best schema).

    If every step fails one or both checks, falls back to `best`.
    """
    if not steps:
        raise ValueError("optimization produced no plan_evo candidates")
    candidates = _validation_eligible_steps(steps) if any(
        step.get("selection_score_source") == "validation" for step in steps
    ) else steps
    best_schema = best.get("schema", {})
    for step in reversed(candidates):
        if step.get("rejected_crash"):
            continue
        schema = step.get("schema", {})
        healthy, reason = _schema_health_check(schema, best_schema)
        if not healthy:
            idx = step.get("index")
            print_event(
                f"plan_evo step {idx} failed schema health check ({reason}); rolling back further",
                level="WARNING",
                module="paper_extract_agent.plan_evo",
            )
            continue
        if step is not steps[-1]:
            print_event(
                "plan_evo final step was a score-crash or unhealthy schema; "
                f"final checkpoint rolls back to step {step.get('index')}",
                level="WARNING",
                module="paper_extract_agent.plan_evo",
            )
        return step
    print_event(
        "plan_evo all steps failed score-crash and/or schema health check; "
        "final checkpoint falls back to best step",
        level="WARNING",
        module="paper_extract_agent.plan_evo",
    )
    return best


def _load_completed_plan_evo_steps(stage_root: Path) -> list[dict[str, Any]]:
    """Load complete numeric iteration directories for fine-grained resume."""
    steps: list[dict[str, Any]] = []
    if not stage_root.exists():
        return steps
    expected_index = 0
    for directory in sorted(
        (path for path in stage_root.iterdir() if path.is_dir() and path.name.isdigit()),
        key=lambda path: int(path.name),
    ):
        if int(directory.name) != expected_index:
            break
        try:
            assets = _read_json_file(directory / "assets.json")
            prompts = _normalize_plan_evo_prompts(_read_json_file(directory / "prompts.json"))
            framework = _read_json_file(directory / "framework.json")
            schema = normalize_schema(_read_json_file(directory / SCHEMA_FILENAME))
            validate_schema(schema)
            result = _read_json_file(directory / "plan_evo_result.json")
        except Exception:
            continue
        steps.append(
            {
                "index": int(directory.name),
                "output_dir": str(directory),
                "assets": assets,
                "prompts": prompts,
                "framework": framework,
                "schema": schema,
                "judge_feedback": str(result.get("judge_feedback", "")) if isinstance(result, dict) else "",
                "score": _coerce_score(result.get("score", -1.0)) if isinstance(result, dict) else -1.0,
                "train_score": _coerce_score(result.get("train_score", result.get("score", -1.0))) if isinstance(result, dict) else -1.0,
                "judge_rubric": str(assets.get("judge_rubric", "")) if isinstance(assets, dict) else "",
                "reference_files_status": _read_json_if_exists(directory / "reference_files_status.json") or [],
                "sample_files_status": _read_json_if_exists(directory / "sample_files_status.json") or [],
                "selection_score_source": str(result.get("selection_score_source", "train")) if isinstance(result, dict) else "train",
                "validation_expected_document_labels": result.get("validation_expected_document_labels", []) if isinstance(result, dict) else [],
                "validation_complete": bool(result.get("validation_complete", False)) if isinstance(result, dict) else False,
                "gradient_gating": result.get("gradient_gating") if isinstance(result, dict) else None,
            }
        )
        if isinstance(result, dict):
            steps[-1].update({
                "validation_score": (
                    float(result["validation_score"])
                    if result.get("validation_score") is not None
                    and float(result.get("validation_score", -1.0)) >= 0
                    else None
                ),
                "validation_judge_feedback": str(result.get("validation_judge_feedback", "")),
                "validation_per_doc_details": result.get("validation_per_doc_details", []),
                "validation_expected_document_count": int(result.get("validation_expected_document_count", 0)),
                "validation_scored_document_count": int(result.get("validation_scored_document_count", 0)),
            })
        expected_index += 1
    resume_state = _read_json_if_exists(stage_root / RESUME_STATE_FILENAME)
    if isinstance(resume_state, dict):
        next_index = resume_state.get("next_index")
        if isinstance(next_index, int) and next_index >= 0:
            # Same contract as extract_review: resume_state["next_index"] only
            # advances AFTER that iteration's TextGrad step completes. A step
            # whose plan_evo_result.json was written before its textgrad step
            # finished is NOT complete; cap to the confirmed prefix so a failed
            # iteration is re-run instead of silently skipped.
            steps = [step for step in steps if step["index"] < next_index]
    _compute_crash_flags_after_rejudge(steps)
    return steps


def _compute_crash_flags_after_rejudge(steps: list[dict[str, Any]]) -> None:
    """Compute rejected_crash flags after rejudge puts all steps on the same rubric.

    Called after _rejudge_steps_under_final_rubric so crash detection uses
    comparable scores. Also used by _load_completed_plan_evo_steps (resume)
    where the flag was never written by older runs.
    """
    best_so_far = -1.0
    for step in steps:
        score = _selection_score(step)
        if score >= 0 and best_so_far >= score + _SCORE_CRASH_DROP_THRESHOLD:
            step["rejected_crash"] = True
            print_event(
                f'plan_evo step {step.get("index")} flagged as crash after rejudge: score {round(score, 2)} drop >= {_SCORE_CRASH_DROP_THRESHOLD}',
                level="WARNING",
                module="paper_extract_agent.plan_evo",
            )
        else:
            step["rejected_crash"] = False
        if score > best_so_far:
            best_so_far = score


def _save_plan_evo_candidate(
    directory: Path,
    assets: dict[str, Any],
    prompts: dict[str, Any],
    framework: dict[str, Any],
    schema: dict[str, Any],
    raw_framework: str,
    raw_schema: str,
    judge_feedback: str,
    score: float,
    reference_status: list[dict[str, Any]] | None = None,
    sample_status: list[dict[str, Any]] | None = None,
    train_score: float | None = None,
    validation_score: float | None = None,
    validation_judge_feedback: str = "",
    validation_expected_document_labels: list[str] | None = None,
    validation_per_doc_details: list[dict[str, Any]] | None = None,
    selection_score_source: str = "train",
    gradient_gating: dict[str, Any] | None = None,
) -> None:
    """保存一轮 plan_evo 候选的完整产物。"""
    _write_json(directory / "assets.json", assets)
    _write_json(directory / "prompts.json", prompts)
    _write_json(directory / "framework.json", framework)
    _write_json(directory / SCHEMA_FILENAME, schema)
    (directory / "key_elements_description.txt").write_text(
        format_key_elements_description(framework),
        encoding="utf-8",
    )
    result = {
        "raw_framework": raw_framework,
        "raw_schema": raw_schema,
        "judge_feedback": judge_feedback,
        "score": score,
        "train_score": train_score if train_score is not None else score,
        "selection_score_source": selection_score_source,
        "gradient_gating": gradient_gating,
    }
    if validation_expected_document_labels is not None:
        details = validation_per_doc_details or []
        expected = list(validation_expected_document_labels)
        complete = (
            len(details) == len(expected)
            and [str(item.get("doc", "")) for item in details if isinstance(item, dict)] == expected
            and all(
                isinstance(item, dict)
                and item.get("score") is not None
                and float(item["score"]) >= 0
                for item in details
            )
        )
        result.update({
            "validation_score": validation_score if complete and validation_score is not None and validation_score >= 0 else None,
            "validation_judge_feedback": validation_judge_feedback,
            "validation_expected_document_labels": expected,
            "validation_expected_document_count": len(expected),
            "validation_scored_document_count": sum(
                isinstance(item, dict) and item.get("score") is not None and float(item["score"]) >= 0
                for item in details
            ),
            "validation_complete": complete,
            "validation_per_doc_details": details,
        })
    _write_json(directory / "plan_evo_result.json", result)
    _write_json(directory / "reference_files_status.json", reference_status or [])
    _write_json(directory / "sample_files_status.json", sample_status or reference_status or [])


def _load_plan_evo_candidate(candidate_dir: Path) -> dict[str, Any]:
    """从磁盘加载 plan_evo 候选（与 _save_plan_evo_candidate 的格式对称）。"""
    if not candidate_dir.exists() or not (candidate_dir / "framework.json").exists():
        raise ValueError(f"plan_evo candidate directory incomplete: {candidate_dir}")
    assets = _read_json_file(candidate_dir / "assets.json")
    schema = _read_json_file(candidate_dir / SCHEMA_FILENAME)
    framework = _read_json_file(candidate_dir / "framework.json")
    prompts = _read_json_file(candidate_dir / "prompts.json") if (candidate_dir / "prompts.json").exists() else {}
    plan_result = _read_json_file(candidate_dir / "plan_evo_result.json") if (candidate_dir / "plan_evo_result.json").exists() else {}
    reference_status = _read_json_file(candidate_dir / "reference_files_status.json") if (candidate_dir / "reference_files_status.json").exists() else []
    sample_status = _read_json_file(candidate_dir / "sample_files_status.json") if (candidate_dir / "sample_files_status.json").exists() else reference_status

    return {
        "output_dir": str(candidate_dir),
        "assets": assets,
        "prompts": prompts,
        "framework": framework,
        "schema": schema,
        "judge_feedback": str(plan_result.get("judge_feedback", "")),
        "score": float(plan_result.get("score", 0.0)),
        "judge_rubric": assets.get("judge_rubric", ""),
        "reference_files_status": reference_status,
        "sample_files_status": sample_status,
    }


def _copy_plan_evo_candidate(source: dict[str, Any], target_dir: Path, assets: dict[str, Any]) -> None:
    """把某个候选复制为 final 或 best。"""
    target_dir.mkdir(parents=True, exist_ok=True)
    source_assets = {**assets, "initial_prompts": source.get("prompts", {}), "judge_rubric": source.get("judge_rubric", assets.get("judge_rubric", ""))}
    _save_plan_evo_candidate(
        target_dir,
        source_assets,
        source.get("prompts", {}),
        source["framework"],
        source["schema"],
        "",
        "",
        str(source.get("judge_feedback", "")),
        float(source.get("score", 0.0)),
        source.get("reference_files_status", []),
        source.get("sample_files_status", source.get("reference_files_status", [])),
        train_score=float(source.get("train_score", source.get("score", 0.0))),
        validation_score=source.get("validation_score"),
        validation_judge_feedback=str(source.get("validation_rejudge_feedback", source.get("validation_judge_feedback", ""))),
        validation_expected_document_labels=source.get("validation_expected_document_labels", []),
        validation_per_doc_details=source.get("validation_per_doc_details", []),
        selection_score_source=str(source.get("selection_score_source", "train")),
    )


def _write_json(path: Path, data: Any) -> None:
    """用统一格式写入 JSON 文件。"""
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")


def _persist_recompiled_intent(
    intent_json_path: Path | None,
    field: str,
    new_goal: str,
    *,
    from_score: float,
    round_index: int,
) -> None:
    """Write a recompiled goal field back into intent.json in place.

    Called after a TextGrad-loop recompile succeeds. Updates only the given
    field and records provenance under ``recompiled`` so downstream variants
    can detect and reuse notextgrad's evolved goal. No-op when the path is
    None or the file does not exist (e.g. intent disabled).
    """
    if intent_json_path is None or not intent_json_path.exists():
        return
    try:
        data = json.loads(intent_json_path.read_text(encoding="utf-8"))
        if not isinstance(data, dict):
            return
        data[field] = new_goal
        data.setdefault("recompiled", {})[field] = {
            "from_score": round(float(from_score), 3),
            "round": round_index,
        }
        _write_json(intent_json_path, data)
    except Exception as exc:
        print_event(
            f"plan_evo: failed to persist recompiled {field} to intent.json: {type(exc).__name__}: {exc}",
            level="WARNING",
            module="paper_extract_agent.plan_evo",
        )


def _read_json_file(path: Path) -> Any:
    """Read a required JSON file."""
    return json.loads(path.read_text(encoding="utf-8"))


def _read_json_if_exists(path: Path) -> Any | None:
    """Read optional JSON; return None if missing or invalid."""
    if not path.exists():
        return None
    try:
        return _read_json_file(path)
    except Exception:
        return None


def _prepare_reference_contexts(
    llm: Any,
    paths: list[Path],
    use_pdf_upload: bool = False,
    pdf_text_min_chars: int = 80,
    pdf_ocr_enabled: bool = False,
) -> list[dict[str, Any]]:
    """准备 plan/evo 参考文档上下文,并记录每个文件是否成功进入模型。"""
    if not paths:
        print_event(
            "no plan_evo.reference_pdfs configured; framework/schema will be generated from the goal alone",
            level="WARNING",
            module="paper_extract_agent.plan_evo",
        )
        return []
    contexts: list[dict[str, Any]] = []
    llm_config = getattr(llm, "config", None)
    api_type = str(getattr(llm_config, "api_type", "") or "").strip().lower()
    use_responses_file_input = bool(getattr(llm_config, "use_responses_file_input", False))
    can_direct_upload = api_type == "gemini" or (api_type == "openai" and use_responses_file_input)
    if use_pdf_upload and not can_direct_upload and not getattr(llm, "_plan_evo_local_text_fallback_logged", False):
        print_event(
            "reference PDFs will use local text extraction; direct upload is unavailable for the current api_type/use_responses_file_input configuration",
            module="paper_extract_agent.plan_evo",
        )
        setattr(llm, "_plan_evo_local_text_fallback_logged", True)
    for path in paths:
        record: dict[str, Any] = {
            "path": str(path),
            "mode": "none",
            "success": False,
            "file_ref": "",
            "file_id": "",
            "text_length": 0,
            "text_quality": {},
            "text_warnings": [],
            "ocr_attempted": False,
            "ocr_used": False,
            "error": "",
        }
        if not path.exists():
            record["error"] = "file does not exist"
            print_event(f"reference file missing: {path}", level="WARNING", module="paper_extract_agent.plan_evo")
            contexts.append(record)
            continue

        if use_pdf_upload and can_direct_upload and path.suffix.lower() == ".pdf":
            try:
                uploader = getattr(llm, "upload_pdf_and_wait", None)
                if not callable(uploader):
                    raise RuntimeError("llm has no upload_pdf_and_wait(pdf_path)")
                file_ref = str(uploader(str(path)) or "")
                if not file_ref:
                    raise RuntimeError("file preparation returned an empty reference")
                api_type = str(getattr(getattr(llm, "config", None), "api_type", ""))
                mode = "inline_file" if api_type == "openai" else "file_upload"
                record.update({"mode": mode, "success": True, "file_ref": file_ref})
                contexts.append(record)
                continue
            except Exception as exc:
                record["error"] = f"upload failed: {exc}"
                print_event(
                    f"reference PDF upload failed, falling back to local text extraction: {path} ({exc})",
                    level="WARNING",
                    module="paper_extract_agent.plan_evo",
                )

        try:
            text_result = read_document_text(
                path,
                min_chars=pdf_text_min_chars,
                ocr_enabled=pdf_ocr_enabled,
            )
            if not text_result.text.strip():
                raise RuntimeError("empty extracted text")
            record.update(
                {
                    "mode": "local_text",
                    "success": True,
                    "text": text_result.text,
                    "text_length": len(text_result.text),
                    "text_quality": text_result.quality,
                    "text_warnings": text_result.warnings,
                    "ocr_attempted": text_result.ocr_attempted,
                    "ocr_used": text_result.ocr_used,
                }
            )
        except Exception as exc:
            previous_error = f"{record['error']}; " if record.get("error") else ""
            record["error"] = f"{previous_error}text extraction failed: {exc}"
            print_event(f"reference text extraction failed: {path} ({exc})", level="WARNING", module="paper_extract_agent.plan_evo")
        contexts.append(record)
    return contexts


def _reference_texts(reference_status: list[dict[str, Any]]) -> list[str]:
    """提取可直接塞进 prompt 的参考文本。"""
    return [str(item.get("text", "")) for item in reference_status if str(item.get("text", "")).strip()]


def _reference_file_ids(reference_status: list[dict[str, Any]]) -> list[str]:
    """提取文件引用；兼容旧输出中的 file_id。"""
    refs: list[str] = []
    for item in reference_status:
        file_ref = str(item.get("file_ref", "") or item.get("file_id", "")).strip()
        if file_ref:
            refs.append(file_ref)
    return refs


def _judgeable_reference_inputs(reference_status: list[dict[str, Any]]) -> list[dict[str, str]]:
    """Build aligned per-document judge inputs from prepared reference status."""
    inputs: list[dict[str, str]] = []
    for index, item in enumerate(reference_status):
        if not isinstance(item, dict):
            continue
        text = str(item.get("text", "") or "").strip()
        file_ref = str(item.get("file_ref", "") or item.get("file_id", "")).strip()
        if not text and not file_ref:
            continue
        path = str(item.get("path", "") or "").strip()
        inputs.append(
            {
                "text": text,
                "file_ref": file_ref,
                "label": Path(path).name if path else f"document_{index + 1}",
            }
        )
    return inputs


def _legacy_judge_inputs(
    texts: list[str] | None,
    file_refs: list[str] | None,
) -> list[dict[str, str]]:
    """Preserve legacy callers while keeping same-index text and file references paired."""
    texts = [str(text or "").strip() for text in (texts or [])]
    file_refs = [str(file_ref or "").strip() for file_ref in (file_refs or [])]
    if not file_refs:
        return [
            {"text": text, "file_ref": "", "label": f"document_{index + 1}"}
            for index, text in enumerate(texts)
            if text
        ]
    if not texts:
        return [
            {"text": "", "file_ref": file_ref, "label": f"document_{index + 1}"}
            for index, file_ref in enumerate(file_refs)
            if file_ref
        ]
    inputs: list[dict[str, str]] = []
    for index, (text, file_ref) in enumerate(zip(texts, file_refs)):
        if text or file_ref:
            inputs.append({"text": text, "file_ref": file_ref, "label": f"document_{index + 1}"})
    return inputs


def _generate_with_reference_files(
    llm: Any,
    prompt: str,
    reference_file_ids: list[str],
    system_prompt: str | None = None,
    json_mode: bool = False,
) -> str:
    """有 reference file_id 时用文件上下文生成，否则退回普通文本生成。"""
    file_ids = [file_id for file_id in reference_file_ids if file_id]
    if not file_ids:
        return generate_text(llm, prompt, system_prompt=system_prompt, json_mode=json_mode)
    multi_generator = getattr(llm, "generate_with_files", None)
    if callable(multi_generator):
        return str(call_with_supported_kwargs(multi_generator, file_ids, prompt, system_prompt=system_prompt, json_mode=json_mode) or "")
    single_generator = getattr(llm, "generate_with_file", None)
    if callable(single_generator):
        file_note = "\n\nReference note: only the first uploaded reference file is attached because this client exposes single-file generation only."
        return str(call_with_supported_kwargs(single_generator, file_ids[0], prompt + file_note, system_prompt=system_prompt, json_mode=json_mode) or "")
    raise RuntimeError("reference PDF upload requires llm.generate_with_files(...) or llm.generate_with_file(...)")


def _format_reference_context(reference_texts: list[str], max_chars: int = 0) -> str:
    """把参考文档片段压缩成可放进提示词的上下文。"""
    if not reference_texts:
        return ""
    chunks = []
    for index, text in enumerate(reference_texts, start=1):
        context_text = text if int(max_chars) <= 0 else text[:max_chars]
        chunks.append(f"Reference document {index} excerpt:\n{context_text}")
    return "Reference document text excerpts:\n" + "\n\n".join(chunks) + "\n\n"
