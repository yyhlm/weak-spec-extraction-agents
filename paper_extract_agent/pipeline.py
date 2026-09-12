"""paper_extract_agent 的阶段编排模块。"""

from __future__ import annotations

import json
import shutil
import time
from dataclasses import asdict
from datetime import datetime
from pathlib import Path
from typing import Any

from .config import PaperExtractAgentConfig
from .extract_review_optimizer import run_extract_review_stage, run_extract_review_with_reused_assets
from .intent_compiler import run_intent_compiler
from .intent_interpreter import (
    collect_pdf_filename_hints,
    compile_extraction_execution_goal,
    compile_schema_design_goal,
)
from .llm import LLMClient, UsageTracker
from .logging_utils import print_event
from .plan_evo_optimizer import SCHEMA_FILENAME, run_plan_evo_stage
from .schema import normalize_schema, validate_schema
from .textgrad_adapter import get_textgrad_stats, reset_textgrad_stats


PLAN_EVO_STAGE_SUMMARY_FILENAME = "stage_summary.json"


def run_pipeline(
    config: PaperExtractAgentConfig,
    stage: str,
    llm: Any | None = None,
    schema_file: str = "",
) -> dict[str, Any]:
    """运行指定阶段：plan_evo、extract_review 或 all。"""
    started_at = datetime.now()
    started_perf = time.perf_counter()
    reset_textgrad_stats()
    usage_tracker = getattr(llm, "usage_tracker", None) if llm is not None else UsageTracker()
    if usage_tracker is None:
        usage_tracker = UsageTracker()
    output_dir = Path(config.output_dir)
    result: dict[str, Any] = {}
    target_files: list[Path] = []
    downstream_schema_source = ""
    plan_evo_schema_selected = False
    output_hygiene = {
        "cleaned_output_dirs": [],
        "stale_output_warnings": [],
        "reuse_decisions": [],
        "reused_optimized_assets": [],
    }

    # Intent interpreter: raw_goal → schema_design_goal + extraction_execution_goal
    # Runs once per pipeline call.  Reuses persisted intent.json only when
    # the raw goal matches (fix 2: goal change triggers re-interpretation).
    schema_design_goal: str = config.goal
    extraction_execution_goal: str = config.goal
    intent_llm: Any = None
    pdf_hints: dict[str, Any] = {}
    intent_enabled_flag: bool = bool(config.intent_interpretation.enabled)

    if config.intent_interpretation.enabled:
        intent_data: dict[str, Any] | None = None
        intent_dir = output_dir / "intent_interpreter"
        intent_json = intent_dir / "intent.json"
        # intent_llm + pdf_hints are needed both for (re)running the compiler
        # and for downstream TextGrad-loop recompile (low-score feedback path).
        target_pdf_paths = _discover_target_files(
            config.extract_review.target_input.path,
            config.extract_review.target_input.pattern,
        ) if config.extract_review.target_input.path else []
        pdf_hints = collect_pdf_filename_hints(
            target_pdf_paths, config.goal,
            max_filenames=getattr(config, "max_pdf_filenames", 20),
        )
        intent_llm = llm or LLMClient(
            config.intent_interpretation.api or config.plan_evo.api or config.api,
            usage_tracker=usage_tracker,
        )
        if intent_json.exists():
            try:
                intent_data = json.loads(intent_json.read_text(encoding="utf-8"))
                previous_raw_goal = str(intent_data.get("raw_goal") or "").strip()
                current_raw_goal = str(config.goal or "").strip()
                if previous_raw_goal != current_raw_goal:
                    print_event(
                        f"Intent interpreter: persisted intent.json has raw_goal={previous_raw_goal!r}, "
                        f"current config.goal={current_raw_goal!r}; re-running intent interpreter.",
                        level="WARNING",
                        module="paper_extract_agent.pipeline",
                    )
                    intent_data = None
                else:
                    schema_design_goal = compile_schema_design_goal(intent_data, str(intent_data.get("schema_design_goal", "")))
                    execution_raw = str(intent_data.get("extraction_execution_goal", "") or "").strip()
                    extraction_execution_goal = compile_extraction_execution_goal(intent_data, execution_raw)
                    output_hygiene["reuse_decisions"].append("intent_interpreter: reused persisted intent.json")
                    print_event("Intent interpreter: reused persisted intent.json", module="paper_extract_agent.pipeline")
            except Exception as exc:
                print_event(f"Intent interpreter: failed to load intent.json, will re-run. {type(exc).__name__}: {exc}", level="WARNING", module="paper_extract_agent.pipeline")
                intent_data = None
        if intent_data is None:
            # Intent compiler: 1 LLM call → 3 candidates → gate → select.
            try:
                intent_data = run_intent_compiler(
                    raw_goal=config.goal,
                    llm=intent_llm,
                    output_dir=output_dir,
                    output_language=config.output_language,
                    pdf_filename_hints=pdf_hints,
                )
            except Exception as exc:
                print_event(
                    f"Intent compiler failed; falling back to raw config.goal. "
                    f"{type(exc).__name__}: {exc}",
                    level="WARNING",
                    module="paper_extract_agent.pipeline",
                )
                intent_data = None

        if intent_data is not None:
            schema_goal_raw = str(intent_data.get("schema_design_goal", "") or "").strip()
            execution_raw = str(intent_data.get("extraction_execution_goal", "") or "").strip()
            schema_design_goal = compile_schema_design_goal(intent_data, schema_goal_raw)
            extraction_execution_goal = compile_extraction_execution_goal(intent_data, execution_raw)
            print_event(
                f"Intent: schema_design_goal compiled ({len(schema_design_goal)} chars), "
                f"extraction_execution_goal compiled ({len(extraction_execution_goal)} chars)",
                module="paper_extract_agent.pipeline",
            )
            # Fix 4: validate compiled intent quality (warning only, no retry)
            quality_warnings = _validate_intent_quality(
                schema_design_goal, extraction_execution_goal, intent_data,
            )
            for qw in quality_warnings:
                print_event(f"Intent quality: {qw}", level="WARNING", module="paper_extract_agent.pipeline")

    if stage in ("plan_evo", "all"):
        plan_llm = llm or LLMClient(config.plan_evo.api or config.api, usage_tracker=usage_tracker)
        plan_substage_llms = _make_substage_llms(config.plan_evo.substage_apis, usage_tracker)
        plan_root = _stage_mode_root(output_dir, config.plan_evo.optimization_enabled, config.output_layout)
        plan_stage_dir = plan_root / "plan_evo"
        plan_result = _try_reuse_plan_evo_result(
            config,
            output_dir,
            plan_stage_dir,
            output_hygiene,
            original_goal=str(config.goal),
        )
        if plan_result is None:
            _prepare_stage_output(plan_stage_dir, config.clean_output, output_hygiene)
            plan_result = run_plan_evo_stage(
                goal=schema_design_goal,
                llm=plan_llm,
                output_dir=plan_root,
                optimization_enabled=config.plan_evo.optimization_enabled,
                iterations=config.plan_evo.iterations,
                dynamic_judge_enabled=config.plan_evo.dynamic_judge_enabled,
                selection_rubric=config.plan_evo.selection_rubric,
                reference_files=[Path(path) for path in config.plan_evo.reference_pdfs],
                sample_files=[Path(path) for path in config.plan_evo.sample_pdfs],
                validation_files=[Path(path) for path in config.plan_evo.validation_pdfs],
                schema_rounds=config.plan_evo.schema_rounds,
                schema_reference_mode=config.plan_evo.schema_reference_mode,
                reference_context_max_chars=config.plan_evo.reference_context_max_chars,
                output_language=config.output_language,
                use_pdf_upload=config.plan_evo.use_pdf_upload,
                pdf_text_min_chars=config.pdf_text_min_chars,
                pdf_ocr_enabled=config.pdf_ocr_enabled,
                textgrad_context_max_chars=config.textgrad_context_max_chars,
                substage_llms=plan_substage_llms,
                seed_assets=_load_seed_assets(output_dir, "plan_evo"),
                multi_sample_judge_enabled=config.plan_evo.multi_sample_judge_enabled,
                batch_gradient_gating=config.plan_evo.batch_gradient_gating,
                dynamic_judge_max_active_supplements=config.plan_evo.dynamic_judge_max_active_supplements,
                dynamic_judge_ttl_steps=config.plan_evo.dynamic_judge_ttl_steps,
                dynamic_judge_max_new_per_step=config.plan_evo.dynamic_judge_max_new_per_step,
                dynamic_judge_max_criterion_chars=config.plan_evo.dynamic_judge_max_criterion_chars,
                dynamic_judge_dedup_threshold=config.plan_evo.dynamic_judge_dedup_threshold,
                intent_enabled=intent_enabled_flag,
                intent_llm=intent_llm,
                raw_goal=str(config.goal),
                pdf_filename_hints=pdf_hints,
                intent_json_path=output_dir / "intent_interpreter" / "intent.json",
            )
            _write_plan_evo_stage_summary(
                plan_stage_dir,
                original_goal=str(config.goal),
                effective_goal=schema_design_goal,
                optimization_enabled=config.plan_evo.optimization_enabled,
                plan_result=plan_result,
                batch_gradient_gating=config.plan_evo.batch_gradient_gating,
            )
        result["plan_evo"] = plan_result
        if stage == "plan_evo":
            write_run_summary(
                output_dir,
                config,
                stage,
                result,
                target_files,
                started_at,
                time.perf_counter() - started_perf,
                usage_tracker=usage_tracker,
                output_hygiene=output_hygiene,
            )
            finalize_pending_clean_dirs(output_hygiene)
            return result
        downstream_schema_source = config.plan_evo.downstream_schema_source
        schema_runs = _select_downstream_schema_runs(plan_result, config.plan_evo.downstream_schema_source)
        plan_evo_schema_selected = True
    else:
        schema_runs = [("schema_file", _load_schema(schema_file))]

    if stage in ("extract_review", "all"):
        extract_api = config.extract_review.api or config.api
        extract_llm = llm or LLMClient(extract_api, usage_tracker=usage_tracker)
        extract_substage_llms = _make_substage_llms(config.extract_review.substage_apis, usage_tracker)
        target_files = _discover_target_files(
            config.extract_review.target_input.path,
            config.extract_review.target_input.pattern,
        )
        extract_root = _stage_mode_root(output_dir, config.extract_review.optimization_enabled, config.output_layout)
        extract_stage_dir = extract_root / "extract_review"
        if len(schema_runs) > 1:
            _prepare_stage_output(extract_stage_dir, config.clean_output, output_hygiene)
            schema_results: dict[str, Any] = {}
            for source_name, schema in schema_runs:
                branch_subdir = f"extract_review/{source_name}"
                schema_results[source_name] = _run_extract_review_once(
                    config,
                    extract_llm,
                    extract_api,
                    extract_substage_llms,
                    output_dir,
                    extract_root,
                    schema,
                    target_files,
                    output_hygiene,
                    branch_subdir,
                    allow_reuse=False,
                    extraction_execution_goal=extraction_execution_goal,
                    intent_enabled=intent_enabled_flag,
                    intent_llm=intent_llm,
                    raw_goal=str(config.goal),
                    pdf_filename_hints=pdf_hints,
                )
            extract_result = {
                "mode": "multi_downstream_schema_source",
                "downstream_schema_source": "both",
                "schema_runs": schema_results,
                "output_dir": str(extract_stage_dir),
            }
        else:
            source_name, schema = schema_runs[0]
            schema_selector = str(downstream_schema_source or "").strip().lower()
            stage_subdir = (
                f"extract_review/{source_name}"
                if plan_evo_schema_selected and schema_selector in {"best", "final"}
                else "extract_review"
            )
            extract_result = _run_extract_review_once(
                config,
                extract_llm,
                extract_api,
                extract_substage_llms,
                output_dir,
                extract_root,
                schema,
                target_files,
                output_hygiene,
                stage_subdir,
                allow_reuse=True,
                extraction_execution_goal=extraction_execution_goal,
                intent_enabled=intent_enabled_flag,
                intent_llm=intent_llm,
                raw_goal=str(config.goal),
                pdf_filename_hints=pdf_hints,
            )
        result["extract_review"] = extract_result

    write_run_summary(
        output_dir,
        config,
        stage,
        result,
        target_files,
        started_at,
        time.perf_counter() - started_perf,
        downstream_schema_source=downstream_schema_source,
        usage_tracker=usage_tracker,
        output_hygiene=output_hygiene,
    )
    finalize_pending_clean_dirs(output_hygiene)
    return result


def _stage_mode_root(base_output_dir: Path, optimization_enabled: bool, output_layout: str = "bucketed") -> Path:
    """把阶段输出挂到 textgrad / notextgrad 的总目录下。"""
    if output_layout == "flat":
        return base_output_dir
    mode = "textgrad" if optimization_enabled else "notextgrad"
    return base_output_dir / mode


def _make_substage_llms(substage_apis: dict[str, Any], usage_tracker: UsageTracker) -> dict[str, Any]:
    """Create LLM clients for configured substage API overrides."""
    return {
        name: LLMClient(api_config, usage_tracker=usage_tracker)
        for name, api_config in (substage_apis or {}).items()
    }


def _run_extract_review_once(
    config: PaperExtractAgentConfig,
    extract_llm: Any,
    extract_api: Any,
    extract_substage_llms: dict[str, Any],
    summary_output_dir: Path,
    extract_root: Path,
    schema: dict[str, Any],
    target_files: list[Path],
    output_hygiene: dict[str, list[str]],
    stage_subdir: str,
    allow_reuse: bool,
    original_goal: str | None = None,
    extraction_execution_goal: str = "",
    intent_enabled: bool = False,
    intent_llm: Any = None,
    raw_goal: str = "",
    pdf_filename_hints: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """按一个 schema 来源运行一次 extract_review。"""
    extract_stage_dir = extract_root / stage_subdir
    if allow_reuse and _can_reuse_extract_review_assets(config, summary_output_dir, extract_stage_dir, schema, output_hygiene, original_goal=original_goal):
        return run_extract_review_with_reused_assets(
            goal=extraction_execution_goal,
            llm=extract_llm,
            output_dir=extract_root,
            schema=schema,
            review_max_retries=config.extract_review.review_max_retries,
            max_workers=config.extract_review.max_workers,
            section_max_workers=config.extract_review.section_max_workers,
            use_pdf_upload=config.extract_review.use_pdf_upload,
            target_run_mode=config.extract_review.target_run_mode,
            pdf_text_min_chars=config.pdf_text_min_chars,
            pdf_ocr_enabled=config.pdf_ocr_enabled,
            llm_factory=lambda: LLMClient(extract_api, usage_tracker=getattr(extract_llm, "usage_tracker", None)),
            substage_llms=extract_substage_llms,
            target_files=target_files,
            stage_subdir=stage_subdir,
            skip_completed_documents=config.extract_review.skip_completed_documents,
        )
    if allow_reuse:
        _prepare_stage_output(extract_stage_dir, config.clean_output, output_hygiene)
    return run_extract_review_stage(
        goal=extraction_execution_goal,
        llm=extract_llm,
        output_dir=extract_root,
        schema=schema,
        optimization_enabled=config.extract_review.optimization_enabled,
        iterations=config.extract_review.iterations,
        dynamic_judge_enabled=config.extract_review.dynamic_judge_enabled,
        selection_rubric=config.extract_review.selection_rubric,
        sample_files=[Path(path) for path in config.extract_review.sample_pdfs],
        validation_files=[Path(path) for path in config.extract_review.validation_pdfs],
        rejudge_train_for_diagnostics=config.extract_review.rejudge_train_for_diagnostics,
        sample_section_count=config.extract_review.sample_section_count,
        textgrad_artifact_mode=config.extract_review.textgrad_artifact_mode,
        review_max_retries=config.extract_review.review_max_retries,
        output_language=config.output_language,
        max_workers=config.extract_review.max_workers,
        section_max_workers=config.extract_review.section_max_workers,
        use_pdf_upload=config.extract_review.use_pdf_upload,
        target_run_mode=config.extract_review.target_run_mode,
        pdf_text_min_chars=config.pdf_text_min_chars,
        pdf_ocr_enabled=config.pdf_ocr_enabled,
        textgrad_context_max_chars=config.textgrad_context_max_chars,
        llm_factory=lambda: LLMClient(extract_api, usage_tracker=getattr(extract_llm, "usage_tracker", None)),
        substage_llms=extract_substage_llms,
        target_files=target_files,
        stage_subdir=stage_subdir,
        skip_completed_documents=config.extract_review.skip_completed_documents,
        seed_assets=_load_seed_assets(summary_output_dir, "extract_review"),
        batch_loss_enabled=config.extract_review.batch_loss_enabled,
        batch_size=config.extract_review.batch_size,
        batch_gradient_gating=config.extract_review.batch_gradient_gating,
        dynamic_judge_max_active_supplements=config.extract_review.dynamic_judge_max_active_supplements,
        dynamic_judge_ttl_steps=config.extract_review.dynamic_judge_ttl_steps,
        dynamic_judge_max_new_per_step=config.extract_review.dynamic_judge_max_new_per_step,
        dynamic_judge_max_criterion_chars=config.extract_review.dynamic_judge_max_criterion_chars,
        dynamic_judge_dedup_threshold=config.extract_review.dynamic_judge_dedup_threshold,
        intent_enabled=intent_enabled,
        intent_llm=intent_llm,
        raw_goal=raw_goal,
        pdf_filename_hints=pdf_filename_hints,
        intent_json_path=summary_output_dir / "intent_interpreter" / "intent.json",
    )


def _try_reuse_plan_evo_result(
    config: PaperExtractAgentConfig,
    output_dir: Path,
    stage_root: Path,
    output_hygiene: dict[str, list[str]],
    original_goal: str | None = None,
) -> dict[str, Any] | None:
    """尝试复用已经完成的 plan_evo 产物，支持失败后续跑 extract_review。"""
    if not _plan_evo_reuse_preconditions_met(
        config,
        output_dir,
        stage_root,
        output_hygiene,
        original_goal=original_goal,
    ):
        return None
    try:
        final = _load_plan_evo_candidate(stage_root / "final")
        if config.plan_evo.optimization_enabled and config.plan_evo.iterations > 0:
            best = _load_plan_evo_candidate(stage_root / "best")
        else:
            best = final
        trace = _read_json_if_exists(stage_root / "optimization_trace.json") or {}
    except Exception as exc:
        _record_reuse_decision("plan_evo", f"not reused; completed plan_evo outputs are incomplete or invalid: {exc}", output_hygiene)
        return None
    source = str(stage_root)
    stage_summary_path = stage_root / PLAN_EVO_STAGE_SUMMARY_FILENAME
    if not stage_summary_path.exists():
        _write_plan_evo_stage_summary(
            stage_root,
            original_goal=(original_goal if original_goal is not None else config.goal),
            effective_goal=config.goal,
            optimization_enabled=config.plan_evo.optimization_enabled,
            plan_result={
                "final_source": trace.get("final_source", str(stage_root / "final")),
                "best_source": trace.get("best_source", str(stage_root / "best")),
            },
            batch_gradient_gating=trace.get("batch_gradient_gating", config.plan_evo.batch_gradient_gating),
        )
    _record_reuse_decision("plan_evo", f"reused completed plan_evo outputs from {source}", output_hygiene, reused=True)
    return {
        "assets": final["assets"],
        "framework": final["framework"],
        "schema": final["schema"],
        "best_framework": best["framework"],
        "best_schema": best["schema"],
        "reference_files_status": final.get("reference_files_status", []),
        "iterations": trace.get("iterations", []),
        "final_source": trace.get("final_source", str(stage_root / "final")),
        "best_source": trace.get("best_source", str(stage_root / "best")),
        "mode": "plan_evo_reused",
        "reuse_source": source,
        "output_dir": str(stage_root / "final"),
    }


def _load_seed_assets(output_dir: Path, stage_name: str) -> dict[str, Any] | None:
    """Load optional baseline seed assets copied by run_full_ablation."""
    filename = f"{stage_name}_assets.json"
    path = output_dir / "seed_assets" / filename
    if not path.exists():
        return None
    data = _read_required_json(path)
    return data if isinstance(data, dict) else None


def _can_reuse_extract_review_assets(
    config: PaperExtractAgentConfig,
    output_dir: Path,
    stage_root: Path,
    schema: dict[str, Any],
    output_hygiene: dict[str, list[str]],
    original_goal: str | None = None,
) -> bool:
    """判断 extract_review 是否能跳过 TextGrad，只复用 prompts/assets 跑 target。"""
    if not _reuse_preconditions_met(
        "extract_review",
        config,
        output_dir,
        stage_root,
        config.extract_review.optimization_enabled,
        config.extract_review.iterations,
        output_hygiene,
        original_goal=original_goal,
    ):
        return False
    try:
        _validate_reusable_extract_review_dir(stage_root / "final", schema)
        _validate_reusable_extract_review_dir(stage_root / "best", schema)
    except Exception as exc:
        _record_reuse_decision("extract_review", f"not reused; reusable optimized assets are incomplete or invalid: {exc}", output_hygiene)
        return False
    _record_reuse_decision("extract_review", f"reused completed extract_review assets from {stage_root}", output_hygiene, reused=True)
    return True


def _plan_evo_reuse_preconditions_met(
    config: PaperExtractAgentConfig,
    output_dir: Path,
    stage_root: Path,
    output_hygiene: dict[str, list[str]],
    original_goal: str | None = None,
) -> bool:
    """Allow stage-level reuse without requiring full-pipeline completion."""
    hard_reuse_manifest = stage_root / "hard_schema_reuse.json"
    if hard_reuse_manifest.exists():
        _record_reuse_decision(
            "plan_evo",
            f"using hard schema reuse manifest {hard_reuse_manifest}",
            output_hygiene,
            reused=True,
        )
        return True
    if not config.reuse_optimized_assets:
        _record_reuse_decision("plan_evo", "not reused; reuse_optimized_assets=false", output_hygiene)
        return False
    if config.clean_output:
        _record_reuse_decision("plan_evo", "not reused; clean_output=true will clear stale outputs", output_hygiene)
        return False

    current_goal = (original_goal if original_goal is not None else config.goal).strip()
    stage_summary = _read_json_if_exists(stage_root / PLAN_EVO_STAGE_SUMMARY_FILENAME)
    if isinstance(stage_summary, dict):
        if not stage_summary.get("completed") or stage_summary.get("stage_name") != "plan_evo":
            _record_reuse_decision("plan_evo", "not reused; stage_summary is incomplete or invalid", output_hygiene)
            return False
        previous_goal = str(stage_summary.get("original_goal") or "").strip()
        if previous_goal != current_goal:
            _record_reuse_decision(
                "plan_evo",
                f"not reused; stage_summary goal differs ({previous_goal or '<empty>'})",
                output_hygiene,
            )
            return False
        previous_mode = bool(stage_summary.get("optimization_enabled"))
        if previous_mode != bool(config.plan_evo.optimization_enabled):
            _record_reuse_decision("plan_evo", "not reused; stage_summary optimization mode differs", output_hygiene)
            return False
        _record_reuse_decision("plan_evo", f"validated stage summary {stage_root / PLAN_EVO_STAGE_SUMMARY_FILENAME}", output_hygiene)
        return True

    summary = _read_json_if_exists(output_dir / "run_summary.json")
    if isinstance(summary, dict):
        previous_goal = str(summary.get("original_goal") or summary.get("goal") or "").strip()
        if previous_goal != current_goal:
            _record_reuse_decision("plan_evo", f"not reused; previous goal differs ({previous_goal or '<empty>'})", output_hygiene)
            return False
        return True

    # Legacy stage outputs predate stage_summary. Candidate loading below performs
    # strict JSON/schema validation before reuse is accepted and migrates them.
    _record_reuse_decision(
        "plan_evo",
        "no stage/run summary; attempting strict validation of legacy completed outputs",
        output_hygiene,
    )
    return True


def _write_plan_evo_stage_summary(
    stage_root: Path,
    original_goal: str,
    effective_goal: str,
    optimization_enabled: bool,
    plan_result: dict[str, Any],
    batch_gradient_gating: str | None = None,
) -> None:
    """Atomically persist plan_evo completion independently of extract_review."""
    stage_root.mkdir(parents=True, exist_ok=True)
    final_source = str(plan_result.get("final_source") or stage_root / "final")
    best_source = str(plan_result.get("best_source") or stage_root / "best")
    payload = {
        "stage_name": "plan_evo",
        "completed": True,
        "original_goal": str(original_goal).strip(),
        "effective_goal": str(effective_goal).strip(),
        "optimization_enabled": bool(optimization_enabled),
        "final_source": final_source,
        "best_source": best_source if optimization_enabled else None,
    }
    if batch_gradient_gating is not None:
        payload["batch_gradient_gating"] = batch_gradient_gating
    path = stage_root / PLAN_EVO_STAGE_SUMMARY_FILENAME
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    temporary.replace(path)


def _reuse_preconditions_met(
    stage_name: str,
    config: PaperExtractAgentConfig,
    output_dir: Path,
    stage_root: Path,
    optimization_enabled: bool,
    iterations: int,
    output_hygiene: dict[str, list[str]],
    original_goal: str | None = None,
) -> bool:
    """判断是否允许进入计算级复用检查，并提前写控制台说明。

    复用判定基于"产物是否完整且 goal 一致"，不要求阶段必须开 TextGrad。
    notextgrad 的 plan_evo / extract_review 产物只要完整落盘、goal 匹配，同样允许复用。

    goal 比对优先使用 original_goal（用户传入的 --goal），避免 intent_interpreter 等
    阶段把 config.goal 替换成 LLM 生成的自由文本后，因文本微差导致每次续跑都拒绝复用。
    original_goal 为 None 时回退到 config.goal。
    """
    # hard_schema_reuse.json 由 run_full_ablation.py 写入 variant 内的 plan_evo 目录。
    # stage_root（如 result/validate/10/notextgrad/plan_evo）由 _stage_mode_root 解析。
    # 只检查 stage_root 下的（含 variant 名），不 fallback 到 variant 无关的路径。
    hard_reuse_manifest = stage_root / "hard_schema_reuse.json"
    if stage_name == "plan_evo" and hard_reuse_manifest.exists():
        _record_reuse_decision(stage_name, f"using hard schema reuse manifest {hard_reuse_manifest}", output_hygiene, reused=True)
        return True
    if not config.reuse_optimized_assets:
        _record_reuse_decision(stage_name, "not reused; reuse_optimized_assets=false", output_hygiene)
        return False
    if config.clean_output:
        _record_reuse_decision(stage_name, "not reused; clean_output=true will clear stale outputs", output_hygiene)
        return False
    summary = _read_json_if_exists(output_dir / "run_summary.json")
    if not isinstance(summary, dict):
        _record_reuse_decision(stage_name, "not reused; no previous run_summary.json with matching goal", output_hygiene)
        return False
    current_goal = (original_goal if original_goal is not None else config.goal).strip()
    previous_goal = str(summary.get("original_goal") or summary.get("goal") or "").strip()
    if previous_goal != current_goal:
        _record_reuse_decision(stage_name, f"not reused; previous goal differs ({previous_goal or '<empty>'})", output_hygiene)
        return False
    return True


def _record_reuse_decision(
    stage_name: str,
    message: str,
    output_hygiene: dict[str, list[str]],
    reused: bool = False,
) -> None:
    """把复用判断同步写入控制台与 run_summary。"""
    full_message = f"Reuse check {stage_name}: {message}"
    output_hygiene.setdefault("reuse_decisions", []).append(full_message)
    if reused:
        output_hygiene.setdefault("reused_optimized_assets", []).append(full_message)
    print_event(full_message, module="paper_extract_agent.pipeline")


def _load_plan_evo_candidate(directory: Path) -> dict[str, Any]:
    """读取并校验一个已落盘的 plan_evo 候选目录。"""
    assets = _read_required_json(directory / "assets.json")
    framework = _read_required_json(directory / "framework.json")
    schema_path = _existing_schema_path(directory)
    schema = normalize_schema(_read_required_json(schema_path))
    validate_schema(schema)
    if schema_path.name != SCHEMA_FILENAME:
        (directory / SCHEMA_FILENAME).write_text(json.dumps(schema, ensure_ascii=False, indent=2), encoding="utf-8")
    return {
        "assets": assets,
        "framework": framework,
        "schema": schema,
        "reference_files_status": _read_json_if_exists(directory / "reference_files_status.json") or [],
    }


def _validate_reusable_extract_review_dir(directory: Path, schema: dict[str, Any]) -> None:
    """确认 extract_review 复用目录包含 assets 且 schema 未变。"""
    assets = _read_required_json(directory / "assets.json")
    prompts = assets.get("initial_prompts")
    if not isinstance(prompts, dict) or not prompts:
        raise ValueError(f"missing initial_prompts in {directory / 'assets.json'}")
    saved_schema = normalize_schema(_read_required_json(directory / "schema.input.json"))
    if saved_schema != normalize_schema(schema):
        raise ValueError(f"schema.input.json does not match current schema in {directory}")


def _existing_schema_path(directory: Path) -> Path:
    """兼容旧输出中的 schema.final.json，同时新输出统一用 schema.json。"""
    schema_path = directory / SCHEMA_FILENAME
    if schema_path.exists():
        return schema_path
    legacy_path = directory / "schema.final.json"
    if legacy_path.exists():
        return legacy_path
    raise FileNotFoundError(f"missing {SCHEMA_FILENAME}: {directory}")


def _read_required_json(path: Path) -> Any:
    """读取必需 JSON 文件。"""
    if not path.exists():
        raise FileNotFoundError(str(path))
    return json.loads(path.read_text(encoding="utf-8"))


def _read_json_if_exists(path: Path) -> Any | None:
    """读取可选 JSON 文件；不存在或非法时返回 None。"""
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return None


def prepare_output_directory(stage_dir: Path, clean_output: bool, stage_label: str = "") -> dict[str, list[str]]:
    """清理或标记即将复用的阶段输出目录。"""
    hygiene = {"cleaned_output_dirs": [], "stale_output_warnings": [], "reuse_decisions": [], "reused_optimized_assets": []}
    _prepare_stage_output(stage_dir, clean_output, hygiene, stage_label=stage_label)
    return hygiene


def _prepare_stage_output(
    stage_dir: Path,
    clean_output: bool,
    output_hygiene: dict[str, list[str]],
    stage_label: str = "",
) -> None:
    """在阶段运行前处理旧输出,避免新旧结果混在一起。

    ``clean_output=true`` 时不会立即 ``rmtree``,而是把旧目录重命名为
    ``<name>.pending_clean.<timestamp>`` 暂存。等本次 run 全部成功(``run_summary.json``
    写入后)再由 ``finalize_pending_clean_dirs`` 真正删除;若中途崩溃,旧目录仍可恢复。
    这样像本次 schema 解析失败这种"先清后崩"的场景不会让用户丢数据。
    """
    if not stage_dir.exists() or not any(stage_dir.iterdir()):
        return
    label = stage_label or stage_dir.name
    if clean_output:
        # 使用文件 mtime 而不是 Date.now,避免依赖时钟,同时保证多次清理的目录名不同。
        suffix = f".pending_clean.{int(stage_dir.stat().st_mtime)}"
        pending = stage_dir.with_name(stage_dir.name + suffix)
        # 防止极小概率的 suffix 冲突,加随机后缀。
        counter = 0
        while pending.exists():
            counter += 1
            pending = stage_dir.with_name(stage_dir.name + suffix + f".{counter}")
        stage_dir.rename(pending)
        output_hygiene.setdefault("cleaned_output_dirs", []).append(str(stage_dir))
        output_hygiene.setdefault("pending_clean_dirs", []).append(str(pending))
        print_event(
            f"Staged stale output directory for {label} (will be deleted after success): {stage_dir} -> {pending.name}",
            module="paper_extract_agent.pipeline",
        )
        return
    warning = (
        f"Found non-empty output directory for {label}: {stage_dir}. "
        "Old files may remain; this is not compute reuse. Use --clean-output or "
        "paper_extract_agent.clean_output=true to remove them."
    )
    output_hygiene.setdefault("stale_output_warnings", []).append(warning)
    print_event(warning, level="WARNING", module="paper_extract_agent.pipeline")


def finalize_pending_clean_dirs(output_hygiene: dict[str, list[str]]) -> None:
    """run 全部成功后,真正删除 ``_prepare_stage_output`` 暂存的旧目录。"""
    pending = output_hygiene.get("pending_clean_dirs", []) or []
    survivors: list[str] = []
    for path_str in pending:
        path = Path(path_str)
        if not path.exists():
            continue
        try:
            shutil.rmtree(path)
        except OSError as exc:
            survivors.append(path_str)
            print_event(
                f"Failed to remove pending clean directory {path}: {exc}",
                level="WARNING",
                module="paper_extract_agent.pipeline",
            )
    output_hygiene["pending_clean_dirs"] = survivors


def _select_downstream_schema_runs(plan_result: dict[str, Any], source: str) -> list[tuple[str, dict[str, Any]]]:
    """按配置选择传给 extract/review 的 schema 来源列表。"""
    normalized = source.strip().lower()
    if normalized == "best":
        return [("best", plan_result.get("best_schema") or plan_result["schema"])]
    if normalized == "final":
        return [("final", plan_result["schema"])]
    if normalized == "both":
        best_schema = plan_result.get("best_schema")
        if not best_schema or best_schema == plan_result["schema"]:
            return [("final", plan_result["schema"])]
        return [("final", plan_result["schema"]), ("best", best_schema)]
    raise ValueError("plan_evo.downstream_schema_source must be 'best', 'final', or 'both'")


def _load_schema(schema_file: str) -> dict[str, Any]:
    """从文件读取 schema，用于只运行 extract_review 的情况。"""
    if not schema_file:
        raise ValueError("--schema-file is required when stage=extract_review")
    path = Path(schema_file)
    schema = normalize_schema(json.loads(path.read_text(encoding="utf-8")))
    validate_schema(schema)
    return schema


def _discover_target_files(path: str, pattern: str) -> list[Path]:
    """根据配置发现待抽取文件。"""
    root = Path(path)
    if root.is_file():
        return [root]
    if not root.exists():
        return []
    return sorted(item for item in root.glob(pattern) if item.is_file())


def write_run_summary(
    output_dir: Path,
    config: PaperExtractAgentConfig,
    stage: str,
    result: dict[str, Any],
    target_files: list[Path],
    started_at: datetime,
    elapsed_seconds: float,
    downstream_schema_source: str = "",
    usage_tracker: UsageTracker | None = None,
    output_hygiene: dict[str, list[str]] | None = None,
    original_goal: str | None = None,
) -> None:
    """写入全流程运行摘要，便于后续汇报和消融统计。"""
    output_dir.mkdir(parents=True, exist_ok=True)
    extract_result = _summary_extract_result(result)
    documents = _collect_documents(extract_result)
    failed_documents = [doc for doc in documents if str(doc.get("review_status", "")).upper() == "FAILED"]
    quality_issue_documents = [doc for doc in documents if str(doc.get("review_status", "")).upper() == "MAJOR_ERROR"]
    token_usage = usage_tracker.snapshot() if usage_tracker is not None else LLMClient.usage_snapshot()
    output_hygiene = output_hygiene or {
        "cleaned_output_dirs": [],
        "stale_output_warnings": [],
        "reuse_decisions": [],
        "reused_optimized_assets": [],
    }
    summary = {
        "started_at": started_at.strftime("%Y-%m-%d %H:%M:%S"),
        "finished_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "elapsed_seconds": round(elapsed_seconds, 3),
        "goal": config.goal,
        "original_goal": original_goal if original_goal is not None else config.goal,
        "stage": stage,
        "model": config.api.model,
        "api_type": config.api.api_type,
        "output_dir": str(output_dir),
        "output_layout": config.output_layout,
        "config_snapshot": asdict(config),
        "plan_evo_optimization_enabled": config.plan_evo.optimization_enabled,
        "extract_review_optimization_enabled": config.extract_review.optimization_enabled,
        "dynamic_judge": {
            "plan_evo": config.plan_evo.dynamic_judge_enabled,
            "extract_review": config.extract_review.dynamic_judge_enabled,
        },
        "downstream_schema_source": downstream_schema_source or config.plan_evo.downstream_schema_source,
        "target_run_mode": config.extract_review.target_run_mode,
        "skip_completed_documents": config.extract_review.skip_completed_documents,
        "clean_output": config.clean_output,
        "reuse_optimized_assets": config.reuse_optimized_assets,
        "cleaned_output_dirs": output_hygiene.get("cleaned_output_dirs", []),
        "pending_clean_dirs": output_hygiene.get("pending_clean_dirs", []),
        "stale_output_warnings": output_hygiene.get("stale_output_warnings", []),
        "reuse_decisions": output_hygiene.get("reuse_decisions", []),
        "reused_optimized_assets": output_hygiene.get("reused_optimized_assets", []),
        "target_files": [str(path) for path in target_files],
        "target_file_count": len(target_files),
        "document_count": len(documents),
        "failed_document_count": len(failed_documents),
        "failed_documents": [
            {
                "source_file": doc.get("source_file", ""),
                "review_status": doc.get("review_status", ""),
                "review_issues": doc.get("review_issues", []),
            }
            for doc in failed_documents
        ],
        "failed_section_count": _count_failed_sections(extract_result),
        "quality_issue_section_count": _count_quality_issue_sections(extract_result),
        "quality_issue_document_count": len(quality_issue_documents),
        "quality_issue_documents": [
            {
                "source_file": doc.get("source_file", ""),
                "review_status": doc.get("review_status", ""),
                "review_issues": doc.get("review_issues", []),
            }
            for doc in quality_issue_documents
        ],
        "judge_score_parse": _score_parse_metrics(result),
        "token_usage": token_usage,
        "token_usage_note": "Token usage is recorded when the provider response exposes usage fields.",
        "textgrad_stats": get_textgrad_stats(),
        "stage_outputs": {
            name: value.get("output_dir", "")
            for name, value in result.items()
            if isinstance(value, dict)
        },
    }
    (output_dir / "run_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")


# ---------------------------------------------------------------------------
# Fix 4: intent output quality guard
# ---------------------------------------------------------------------------

# Phrases that should never appear in the schema_design_goal because they
# prescribe extraction *behavior* rather than schema *coverage*.
_SCHEMA_GOAL_BEHAVIOR_PHRASES = frozenset({
    "evidence traceability",
    "evidence tracing",
    "missing.value handling",
    "not reported",
    "not.reported",
    "inference policy",
    "extraction behavior",
    "source traceability",
    "no inference",
    "mark it with",
})

# Maximum reasonable length for a compiled goal.  Goals that exceed this are
# likely over-interpreted (the LLM wrote a mini-paper instead of a goal).
_MAX_SCHEMA_GOAL_CHARS = 3000
_MAX_EXECUTION_GOAL_CHARS = 2000


def _validate_intent_quality(
    schema_goal: str, execution_goal: str, intent_data: dict[str, Any] | None,
) -> list[str]:
    """Check compiled intent goals for quality issues.

    Returns a list of human-readable warning strings (empty = no issues).
    """
    warnings: list[str] = []

    # --- length guard ---
    if len(schema_goal) > _MAX_SCHEMA_GOAL_CHARS:
        warnings.append(
            f"schema_design_goal too long ({len(schema_goal)} > {_MAX_SCHEMA_GOAL_CHARS}); "
            "LLM may have over-interpreted the raw goal"
        )
    if len(execution_goal) > _MAX_EXECUTION_GOAL_CHARS:
        warnings.append(
            f"extraction_execution_goal too long ({len(execution_goal)} > {_MAX_EXECUTION_GOAL_CHARS}); "
            "LLM may have over-interpreted the raw goal"
        )

    # --- behavior-language guard on schema goal ---
    schema_lower = schema_goal.lower()
    for phrase in _SCHEMA_GOAL_BEHAVIOR_PHRASES:
        if phrase in schema_lower:
            warnings.append(
                f"schema_design_goal contains extraction-behavior language: {phrase!r}"
            )

    # --- low-confidence guard ---
    intent_ir = intent_data.get("intent_ir") if isinstance(intent_data, dict) else {}
    if isinstance(intent_ir, dict):
        domain_conf = float(intent_ir.get("domain_scope_confidence", 1.0))
        task_conf = float(intent_ir.get("task_type_confidence", 1.0))
        if domain_conf < 0.3:
            warnings.append(
                f"intent interpreter has very low domain_scope_confidence ({domain_conf}); "
                "compiled goals may be unreliable"
            )
        if task_conf < 0.3:
            warnings.append(
                f"intent interpreter has very low task_type_confidence ({task_conf}); "
                "compiled goals may be unreliable"
            )

    return warnings


def _summary_extract_result(result: dict[str, Any]) -> dict[str, Any]:
    """找到 summary 中用于统计 document/section 的阶段结果。"""
    for key in ("extract_review", "review"):
        value = result.get(key)
        if isinstance(value, dict):
            return value
    return {}


def _collect_documents(extract_result: dict[str, Any]) -> list[dict[str, Any]]:
    """从 extract_review 返回结构中收集所有文档结果,按 source_file 去重。

    optimized 路径下 ``documents`` / ``best_documents`` 可能指向同一份 target 抽取
    (例如 ``target_run_mode=best``),不做去重会让 ``document_count`` 翻倍。这里
    按 source_file 保留首条,sample_documents 因 source 不同会自然分开。
    """
    seen: set[str] = set()
    documents: list[dict[str, Any]] = []
    schema_runs = extract_result.get("schema_runs")
    if isinstance(schema_runs, dict):
        for source_name, run_result in schema_runs.items():
            if not isinstance(run_result, dict):
                continue
            for item in _collect_documents(run_result):
                copied = dict(item)
                copied.setdefault("schema_source", source_name)
                source = str(copied.get("source_file", ""))
                dedup_key = f"{source_name}::{source or copied.get('output_dir', '')}"
                if dedup_key in seen:
                    continue
                seen.add(dedup_key)
                documents.append(copied)
        return documents
    for key in ("documents", "final_documents", "best_documents", "sample_documents"):
        value = extract_result.get(key, [])
        if not isinstance(value, list):
            continue
        for item in value:
            if not isinstance(item, dict):
                continue
            source = str(item.get("source_file", ""))
            dedup_key = f"{key}::{source}" if not source else source
            if dedup_key in seen:
                continue
            seen.add(dedup_key)
            documents.append(item)
    return documents


def _count_failed_sections(extract_result: dict[str, Any]) -> int:
    """统计 section 级系统失败数量（仅 FAILED）。"""
    count = 0
    for document in _collect_documents(extract_result):
        evaluation = document.get("evaluation_log", {})
        sections = evaluation.get("sections", {}) if isinstance(evaluation, dict) else {}
        if not isinstance(sections, dict):
            continue
        for section in sections.values():
            if not isinstance(section, dict):
                continue
            if str(section.get("final_verdict", "")).upper() == "FAILED":
                count += 1
    return count


def _count_quality_issue_sections(extract_result: dict[str, Any]) -> int:
    """统计 section 级质量待改善数量（MAJOR_ERROR，非系统失败）。"""
    count = 0
    for document in _collect_documents(extract_result):
        evaluation = document.get("evaluation_log", {})
        sections = evaluation.get("sections", {}) if isinstance(evaluation, dict) else {}
        if not isinstance(sections, dict):
            continue
        for section in sections.values():
            if not isinstance(section, dict):
                continue
            if str(section.get("final_verdict", "")).upper() == "MAJOR_ERROR":
                count += 1
    return count


def _score_parse_metrics(result: dict[str, Any]) -> dict[str, Any]:
    """从 pipeline result 中收集各阶段的 judge score 解析统计。

    打分为 -1.0 的轮次说明 judge feedback 中没有可解析的分数字段,
    统计 count/total 让报告能一眼看出 best/final 是否可信。
    """
    metrics: dict[str, Any] = {}
    for stage_name in ("plan_evo", "extract_review", "review"):
        stage_result = result.get(stage_name)
        if not isinstance(stage_result, dict):
            continue
        schema_runs = stage_result.get("schema_runs")
        if isinstance(schema_runs, dict):
            nested: dict[str, Any] = {}
            for source_name, run_result in schema_runs.items():
                if not isinstance(run_result, dict):
                    continue
                iterations = run_result.get("iterations") or []
                if not isinstance(iterations, list) or not iterations:
                    continue
                total = len(iterations)
                success = sum(1 for step in iterations if float(step.get("score", -1.0)) >= 0)
                nested[source_name] = {
                    "total_rounds": total,
                    "parse_success_rounds": success,
                    "parse_failed_rounds": total - success,
                }
            if nested:
                metrics[stage_name] = nested
            continue
        iterations = stage_result.get("iterations") or []
        if not isinstance(iterations, list) or not iterations:
            continue
        total = len(iterations)
        success = sum(1 for step in iterations if float(step.get("score", -1.0)) >= 0)
        metrics[stage_name] = {
            "total_rounds": total,
            "parse_success_rounds": success,
            "parse_failed_rounds": total - success,
        }
    return metrics
