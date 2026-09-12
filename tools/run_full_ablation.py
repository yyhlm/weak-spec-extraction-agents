"""Run full-pipeline ablations for paper_extract_agent outputs.

This tool is intentionally separate from older plan-only unified-judge scripts.
It runs the current plan_evo -> extract_review pipeline variants and writes a
CSV/JSONL summary that matches the paper_extract_agent output layout.
"""

from __future__ import annotations

import argparse
import copy
import csv
import json
import shutil
import sys
import time
from types import TracebackType
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = PROJECT_ROOT.parent


def _prepend_sys_path(path: Path) -> None:
    resolved = str(path.resolve())
    remaining: list[str] = []
    for item in sys.path:
        try:
            if str(Path(item).resolve()) == resolved:
                continue
        except Exception:
            pass
        remaining.append(item)
    sys.path[:] = [resolved, *remaining]


_prepend_sys_path(PROJECT_ROOT)
repo_root_str = str(REPO_ROOT.resolve())
if repo_root_str not in [str(Path(item).resolve()) for item in sys.path if item]:
    sys.path.append(repo_root_str)

from paper_extract_agent.config import load_paper_extract_config  # noqa: E402
from paper_extract_agent.llm import LLMClient  # noqa: E402
from paper_extract_agent.pipeline import run_pipeline  # noqa: E402
from paper_extract_agent.extract_review_optimizer import run_extract_review_with_reused_assets  # noqa: E402
from paper_extract_agent.schema import normalize_schema, validate_schema  # noqa: E402
from tools.fixed_prompt_baseline import build_fixedprompt_seed_assets  # noqa: E402


class _TeeStream:
    """把 ablation 控制台输出实时复制到 log.txt。"""

    def __init__(self, original: Any, log_file: Any) -> None:
        self.original = original
        self.log_file = log_file

    def write(self, text: str) -> int:
        self._safe_write(self.original, text)
        self.log_file.write(text)
        self.log_file.flush()
        return len(text)

    @staticmethod
    def _safe_write(stream: Any, text: str) -> None:
        """Write to a stream that may not support every Unicode character.

        Windows console defaults to GBK and crashes on characters like ``ø`` in
        ``Brønsted``. Fall back to replacing the un-encodable characters so the
        ablation never dies mid-run because of a log line.
        """
        encoding = getattr(stream, "encoding", None) or "utf-8"
        try:
            stream.write(text)
        except UnicodeEncodeError:
            encoded = text.encode(encoding, errors="replace").decode(encoding, errors="replace")
            stream.write(encoded)

    def flush(self) -> None:
        self.original.flush()
        self.log_file.flush()


class _AblationConsoleLogger:
    """run_full_ablation 专用实时控制台日志。"""

    def __init__(self, output_root: Path, log_path: Path) -> None:
        self.output_root = output_root
        self.path = log_path
        self._file: Any | None = None
        self._stdout: Any | None = None
        self._stderr: Any | None = None

    def __enter__(self) -> "_AblationConsoleLogger":
        self.output_root.mkdir(parents=True, exist_ok=True)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._file = self.path.open("a", encoding="utf-8")
        self._stdout = sys.stdout
        self._stderr = sys.stderr
        sys.stdout = _TeeStream(sys.stdout, self._file)
        sys.stderr = _TeeStream(sys.stderr, self._file)
        print(f"[run_full_ablation] log file: {self.path}")
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        if self._stdout is not None:
            sys.stdout = self._stdout
        if self._stderr is not None:
            sys.stderr = self._stderr
        if self._file is not None:
            self._file.close()


# Old-project long-form goal (the 12-step catalysis chain). Used by the
# ``fixedprompt_long`` variant to reproduce the old baseline's actual input,
# so it can be compared against ``fixedprompt`` (same old prompts, short goal)
# to isolate the goal-length variable.
OLD_LONG_GOAL = (
    "我想对多相催化相关文献做结构化信息抽取（可涉及材料化学与化工工艺），"
    "请你以多相催化与反应工程专家视角给出一个「关键要素列表清单」，"
    "要求列表按链条覆盖以下细节：催化剂设计与属性→金属/助剂改性→活性位/吸附位点及证据→"
    "关键中间体与吸附态→基元反应步骤、速控步与能量变化→竞争/次级路径与副反应→"
    "宏观动力学与模型→反应器与工艺条件/系统配置→传质传热与扩散限制→性能与可比性→"
    "失活与再生→放大与安全；请按链条合理归纳合并得出8~10个大型要素，每类大型要素细化为层级 列表，"
    "并补充常见但易遗漏的要素或证据类型；对「常见缺失/易忽略的信息」在对应要素描述中标注提示，"
    "最终仅输出该关键要素列表本身，尽量简洁但覆盖完整。"
)


VARIANTS: list[dict[str, Any]] = [
    {
        "name": "notextgrad",
        "plan_opt": False,
        "extract_opt": False,
        "dynamic_judge": True,
        "schema_source": "both",
    },
    {
        "name": "textgrad1",
        "plan_opt": True,
        "extract_opt": False,
        "dynamic_judge": True,
        "schema_source": "both",
    },
    {
        "name": "textgrad2",
        "plan_opt": False,
        "extract_opt": True,
        "dynamic_judge": True,
        "schema_source": "both",
        "reuse_schema_from": "notextgrad",
    },
    {
        "name": "textgrad",
        "plan_opt": True,
        "extract_opt": True,
        "dynamic_judge": True,
        "schema_source": "both",
        "reuse_schema_from": "textgrad1",
    },
    {
        # Joint-TG ablation with the adaptive training rubric disabled. This is
        # an independent run (no hard schema reuse) so both optimization stages
        # use their frozen base rubrics. Select only the best schema downstream.
        "name": "textgrad_adaptive_off",
        "plan_opt": True,
        "extract_opt": True,
        "dynamic_judge": False,
        "schema_source": "best",
    },
    {
        # Fixed-prompt baseline transplanted from old/old_project. Runs without
        # TextGrad and with its own seed_assets (old fixed prompts), so it does
        # NOT reuse notextgrad's assets. Isolates the contribution of the new
        # prompt engineering vs the old domain-locked hand-written prompts.
        "name": "fixedprompt",
        "plan_opt": False,
        "extract_opt": False,
        "dynamic_judge": True,
        "schema_source": "both",
    },
    {
        # Same old fixed-prompt seed_assets as ``fixedprompt``, but fed the OLD
        # long-form goal (the 12-step catalysis chain the old project actually
        # used). Pairs with ``fixedprompt`` (short goal) to separate the effect
        # of the old prompts themselves from the effect of the old long goal.
        "name": "fixedprompt_long",
        "plan_opt": False,
        "extract_opt": False,
        "dynamic_judge": True,
        "schema_source": "both",
        "goal_override": OLD_LONG_GOAL,
        "skip_intent": True,
    },
]


def parse_args() -> argparse.Namespace:
    """Parse command line options."""
    parser = argparse.ArgumentParser(description="Run full paper_extract_agent ablation variants.")
    parser.add_argument("--config", required=True)
    parser.add_argument("--goal", default="", help="Extraction goal. If omitted, the CLI asks for it.")
    parser.add_argument("--output-dir", default="./result/full_ablation")
    parser.add_argument("--variants", default="all", help="Comma-separated variant names, or all.")
    parser.add_argument(
        "--downstream-schema-source",
        choices=["best", "final", "both"],
        default=None,
        help="Override the variant's plan_evo schema branch selection.",
    )
    parser.add_argument(
        "--target-run-mode",
        choices=["best", "final", "both"],
        default=None,
        help="Override extract_review target extraction to use best/final/both prompt checkpoints.",
    )
    parser.add_argument("--skip-existing", action="store_true")
    parser.add_argument(
        "--skip-completed-documents",
        action="store_true",
        help="Reuse completed per-document extraction outputs and extract only missing target documents.",
    )
    parser.add_argument(
        "--log-file",
        default="",
        help="Realtime full-ablation console log path. Defaults to <output-dir>/log.txt.",
    )
    parser.add_argument("--evaluate", action="store_true", help="Run one unified judge pass over each completed variant.")
    parser.add_argument("--judge-rubric-file", default="", help="Optional rubric text used by --evaluate.")
    parser.add_argument(
        "--extract-only",
        action="store_true",
        help="Skip plan_evo and extract_review optimization; only run target extraction using existing final/best assets.",
    )
    return parser.parse_args()


def _apply_branch_overrides(config: Any, variant: dict[str, Any], args: argparse.Namespace) -> None:
    """Apply variant defaults, then optional CLI branch selectors."""
    config.plan_evo.downstream_schema_source = str(
        args.downstream_schema_source or variant["schema_source"]
    )
    if args.target_run_mode:
        config.extract_review.target_run_mode = str(args.target_run_mode)


def main() -> None:
    """Run selected ablation variants and write summary files."""
    args = parse_args()
    output_root = Path(args.output_dir).resolve()
    output_root.mkdir(parents=True, exist_ok=True)
    with _AblationConsoleLogger(output_root, _resolve_log_path(output_root, args.log_file)):
        base_config = load_paper_extract_config(args.config)
        base_config.goal = _resolve_goal(args)
        selected = _select_variants(args.variants)
        rows: list[dict[str, Any]] = []
        judge_records: list[dict[str, Any]] = []
        rubric = _read_optional_text(args.judge_rubric_file)
        llm = LLMClient(base_config.api) if args.evaluate else None

        for variant in selected:
            config = copy.deepcopy(base_config)
            config.output_dir = str(output_root / variant["name"])
            config.output_layout = "flat"
            # Optional per-variant goal override (e.g. fixedprompt_long feeds the
            # old long-form goal). Applied before stage config so both plan_evo
            # and extract_review see it.
            goal_override = str(variant.get("goal_override") or "").strip()
            skip_intent = bool(variant.get("skip_intent", False))
            if skip_intent:
                config.intent_interpretation.enabled = False
            if goal_override:
                config.goal = goal_override
            config.plan_evo.optimization_enabled = bool(variant["plan_opt"])
            config.extract_review.optimization_enabled = bool(variant["extract_opt"])
            if args.skip_completed_documents:
                config.extract_review.skip_completed_documents = True
            config.plan_evo.dynamic_judge_enabled = bool(variant["dynamic_judge"])
            config.extract_review.dynamic_judge_enabled = bool(variant["dynamic_judge"])
            _apply_branch_overrides(config, variant, args)
            # Intent propagation strategy (no global precompute cache):
            #   notextgrad -> pipeline runs the intent compiler itself, producing
            #                <notextgrad>/intent_interpreter/intent.json as the
            #                canonical original intent. notextgrad has no TextGrad
            #                loop, so it cannot trigger intent recompile.
            #   later variants -> copy notextgrad's intent.json so they start from
            #                the same initial compiled goal. If notextgrad hasn't
            #                run yet (e.g. --variants without notextgrad) or its
            #                raw_goal no longer matches, leave intent.json
            #                un-prewritten and let the pipeline's own compiler
            #                fallback generate it.
            #   skip_intent variants (fixedprompt_long) -> nothing.
            if not skip_intent and variant["name"] != "notextgrad":
                notextgrad_intent_json = output_root / "notextgrad" / "intent_interpreter" / "intent.json"
                if notextgrad_intent_json.exists():
                    try:
                        ng = json.loads(notextgrad_intent_json.read_text(encoding="utf-8"))
                        if isinstance(ng, dict) and str(ng.get("raw_goal") or "").strip() == str(config.goal or "").strip():
                            intent_dir = Path(config.output_dir) / "intent_interpreter"
                            intent_dir.mkdir(parents=True, exist_ok=True)
                            (intent_dir / "intent.json").write_text(
                                json.dumps(ng, ensure_ascii=False, indent=2),
                                encoding="utf-8",
                            )
                            print(f"[intent] {variant['name']}: reusing notextgrad's intent.json")
                        else:
                            print(f"[intent] {variant['name']}: notextgrad intent.json raw_goal mismatch; "
                                  f"will let pipeline re-run intent compiler")
                    except Exception as exc:
                        print(f"[warning] {variant['name']}: failed to read notextgrad intent.json "
                              f"({type(exc).__name__}: {exc}); will let pipeline generate intent")
                else:
                    print(f"[intent] {variant['name']}: notextgrad intent.json not found yet; "
                          f"will let pipeline generate intent")
            setup_warnings = []
            setup_warnings.extend(_prepare_asset_seed_reuse(output_root, variant))
            setup_warnings.extend(_prepare_fixedprompt_seed(output_root, variant))
            setup_warnings.extend(_prepare_hard_reused_plan_evo(
                output_root=output_root,
                variant=variant,
                clean_output=bool(config.clean_output),
            ))
            for warning in setup_warnings:
                print(f"[warning] {variant['name']}: {warning}")
            summary_path = Path(config.output_dir) / "run_summary.json"
            status = (
                "cached"
                if args.skip_existing and _is_cache_complete(Path(config.output_dir), expected_target_count=_count_target_files(config))
                else "ran"
            )
            if status == "ran":
                if args.extract_only:
                    # --extract-only: skip plan_evo and optimization, only run target extraction.
                    _run_extract_only(
                        config,
                        variant,
                        downstream_schema_source=args.downstream_schema_source,
                        target_run_mode=args.target_run_mode,
                    )
                else:
                    run_pipeline(config, "all")
            summary = _read_json(summary_path)
            if status == "ran" and _summary_has_failures(summary):
                status = "ran_with_failures"
            elif status == "ran" and _summary_has_quality_issues(summary):
                status = "ran_with_quality_issues"
            row = {
                "variant": variant["name"],
                "status": status,
                "plan_opt": config.plan_evo.optimization_enabled,
                "extract_opt": config.extract_review.optimization_enabled,
                "dynamic_judge": config.plan_evo.dynamic_judge_enabled,
                "schema_source": config.plan_evo.downstream_schema_source,
                "target_run_mode": config.extract_review.target_run_mode,
                "elapsed_seconds": summary.get("elapsed_seconds", ""),
                "target_file_count": summary.get("target_file_count", ""),
                "document_count": summary.get("document_count", ""),
                "failed_document_count": summary.get("failed_document_count", ""),
                "failed_section_count": summary.get("failed_section_count", ""),
                "output_dir": config.output_dir,
            }
            rows.append(row)
            if args.evaluate and llm is not None:
                judge_records.append(_evaluate_variant(llm, rubric, variant["name"], Path(config.output_dir)))
            print(f"[{status}] {variant['name']} -> {config.output_dir}")

        _write_csv(output_root / "full_ablation_compare.csv", rows)
        (output_root / "full_ablation_runs.json").write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")
        if judge_records:
            with (output_root / "full_ablation_unified_judge.jsonl").open("w", encoding="utf-8") as handle:
                for record in judge_records:
                    handle.write(json.dumps(record, ensure_ascii=False) + "\n")


def _select_variants(value: str) -> list[dict[str, Any]]:
    """Select variants by name."""
    if value.strip().lower() == "all":
        return VARIANTS
    names = {item.strip() for item in value.split(",") if item.strip()}
    variants = [variant for variant in VARIANTS if variant["name"] in names]
    missing = names - {variant["name"] for variant in variants}
    if missing:
        raise ValueError(f"Unknown variants: {', '.join(sorted(missing))}")
    return variants


def _prepare_hard_reused_plan_evo(output_root: Path, variant: dict[str, Any], clean_output: bool = False) -> list[str]:
    """Copy prerequisite plan_evo artifacts so downstream variants use identical schemas."""
    source_variant = str(variant.get("reuse_schema_from") or "").strip()
    if not source_variant:
        return []
    destination_variant = str(variant.get("name") or "").strip()
    if not destination_variant:
        raise ValueError("variant name is required for hard schema reuse")
    source_plan = output_root / source_variant / "plan_evo"
    destination_plan = output_root / destination_variant / "plan_evo"
    if not source_plan.exists():
        raise FileNotFoundError(
            f"hard schema reuse source not found ({source_plan}); "
            f"variant '{destination_variant}' requires '{source_variant}' to be completed first. "
            f"Run the full ablation in order (notextgrad -> textgrad1 -> textgrad2 -> textgrad) "
            f"or ensure the source variant directory exists before running this variant alone."
        )
    _validate_reusable_plan_evo_tree(source_plan)
    if destination_plan.exists():
        if clean_output:
            shutil.rmtree(destination_plan)
        elif _same_hard_reuse_source(destination_plan, source_variant):
            shutil.rmtree(destination_plan)
        else:
            raise FileExistsError(
                f"Refusing to overwrite existing plan_evo for '{destination_variant}' without clean_output: {destination_plan}"
            )
    shutil.copytree(source_plan, destination_plan)
    manifest = {
        "mode": "hard_schema_reuse",
        "source_variant": source_variant,
        "destination_variant": destination_variant,
        "source_plan_evo": str(source_plan),
    }
    (destination_plan / "hard_schema_reuse.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    return []


def _prepare_asset_seed_reuse(output_root: Path, variant: dict[str, Any]) -> list[str]:
    """Copy baseline assets into a variant seed directory when available."""
    destination_variant = str(variant.get("name") or "").strip()
    if not destination_variant or destination_variant in {"notextgrad", "fixedprompt", "fixedprompt_long"}:
        # notextgrad generates its own assets; fixedprompt carries its own
        # old-fixed-prompt seed (see _prepare_fixedprompt_seed).
        return []
    seed_dir = output_root / destination_variant / "seed_assets"
    seed_dir.mkdir(parents=True, exist_ok=True)
    sources = {
        "plan_evo_assets.json": output_root / "notextgrad" / "plan_evo" / "final" / "assets.json",
        "extract_review_assets.json": output_root / "notextgrad" / "extract_review" / "assets.json",
    }
    for filename, source in sources.items():
        destination = seed_dir / filename
        if source.exists():
            shutil.copy2(source, destination)
        else:
            raise FileNotFoundError(
                f"asset seed source missing ({source}); "
                f"variant '{destination_variant}' requires notextgrad to be completed first. "
                f"Run the full ablation in order (notextgrad -> textgrad1 -> textgrad2 -> textgrad) "
                f"or ensure the notextgrad directory exists before running this variant alone."
            )
    return []


def _prepare_fixedprompt_seed(output_root: Path, variant: dict[str, Any]) -> list[str]:
    """Write the old-fixed-prompt seed_assets for ``fixedprompt`` and ``fixedprompt_long``.

    Both variants use the same old-project prompts verbatim (seed_assets).
    The only difference is the goal: ``fixedprompt`` uses the short goal,
    ``fixedprompt_long`` uses the old long-form 12-step goal via goal_override.
    """
    destination_variant = str(variant.get("name") or "").strip()
    if destination_variant not in {"fixedprompt", "fixedprompt_long"}:
        return []
    seed_dir = output_root / destination_variant / "seed_assets"
    seed_dir.mkdir(parents=True, exist_ok=True)
    for filename, assets in build_fixedprompt_seed_assets().items():
        destination = seed_dir / filename
        destination.write_text(json.dumps(assets, ensure_ascii=False, indent=2), encoding="utf-8")
    return []


def _validate_reusable_plan_evo_tree(plan_dir: Path) -> None:
    final_dir = plan_dir / "final"
    required = ["schema.json", "assets.json", "framework.json"]
    missing = [str(final_dir / name) for name in required if not (final_dir / name).exists()]
    if missing:
        raise FileNotFoundError("Incomplete prerequisite plan_evo outputs: " + "; ".join(missing))
    best_dir = plan_dir / "best"
    if best_dir.exists():
        missing_best = [str(best_dir / name) for name in required if not (best_dir / name).exists()]
        if missing_best:
            raise FileNotFoundError("Incomplete prerequisite best plan_evo outputs: " + "; ".join(missing_best))


def _same_hard_reuse_source(plan_dir: Path, source_variant: str) -> bool:
    manifest_path = plan_dir / "hard_schema_reuse.json"
    if not manifest_path.exists():
        return False
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return False
    return str(manifest.get("source_variant") or "") == source_variant


def _resolve_goal(args: argparse.Namespace) -> str:
    """Resolve goal from --goal or interactive input."""
    goal = str(getattr(args, "goal", "") or "").strip()
    if not goal:
        try:
            goal = input("请输入目标: ").strip()
        except EOFError:
            goal = ""
    if not goal:
        raise ValueError("Goal is required. Please provide --goal or enter a non-empty goal.")
    return goal


def _resolve_log_path(output_root: Path, log_file: str) -> Path:
    """Resolve the realtime full-ablation log file path."""
    value = str(log_file or "").strip()
    return Path(value).resolve() if value else output_root / "log.txt"


def _evaluate_variant(llm: LLMClient, rubric: str, variant_name: str, output_dir: Path) -> dict[str, Any]:
    """Evaluate schema and extraction outputs with one unified judge prompt."""
    schema_text = _collect_text(output_dir, "schema.json", max_files=4)
    extraction_text = _collect_text(output_dir, "reviewed_extraction.json", max_files=8)
    prompt = (
        "Evaluate this full paper_extract_agent variant.\n\n"
        f"Variant: {variant_name}\n\n"
        f"Rubric:\n{rubric or 'Score schema completeness, schema consistency, extraction fidelity, missing fields, and provenance.'}\n\n"
        f"Schema artifacts:\n{schema_text}\n\n"
        f"Reviewed extraction artifacts:\n{extraction_text}\n\n"
        "Return JSON with overall_score 0-5, schema_score, extraction_score, strengths, weaknesses, and recommendations."
    )
    feedback = llm.generate(prompt)
    return {
        "variant": variant_name,
        "output_dir": str(output_dir),
        "feedback": feedback,
    }


def _collect_text(root: Path, filename: str, max_files: int) -> str:
    """Collect a few artifact files for unified judging."""
    chunks = []
    for path in sorted(root.rglob(filename))[:max_files]:
        try:
            chunks.append(f"FILE: {path}\n{path.read_text(encoding='utf-8')[:12000]}")
        except Exception as exc:
            chunks.append(f"FILE: {path}\nREAD_ERROR: {exc}")
    return "\n\n".join(chunks) or f"No {filename} files found."


def _read_json(path: Path) -> dict[str, Any]:
    """Read JSON object from path."""
    if not path.exists():
        return {}
    data = json.loads(path.read_text(encoding="utf-8"))
    return data if isinstance(data, dict) else {}


def _is_cache_complete(output_dir: Path, expected_target_count: int | None = None) -> bool:
    """判断一个消融变体缓存是否完整且可用于复用。"""
    summary_path = output_dir / "run_summary.json"
    if not summary_path.exists():
        return False
    try:
        summary = _read_json(summary_path)
    except (OSError, json.JSONDecodeError):
        return False
    if _summary_has_failures(summary):
        return False
    if _summary_has_quality_issues(summary):
        return False
    if expected_target_count is not None:
        try:
            cached_target_count = int(summary.get("target_file_count") or 0)
        except (TypeError, ValueError):
            return False
        if cached_target_count != expected_target_count:
            return False
    stage_outputs = summary.get("stage_outputs", {})
    if not isinstance(stage_outputs, dict) or not stage_outputs:
        return False
    for path_text in stage_outputs.values():
        if not path_text:
            return False
        if not Path(str(path_text)).exists():
            return False
    return True


def _count_target_files(config: Any) -> int:
    """Count current target files so --skip-existing does not hide newly added PDFs."""
    root = Path(config.extract_review.target_input.path)
    if root.is_file():
        return 1
    if not root.exists():
        return 0
    return sum(1 for item in root.glob(config.extract_review.target_input.pattern) if item.is_file())


def _summary_status_flags(summary: dict[str, Any]) -> tuple[bool, bool]:
    """Return (has_system_failure, has_quality_issue) from a run_summary.

    New summaries record failed_document_count (FAILED only) and
    quality_issue_document_count (MAJOR_ERROR only). Legacy summaries mixed
    FAILED and MAJOR_ERROR into failed_documents, so when the quality-issue
    field is absent we split that array by review_status.
    """
    try:
        doc_count = int(summary.get("document_count") or 0)
        target_count = int(summary.get("target_file_count") or 0)
    except (TypeError, ValueError):
        return True, False
    has_system_failure = bool(target_count > 0 and doc_count == 0)
    stage_outputs = summary.get("stage_outputs", {})
    if not isinstance(stage_outputs, dict) or not stage_outputs:
        has_system_failure = True

    if "quality_issue_document_count" in summary or "quality_issue_section_count" in summary:
        try:
            failed_docs = int(summary.get("failed_document_count") or 0)
            failed_sections = int(summary.get("failed_section_count") or 0)
            quality_docs = int(summary.get("quality_issue_document_count") or 0)
            quality_sections = int(summary.get("quality_issue_section_count") or 0)
        except (TypeError, ValueError):
            return True, False
        has_system_failure = has_system_failure or failed_docs > 0 or failed_sections > 0
        return has_system_failure, (quality_docs > 0 or quality_sections > 0)

    # Legacy summary: split failed_documents by review_status.
    failed_docs = int(summary.get("failed_document_count") or 0)
    failed_sections = int(summary.get("failed_section_count") or 0)
    quality_docs = 0
    failed_only_docs = 0
    raw_failed = summary.get("failed_documents")
    if isinstance(raw_failed, list):
        for entry in raw_failed:
            if isinstance(entry, dict):
                status = str(entry.get("review_status", "")).upper()
                if status == "FAILED":
                    failed_only_docs += 1
                elif status == "MAJOR_ERROR":
                    quality_docs += 1
                elif status in {"", "UNKNOWN"}:
                    # Unknown status in a legacy summary counts as a system failure.
                    failed_only_docs += 1
        has_system_failure = has_system_failure or failed_only_docs > 0
    else:
        # No per-document breakdown: treat any reported failure as system-level.
        has_system_failure = has_system_failure or failed_docs > 0 or failed_sections > 0
    return has_system_failure, quality_docs > 0


def _summary_has_failures(summary: dict[str, Any]) -> bool:
    """判断 run_summary 是否包含系统级失败（文档缺失、阶段崩溃、FAILED 等）。"""
    failures, _quality = _summary_status_flags(summary)
    return failures


def _summary_has_quality_issues(summary: dict[str, Any]) -> bool:
    """判断 run_summary 是否包含 review 级质量问题（MAJOR_ERROR）。

    注意：FAILED 由 _summary_has_failures 单独判定，这里不再把 FAILED 计入 bad；
    MAJOR_ERROR 表示提取完成但质量需改善，标记为 ran_with_quality_issues。
    """
    _failures, quality = _summary_status_flags(summary)
    return quality


def _read_optional_text(path: str) -> str:
    """Read optional text file."""
    return Path(path).read_text(encoding="utf-8") if path else ""




def _read_normalized_schema(path: Path) -> dict[str, Any]:
    """Load and validate a schema used to establish branch provenance."""
    data = normalize_schema(json.loads(path.read_text(encoding="utf-8")))
    validate_schema(data)
    return data


def _single_schema_source_from_summary(output_dir: Path) -> str:
    """Return a trustworthy legacy schema selector recorded by run_summary."""
    summary_path = output_dir / "run_summary.json"
    if not summary_path.exists():
        return ""
    try:
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return ""
    source = str(summary.get("downstream_schema_source") or "").strip().lower()
    return source if source in {"best", "final"} else ""


def _discover_extract_only_branches(
    output_dir: Path,
    diagnostics: list[str] | None = None,
) -> list[dict[str, Path | str]]:
    """Find nested and provenance-verified legacy extract-only checkpoints."""
    diagnostics = diagnostics if diagnostics is not None else []
    plan_schemas: dict[str, tuple[Path, dict[str, Any]]] = {}
    for source in ("final", "best"):
        schema_path = output_dir / "plan_evo" / source / "schema.json"
        if not schema_path.exists():
            continue
        try:
            plan_schemas[source] = (schema_path, _read_normalized_schema(schema_path))
        except Exception as exc:
            diagnostics.append(f"ignored invalid {source} plan_evo schema {schema_path}: {exc}")

    branches: list[dict[str, Path | str]] = []
    logical_keys: set[tuple[str, str]] = set()

    def add_branch(
        schema_source: str,
        prompt_checkpoint: str,
        assets_path: Path,
        schema_path: Path,
        target_dir: Path,
        layout: str,
        provenance: str,
    ) -> None:
        key = (schema_source, prompt_checkpoint)
        if key in logical_keys:
            return
        logical_keys.add(key)
        branches.append({
            "label": f"{schema_source}_{prompt_checkpoint}",
            "schema_source": schema_source,
            "prompt_checkpoint": prompt_checkpoint,
            "assets_path": assets_path,
            "schema_path": schema_path,
            "target_dir": target_dir,
            "layout": layout,
            "provenance": provenance,
        })

    # Canonical nested branches take precedence over legacy flat checkpoints.
    for schema_source in ("final", "best"):
        schema_record = plan_schemas.get(schema_source)
        if schema_record is None:
            continue
        schema_path, expected_schema = schema_record
        for prompt_checkpoint in ("final", "best"):
            target_dir = output_dir / "extract_review" / schema_source / prompt_checkpoint
            assets_path = target_dir / "assets.json"
            if not assets_path.exists():
                continue
            schema_input = target_dir / "schema.input.json"
            if schema_input.exists():
                try:
                    if _read_normalized_schema(schema_input) != expected_schema:
                        diagnostics.append(f"ignored nested branch with mismatched schema: {target_dir}")
                        continue
                except Exception as exc:
                    diagnostics.append(f"ignored invalid nested schema provenance {schema_input}: {exc}")
                    continue
            add_branch(
                schema_source,
                prompt_checkpoint,
                assets_path,
                schema_path,
                target_dir,
                "nested",
                "nested_path" if not schema_input.exists() else "nested_path+schema.input.json",
            )

    summary_source = _single_schema_source_from_summary(output_dir)
    for prompt_checkpoint in ("final", "best"):
        target_dir = output_dir / "extract_review" / prompt_checkpoint
        assets_path = target_dir / "assets.json"
        if not assets_path.exists():
            continue
        schema_input = target_dir / "schema.input.json"
        matched_sources: list[str] = []
        provenance = ""
        if schema_input.exists():
            try:
                saved_schema = _read_normalized_schema(schema_input)
                matched_sources = [
                    source
                    for source, (_, schema) in plan_schemas.items()
                    if schema == saved_schema
                ]
                provenance = "schema.input.json"
            except Exception as exc:
                diagnostics.append(f"ignored invalid legacy schema provenance {schema_input}: {exc}")
                continue
            if not matched_sources:
                diagnostics.append(f"ignored legacy checkpoint whose schema matches no plan_evo branch: {target_dir}")
                continue
        elif summary_source and summary_source in plan_schemas:
            matched_sources = [summary_source]
            provenance = "run_summary.json"
        else:
            diagnostics.append(
                f"ignored ambiguous legacy checkpoint without schema.input.json or a single-source run summary: {target_dir}"
            )
            continue

        equivalent = len(matched_sources) > 1
        for schema_source in matched_sources:
            schema_path = plan_schemas[schema_source][0]
            add_branch(
                schema_source,
                prompt_checkpoint,
                assets_path,
                schema_path,
                target_dir,
                "legacy_flat",
                provenance + (" (best/final schemas equivalent)" if equivalent else ""),
            )

    # Non-optimized legacy outputs have one assets file and use the final schema.
    documents_dir = output_dir / "extract_review"
    documents_assets = documents_dir / "assets.json"
    if documents_assets.exists() and "final" in plan_schemas:
        add_branch(
            "final",
            "final",
            documents_assets,
            plan_schemas["final"][0],
            documents_dir,
            "legacy_flat",
            "non_optimized_legacy_layout",
        )
    return branches


def _branch_selector(label: str) -> tuple[str, str]:
    """Return (schema source, prompt checkpoint) for a branch label."""
    parts = str(label).split("_", 1)
    if len(parts) == 2 and parts[0] in {"best", "final"} and parts[1] in {"best", "final"}:
        return parts[0], parts[1]
    if label == "final":
        return "final", "final"
    if label == "best":
        return "best", "best"
    return "final", "final"


def _filter_extract_only_branches(
    branches: list[dict[str, Path | str]],
    downstream_schema_source: str | None,
    target_run_mode: str | None,
) -> list[dict[str, Path | str]]:
    """Filter reusable branches using the same two selectors as normal runs."""
    schema_selector = downstream_schema_source or "both"
    target_selector = target_run_mode or "both"
    selected: list[dict[str, Path | str]] = []
    seen: set[tuple[str, str]] = set()
    seen_physical: set[tuple[str, str]] = set()
    for branch in branches:
        schema_source = str(branch.get("schema_source") or "")
        prompt_checkpoint = str(branch.get("prompt_checkpoint") or "")
        if not schema_source or not prompt_checkpoint:
            schema_source, prompt_checkpoint = _branch_selector(str(branch["label"]))
        if schema_selector != "both" and schema_source != schema_selector:
            continue
        if target_selector != "both" and prompt_checkpoint != target_selector:
            continue
        key = (schema_source, prompt_checkpoint)
        physical_key = (str(branch.get("assets_path") or ""), prompt_checkpoint)
        if key in seen or physical_key in seen_physical:
            continue
        seen.add(key)
        seen_physical.add(physical_key)
        selected.append(branch)
    return selected


def _run_extract_only(
    config: Any,
    variant: dict[str, Any],
    *,
    downstream_schema_source: str | None = None,
    target_run_mode: str | None = None,
) -> None:
    """Run target extraction only, reusing any existing branch assets."""
    from paper_extract_agent.llm import LLMClient
    from paper_extract_agent.pipeline import _discover_target_files
    from paper_extract_agent.extract_review_optimizer import _run_document_batch

    output_dir = Path(config.output_dir)
    target_files = _discover_target_files(
        config.extract_review.target_input.path,
        config.extract_review.target_input.pattern,
    )
    extract_api = config.extract_review.api or config.api
    llm = LLMClient(extract_api)
    diagnostics: list[str] = []
    branches = _discover_extract_only_branches(output_dir, diagnostics)
    branches = _filter_extract_only_branches(
        branches,
        downstream_schema_source,
        target_run_mode,
    )
    if not branches:
        requested_schema = downstream_schema_source or "both"
        requested_target = target_run_mode or "both"
        detail = f" Rejected candidates: {'; '.join(diagnostics)}" if diagnostics else ""
        raise FileNotFoundError(
            f"No reusable extract_review assets/schema pairs found under {output_dir} "
            f"for downstream_schema_source={requested_schema}, target_run_mode={requested_target}. "
            f"Run the requested branch once before using --extract-only.{detail}"
        )

    for branch in branches:
        label = str(branch["label"])
        assets_path = Path(branch["assets_path"])
        schema_path = Path(branch["schema_path"])
        target_dir = Path(branch["target_dir"])
        schema = _read_normalized_schema(schema_path)
        schema_input_path = target_dir / "schema.input.json"
        if schema_input_path.exists() and _read_normalized_schema(schema_input_path) != schema:
            raise ValueError(
                f"Reusable extract_review assets do not match selected schema: {target_dir}"
            )
        assets = json.loads(assets_path.read_text(encoding="utf-8"))
        layout = str(branch.get("layout") or "unknown")
        provenance = str(branch.get("provenance") or "unknown")
        schema_source = str(branch.get("schema_source") or _branch_selector(label)[0])
        prompt_checkpoint = str(branch.get("prompt_checkpoint") or _branch_selector(label)[1])
        print(
            f"[extract-only] selected {layout} branch: schema={schema_source}, "
            f"prompts={prompt_checkpoint}, provenance={provenance}, "
            f"schema_path={schema_path}, target_dir={target_dir}"
        )
        documents = _run_document_batch(
            config.goal, llm, target_dir, "target_documents",
            schema, assets, target_files,
            review_max_retries=config.extract_review.review_max_retries,
            max_workers=config.extract_review.max_workers,
            section_max_workers=config.extract_review.section_max_workers,
            use_pdf_upload=config.extract_review.use_pdf_upload,
            pdf_text_min_chars=config.pdf_text_min_chars,
            pdf_ocr_enabled=config.pdf_ocr_enabled,
            llm_factory=lambda: LLMClient(extract_api),
            skip_completed_documents=config.extract_review.skip_completed_documents,
        )
        (target_dir / "target_documents_result.json").write_text(
            json.dumps({"documents": documents}, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        _update_extract_only_summary(output_dir, documents, config, schema_source, prompt_checkpoint)
        print(f"[extract-only] {label}: {len(documents)} documents")


def _update_extract_only_summary(
    output_dir: Path,
    documents: list[dict[str, Any]],
    config: Any,
    schema_source: str,
    prompt_checkpoint: str,
) -> None:
    """Refresh run_summary.json after an extract-only run so the abort row status
    reflects this run's real documents, not a stale or empty summary.

    MAJOR_ERROR is recorded separately from FAILED so run_full_ablation can
    distinguish quality issues from system failures.
    """
    summary_path = output_dir / "run_summary.json"
    previous = _read_json(summary_path)
    failed_docs = [doc for doc in documents if str(doc.get("review_status", "")).upper() == "FAILED"]
    quality_docs = [doc for doc in documents if str(doc.get("review_status", "")).upper() == "MAJOR_ERROR"]
    failed_section_count = 0
    quality_section_count = 0
    for doc in documents:
        evaluation = doc.get("evaluation_log", {})
        sections = evaluation.get("sections", {}) if isinstance(evaluation, dict) else {}
        if not isinstance(sections, dict):
            continue
        for section in sections.values():
            if not isinstance(section, dict):
                continue
            verdict = str(section.get("final_verdict", "")).upper()
            if verdict == "FAILED":
                failed_section_count += 1
            elif verdict == "MAJOR_ERROR":
                quality_section_count += 1
    updated = dict(previous)
    updated.update({
        "finished_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "stage": "extract_only",
        "model": config.api.model,
        "api_type": config.api.api_type,
        "output_dir": str(output_dir),
        "downstream_schema_source": schema_source,
        "target_run_mode": prompt_checkpoint,
        "document_count": len(documents),
        "target_file_count": len(documents),
        "failed_document_count": len(failed_docs),
        "failed_documents": [
            {
                "source_file": doc.get("source_file", ""),
                "review_status": doc.get("review_status", ""),
                "review_issues": doc.get("review_issues", []),
            }
            for doc in failed_docs
        ],
        "failed_section_count": failed_section_count,
        "quality_issue_document_count": len(quality_docs),
        "quality_issue_documents": [
            {
                "source_file": doc.get("source_file", ""),
                "review_status": doc.get("review_status", ""),
                "review_issues": doc.get("review_issues", []),
            }
            for doc in quality_docs
        ],
        "quality_issue_section_count": quality_section_count,
        "stage_outputs": {
            "extract_review": str(output_dir),
        },
    })
    summary_path.write_text(json.dumps(updated, ensure_ascii=False, indent=2), encoding="utf-8")


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    """Write rows as CSV."""
    if not rows:
        return
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
