"""paper_extract_agent 命令行入口。"""

from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime
from pathlib import Path
from types import TracebackType
from typing import Sequence

from .config import load_paper_extract_config
from .extract_review_optimizer import run_standalone_review


_STAGE_ALIASES = {
    "plan_evo_textgrad": "plan_evo",
    "extract_review_textgrad": "extract_review",
}
_REQUESTED_STAGE_ALIAS: str | None = None


def _normalize_stage_aliases_in_argv() -> None:
    """Normalize TextGrad-only stage aliases before argparse validates choices."""

    global _REQUESTED_STAGE_ALIAS
    for index, value in enumerate(sys.argv[:-1]):
        if value == "--stage" and sys.argv[index + 1] in _STAGE_ALIASES:
            _REQUESTED_STAGE_ALIAS = sys.argv[index + 1]
            sys.argv[index + 1] = _STAGE_ALIASES[sys.argv[index + 1]]


_normalize_stage_aliases_in_argv()
from .llm import LLMClient, UsageTracker
from .logging_utils import print_event
from .pipeline import prepare_output_directory, run_pipeline, write_run_summary
from .schema import normalize_schema, validate_schema


PROJECT_ROOT = Path(__file__).resolve().parents[1]


class _TeeStream:
    """把 stdout/stderr 同时写到原控制台和日志文件。"""

    def __init__(self, original, log_file):
        """保存原始流和日志文件对象。"""
        self.original = original
        self.log_file = log_file

    def write(self, text: str) -> int:
        """写入控制台和日志文件。"""
        self.original.write(text)
        self.log_file.write(text)
        return len(text)

    def flush(self) -> None:
        """刷新控制台和日志文件。"""
        self.original.flush()
        self.log_file.flush()


class _ConsoleLogger:
    """轻量控制台日志复制器，不污染全局 logging 配置。"""

    def __init__(self, enabled: bool, log_dir: Path):
        """记录是否启用日志和日志目录。"""
        self.enabled = enabled
        self.log_dir = log_dir
        self.path: Path | None = None
        self._file = None
        self._stdout = None
        self._stderr = None

    def __enter__(self) -> "_ConsoleLogger":
        """进入上下文时打开日志文件并接管 stdout/stderr。"""
        if not self.enabled:
            return self
        self.log_dir.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
        self.path = self.log_dir / f"paper_extract_agent_{stamp}.log"
        self._file = self.path.open("w", encoding="utf-8")
        self._stdout = sys.stdout
        self._stderr = sys.stderr
        sys.stdout = _TeeStream(sys.stdout, self._file)
        sys.stderr = _TeeStream(sys.stderr, self._file)
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        """退出上下文时恢复 stdout/stderr 并关闭日志文件。"""
        if not self.enabled:
            return
        if self._stdout is not None:
            sys.stdout = self._stdout
        if self._stderr is not None:
            sys.stderr = self._stderr
        if self._file is not None:
            self._file.close()


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """解析命令行参数。"""
    parser = argparse.ArgumentParser(description="Paper extraction agent: plan/evo + extract/review.")
    parser.add_argument("--config", required=True, help="YAML config path.")
    parser.add_argument(
        "--stage",
        choices=[
            "plan_evo",
            "plan_evo_textgrad",
            "extract_review",
            "extract_review_textgrad",
            "review",
            "batch",
            "all",
        ],
        default="all",
    )
    parser.add_argument("--goal", default="", help="Extraction goal. If omitted, the CLI asks for it.")
    parser.add_argument("--output-dir", default="", help="Override paper_extract_agent.output_dir.")
    parser.add_argument("--flat-output", action="store_true", help="Write stages directly under --output-dir.")
    parser.add_argument("--no-plan-evo-optimize", action="store_true")
    parser.add_argument("--no-extract-review-optimize", action="store_true")
    parser.add_argument("--schema-file", default="", help="Use an existing schema for extract_review stage.")
    parser.add_argument(
        "--downstream-schema-source",
        choices=["best", "final", "both"],
        default="",
        help="Override plan_evo.downstream_schema_source for stage=all.",
    )
    parser.add_argument(
        "--target-run-mode",
        choices=["best", "final", "both"],
        default="",
        help="Override extract_review.target_run_mode.",
    )
    parser.add_argument("--extract-json", default="", help="Existing extraction JSON for standalone review stage.")
    parser.add_argument("--source-file", default="", help="Optional source paper/text file for standalone review stage.")
    parser.add_argument("--nolog", action="store_true", help="Do not write console output to log file.")
    parser.add_argument("--log-dir", default="", help="Directory for paper_extract_agent console logs.")
    parser.add_argument("--clean-output", action="store_true", help="Remove stale stage output directories before running.")
    parser.add_argument("--no-reuse-optimized-assets", action="store_true", help="Do not reuse existing optimized prompts/assets.")
    parser.add_argument("--skip-completed-documents", action="store_true", help="Reuse completed target document outputs and extract only missing target documents.")
    return parser.parse_args(argv)


def run_from_args(argv: Sequence[str] | None = None) -> dict:
    """加载配置、应用命令行覆盖项，并运行流水线。"""
    args = parse_args(argv)
    log_dir = Path(args.log_dir).resolve() if args.log_dir else PROJECT_ROOT / "log"
    with _ConsoleLogger(enabled=not args.nolog, log_dir=log_dir) as console_logger:
        if console_logger.path:
            print_event(f"Console log file: {console_logger.path}", module="paper_extract_agent.main")
        else:
            print_event("Console log file: disabled (--nolog)", module="paper_extract_agent.main")

        config = load_paper_extract_config(args.config)
        if args.goal:
            config.goal = args.goal
        else:
            config.goal = _read_goal_from_stdin()
        if args.output_dir:
            config.output_dir = args.output_dir
        if args.flat_output:
            config.output_layout = "flat"
        if args.clean_output:
            config.clean_output = True
        if args.no_reuse_optimized_assets:
            config.reuse_optimized_assets = False
        if args.skip_completed_documents:
            config.extract_review.skip_completed_documents = True
        if args.no_plan_evo_optimize:
            config.plan_evo.optimization_enabled = False
        if args.no_extract_review_optimize:
            config.extract_review.optimization_enabled = False
        if args.downstream_schema_source:
            config.plan_evo.downstream_schema_source = args.downstream_schema_source
        if args.target_run_mode:
            config.extract_review.target_run_mode = args.target_run_mode
        requested_stage = _REQUESTED_STAGE_ALIAS or args.stage
        if requested_stage == "plan_evo_textgrad":
            config.plan_evo.optimization_enabled = True
        elif requested_stage == "extract_review_textgrad":
            config.extract_review.optimization_enabled = True

        print_event(f"Stage: {requested_stage}", module="paper_extract_agent.main")
        print_event(f"Goal: {config.goal}", module="paper_extract_agent.main")
        print_event(f"Output dir: {config.output_dir}", module="paper_extract_agent.main")
        print_event(f"Output layout: {config.output_layout}", module="paper_extract_agent.main")
        print_event(
            "Optimization: "
            f"plan_evo={config.plan_evo.optimization_enabled}, "
            f"extract_review={config.extract_review.optimization_enabled}",
            module="paper_extract_agent.main",
        )
        print_event(
            f"Optimized asset reuse: {config.reuse_optimized_assets}",
            module="paper_extract_agent.main",
        )
        if args.stage == "review":
            if not args.schema_file:
                raise ValueError("--schema-file is required when stage=review")
            if not args.extract_json:
                raise ValueError("--extract-json is required when stage=review")
            usage_tracker = UsageTracker()
            started_at = datetime.now()
            started_perf = time.perf_counter()
            schema = normalize_schema(json.loads(Path(args.schema_file).read_text(encoding="utf-8")))
            validate_schema(schema)
            output_hygiene = prepare_output_directory(
                Path(config.output_dir) / "standalone_review",
                config.clean_output,
                stage_label="standalone_review",
            )
            substage_llms = {
                name: LLMClient(api_config, usage_tracker=usage_tracker)
                for name, api_config in (config.extract_review.substage_apis or {}).items()
            }
            result = {
                "review": run_standalone_review(
                    goal=config.goal,
                    llm=LLMClient(config.extract_review.api or config.api, usage_tracker=usage_tracker),
                    output_dir=Path(config.output_dir),
                    schema=schema,
                    extraction_file=Path(args.extract_json),
                    source_file=Path(args.source_file) if args.source_file else None,
                    review_max_retries=config.extract_review.review_max_retries,
                    pdf_text_min_chars=config.pdf_text_min_chars,
                    pdf_ocr_enabled=config.pdf_ocr_enabled,
                    substage_llms=substage_llms,
                )
            }
            review_targets = [Path(args.extract_json)]
            if args.source_file:
                review_targets.append(Path(args.source_file))
            write_run_summary(
                Path(config.output_dir),
                config,
                "review",
                result,
                review_targets,
                started_at,
                time.perf_counter() - started_perf,
                usage_tracker=usage_tracker,
                output_hygiene=output_hygiene,
            )
            return result
        else:
            pipeline_stage = "extract_review" if args.stage == "batch" else args.stage

        if _REQUESTED_STAGE_ALIAS == "plan_evo_textgrad":
            pipeline_stage = "plan_evo"
            config.plan_evo.optimization_enabled = True
        elif _REQUESTED_STAGE_ALIAS == "extract_review_textgrad":
            pipeline_stage = "extract_review"
            config.extract_review.optimization_enabled = True

        result = run_pipeline(config, pipeline_stage, schema_file=args.schema_file)
        from paper_extract_agent.reuse_manifest import write_reuse_info_files

        reuse_info_files = write_reuse_info_files(config)
        if reuse_info_files:
            print_event(
                f"Reuse information files generated: {len(reuse_info_files)}",
                module="paper_extract_agent.main",
            )
        print_event(f"Completed stage: {requested_stage}", module="paper_extract_agent.main")
        for stage_name, stage_result in result.items():
            output_dir = stage_result.get("output_dir", "") if isinstance(stage_result, dict) else ""
            print_event(f"{stage_name} output: {output_dir}", module="paper_extract_agent.main")
        return result


def _read_goal_from_stdin() -> str:
    """从命令行交互读取用户目标；目标不能为空。"""
    prompt = "请输入目标: "
    try:
        goal = input(prompt).strip()
    except EOFError:
        goal = ""
    if not goal:
        raise ValueError("Goal is required. Please provide --goal or enter a non-empty goal.")
    return goal


def main() -> None:
    """CLI 主入口。"""
    run_from_args()


if __name__ == "__main__":
    main()
