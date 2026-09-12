"""Write human-readable reuse metadata for optimized agent artifacts."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
from typing import Any


REUSE_INFO_FILENAME = "reuse_info.txt"


def write_reuse_info_files(config: Any) -> list[Path]:
    """Write reuse_info.txt beside final/best reusable artifacts."""

    runtime = getattr(config, "runtime", object())
    output_dir = Path(getattr(runtime, "output_dir", None) or getattr(config, "output_dir", "output"))
    if not output_dir.exists():
        return []

    text = _build_reuse_info_text(config)
    written: list[Path] = []
    for directory in _find_reusable_artifact_dirs(output_dir):
        info_path = directory / REUSE_INFO_FILENAME
        info_path.write_text(text, encoding="utf-8")
        written.append(info_path)
    return written


def _find_reusable_artifact_dirs(output_dir: Path) -> list[Path]:
    """Find final/best directories that contain reusable prompt/schema assets."""

    reusable_names = {"final", "best"}
    reusable_files = {
        "assets.json",
        "schema.json",
        "framework.json",
        "extract_review_result.json",
    }
    directories: set[Path] = set()
    for artifact_file in reusable_files:
        for path in output_dir.rglob(artifact_file):
            if path.parent.name in reusable_names:
                directories.add(path.parent)
    return sorted(directories)


def _build_reuse_info_text(config: Any) -> str:
    """Build a readable configuration fingerprint for user inspection only."""

    api = getattr(config, "api", object())
    runtime = getattr(config, "runtime", object())
    plan_evo = getattr(config, "plan_evo", object())
    extract_review = getattr(config, "extract_review", object())

    lines = [
        "Reusable artifact information",
        "用途: 仅供人工确认本目录里的 prompts/assets/schema/extraction 是在什么配置下生成的。",
        "注意: 当前复用逻辑不会用本文件做严格匹配；是否复用仍由程序已有的可用性检查决定。",
        "",
        f"generated_at: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
        "",
        "[api]",
        f"api_type: {_value(api, 'api_type')}",
        f"model: {_value(api, 'model')}",
        f"base_url: {_value(api, 'base_url')}",
        f"json_mode_enabled: {_value(api, 'json_mode_enabled')}",
        f"file_input_enabled: {_value(api, 'file_input_enabled')}",
        f"file_reuse_enabled: {_value(api, 'file_reuse_enabled')}",
        "",
        "[runtime]",
        f"output_dir: {_first_value(config, ['output_dir'])}",
        f"output_layout: {_first_value(config, ['output_layout'])}",
        f"log_dir: {_value(runtime, 'log_dir')}",
        f"clean_output: {_first_value(config, ['clean_output'])}",
        f"reuse_optimized_assets: {_first_value(config, ['reuse_optimized_assets'])}",
        "",
        "[plan_evo]",
        f"optimization_enabled: {_value(plan_evo, 'optimization_enabled')}",
        f"iterations: {_first_value(plan_evo, ['iterations', 'optimization_rounds', 'max_iterations'])}",
        f"dynamic_judge_enabled: {_value(plan_evo, 'dynamic_judge_enabled')}",
        f"schema_rounds: {_value(plan_evo, 'schema_rounds')}",
        f"schema_reference_mode: {_value(plan_evo, 'schema_reference_mode')}",
        f"reference_pdfs: {_list_value(plan_evo, 'reference_pdfs')}",
        f"sample_pdfs: {_list_value(plan_evo, 'sample_pdfs')}",
        "",
        "[extract_review]",
        f"optimization_enabled: {_value(extract_review, 'optimization_enabled')}",
        f"iterations: {_first_value(extract_review, ['iterations', 'optimization_rounds', 'max_iterations'])}",
        f"dynamic_judge_enabled: {_value(extract_review, 'dynamic_judge_enabled')}",
        f"sample_pdfs: {_list_value(extract_review, 'sample_pdfs')}",
        f"target_files: {_list_value(extract_review, 'target_files')}",
        f"target_run_mode: {_value(extract_review, 'target_run_mode')}",
        f"review_max_retries: {_value(extract_review, 'review_max_retries')}",
        f"sample_section_count: {_value(extract_review, 'sample_section_count')}",
    ]
    return "\n".join(lines) + "\n"


def _value(obj: Any, name: str) -> str:
    """Return a display value and tolerate missing config fields."""

    value = getattr(obj, name, None)
    if value is None or value == "":
        return "<not set>"
    return str(value)


def _first_value(obj: Any, names: list[str]) -> str:
    """Return the first available value from a list of possible field names."""

    for name in names:
        value = getattr(obj, name, None)
        if value is not None and value != "":
            return str(value)
    return "<not set>"


def _list_value(obj: Any, name: str) -> str:
    """Render a config list as one compact line for reuse_info.txt."""

    value = getattr(obj, name, None)
    if not value:
        return "<not set>"
    if isinstance(value, (list, tuple, set)):
        return "; ".join(str(item) for item in value)
    return str(value)
