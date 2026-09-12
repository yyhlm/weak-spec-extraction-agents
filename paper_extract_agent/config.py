"""paper_extract_agent 的配置加载模块。

这个模块只做配置解析，不做真实模型调用。它读取 `config.yaml` 中的
`paper_extract_agent` 小节，并把相对路径统一解析为相对配置文件所在目录的绝对路径，
这样从不同命令行目录启动时，输出位置和输入文件位置仍然稳定。
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import os
from dotenv import load_dotenv
import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]

load_dotenv(PROJECT_ROOT / ".env")
load_dotenv()


@dataclass
class APIConfig:
    """保存模型服务配置，并通过环境变量名延迟读取真实 API key。"""

    api_type: str = "openai"
    model: str = "gpt-4.1-mini"
    api_key_env: str = "OPENAI_API_KEY"
    base_url: str | None = "https://api.openai.com/v1"
    temperature: float = 0.0
    max_tokens: int = 8192
    request_timeout_sec: int = 600
    use_responses_file_input: bool = False
    use_json_mode: bool = False
    use_env_proxy: bool = False
    extra_headers: dict[str, str] = field(default_factory=dict)  # 自定义 HTTP 头，如 {"User-Agent": "..."}；某些服务商需要额外 header 才能过 CDN

    @property
    def api_key(self) -> str:
        """根据 `api_key_env` 指定的环境变量名读取真实 key。"""
        key = os.environ.get(self.api_key_env, "")
        if not key:
            raise RuntimeError(
                f"Missing API key: environment variable '{self.api_key_env}' is not set"
            )
        return key


@dataclass
class IntentInterpretationConfig:
    """保存可选 intent_interpreter 前置阶段配置。"""

    enabled: bool = False
    api: APIConfig | None = None
    use_compiled_intent_goal: bool = True
    max_pdf_filenames: int = 20  # 0 = disabled；>0 时把最多 N 个不重复 PDF stem 作为弱上下文传入 intent prompt


@dataclass
class TargetInputConfig:
    """保存 extract/review 阶段待抽取论文的位置。"""

    path: str = "./pdf"
    pattern: str = "*.pdf"


@dataclass
class PlanEvoConfig:
    """保存第一阶段配置：plan 生成 framework，evo 生成最终 schema。"""

    api: APIConfig | None = None
    substage_apis: dict[str, APIConfig] = field(default_factory=dict)
    optimization_enabled: bool = True
    iterations: int = 3
    reference_pdfs: list[str] = field(default_factory=list)
    sample_pdfs: list[str] = field(default_factory=list)
    validation_pdfs: list[str] = field(default_factory=list)
    schema_rounds: int = 3
    schema_reference_mode: str = "round_robin"
    reference_context_max_chars: int = 0
    dynamic_judge_enabled: bool = True
    selection_rubric: str = "final"  # "first"=base rubric；"final"=最后一轮 dynamic rubric（兼容旧行为）
    downstream_schema_source: str = "best"
    use_pdf_upload: bool = False
    multi_sample_judge_enabled: bool = True  # 开启时每篇 sample PDF 单独 judge schema，均值作为本轮 score，提高 judge 区分度
    batch_gradient_gating: str = "lower_half"  # "all"=全部文档进梯度；"lower_half"=只取低分一半文档进梯度
    # --- dynamic judge supplement memory (supplement_memory mode) ---
    dynamic_judge_max_active_supplements: int = 8
    dynamic_judge_ttl_steps: int = 3
    dynamic_judge_max_new_per_step: int = 2
    dynamic_judge_max_criterion_chars: int = 320
    dynamic_judge_dedup_threshold: float = 0.55


@dataclass
class ExtractReviewConfig:
    """保存第二阶段配置：extract 生成抽取结果，review 审核并修正。"""

    api: APIConfig | None = None
    substage_apis: dict[str, APIConfig] = field(default_factory=dict)
    optimization_enabled: bool = True
    iterations: int = 2
    sample_pdfs: list[str] = field(default_factory=list)
    validation_pdfs: list[str] = field(default_factory=list)
    rejudge_train_for_diagnostics: bool = False
    sample_section_count: int = 3
    target_input: TargetInputConfig = field(default_factory=TargetInputConfig)
    review_max_retries: int = 1
    dynamic_judge_enabled: bool = True
    selection_rubric: str = "final"  # "first"=base rubric；"final"=最后一轮 dynamic rubric（兼容旧行为）
    textgrad_artifact_mode: str = "full_section"
    max_workers: int = 1
    section_max_workers: int = 1
    use_pdf_upload: bool = False
    target_run_mode: str = "both"
    skip_completed_documents: bool = False
    batch_loss_enabled: bool = False
    batch_size: int = 0
    batch_gradient_gating: str = "lower_half"  # "all"=全部文档进梯度；"lower_half"=只取低分一半文档进梯度
    # --- dynamic judge supplement memory (supplement_memory mode) ---
    dynamic_judge_max_active_supplements: int = 8
    dynamic_judge_ttl_steps: int = 3
    dynamic_judge_max_new_per_step: int = 2
    dynamic_judge_max_criterion_chars: int = 320
    dynamic_judge_dedup_threshold: float = 0.55


@dataclass
class PaperExtractAgentConfig:
    """paper_extract_agent 顶层配置对象。"""

    api: APIConfig
    goal: str = ""
    output_dir: str = "./output"
    output_layout: str = "bucketed"
    output_language: str = "auto"
    clean_output: bool = False
    reuse_optimized_assets: bool = True
    pdf_text_min_chars: int = 80
    pdf_ocr_enabled: bool = False
    textgrad_context_max_chars: int = 0
    intent_interpretation: IntentInterpretationConfig = field(default_factory=IntentInterpretationConfig)
    plan_evo: PlanEvoConfig = field(default_factory=PlanEvoConfig)
    extract_review: ExtractReviewConfig = field(default_factory=ExtractReviewConfig)


def _resolve_path(base_dir: Path, value: str) -> str:
    """把单个路径解析为绝对路径。"""
    path = Path(value)
    if path.is_absolute():
        return str(path)
    return str((base_dir / path).resolve())


def _resolve_paths(base_dir: Path, values: list[str] | None) -> list[str]:
    """把路径列表解析为绝对路径；目录会展开为其中的 PDF 文件。"""
    resolved: list[str] = []
    for item in values or []:
        path = Path(_resolve_path(base_dir, item))
        if path.is_dir():
            resolved.extend(str(pdf.resolve()) for pdf in sorted(path.glob("*.pdf"), key=lambda candidate: candidate.name.lower()))
            continue
        resolved.append(str(path))
    return resolved


def _require_mapping(value: Any, name: str) -> dict[str, Any]:
    """确保配置小节是 mapping，避免 YAML 结构错位后被静默忽略。"""
    if value is None:
        return {}
    if not isinstance(value, dict):
        raise ValueError(f"{name} must be a mapping")
    return value


def _parse_bool(data: dict[str, Any], key: str, default: bool, name: str) -> bool:
    """严格读取布尔值；字符串 false/true 不自动转换。"""
    value = data.get(key, default)
    if not isinstance(value, bool):
        raise ValueError(f"{name}.{key} must be a boolean")
    return value


def _parse_int(data: dict[str, Any], key: str, default: int, name: str, minimum: int = 0) -> int:
    """读取整数配置，并检查下限。"""
    value = data.get(key, default)
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{name}.{key} must be an integer")
    if value < minimum:
        raise ValueError(f"{name}.{key} must be >= {minimum}")
    return value


def _parse_float(
    data: dict[str, Any], key: str, default: float, name: str, minimum: float = 0.0, maximum: float | None = None
) -> float:
    """读取浮点配置，并检查区间。"""
    value = data.get(key, default)
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name}.{key} must be a number")
    value = float(value)
    if value < minimum:
        raise ValueError(f"{name}.{key} must be >= {minimum}")
    if maximum is not None and value > maximum:
        raise ValueError(f"{name}.{key} must be <= {maximum}")
    return value


def _parse_enum(data: dict[str, Any], key: str, default: str, allowed: set[str], name: str) -> str:
    """读取枚举配置，并在配置加载阶段暴露错误。"""
    value = str(data.get(key, default)).strip().lower()
    if value not in allowed:
        joined = "/".join(sorted(allowed))
        raise ValueError(f"{name}.{key} must be one of: {joined}")
    return value


def _parse_path_list(base_dir: Path, data: dict[str, Any], key: str, name: str) -> list[str]:
    """读取路径列表，并把每个路径解析到配置文件目录。"""
    value = data.get(key, [])
    if value is None:
        return []
    if not isinstance(value, list) or any(not isinstance(item, str) for item in value):
        raise ValueError(f"{name}.{key} must be a list of strings")
    return _resolve_paths(base_dir, value)


def _parse_api(data: dict[str, Any] | None) -> APIConfig:
    """解析 API 配置。"""
    data = _require_mapping(data, "api")
    api_type = _parse_enum(data, "api_type", APIConfig.api_type, {"openai", "gemini"}, "api")
    extra_headers_raw = data.get("extra_headers", {})
    extra_headers = {}
    if isinstance(extra_headers_raw, dict):
        for k, v in extra_headers_raw.items():
            if isinstance(v, str):
                extra_headers[str(k)] = v
    return APIConfig(
        api_type=api_type,
        model=str(data.get("model", APIConfig.model)),
        api_key_env=str(data.get("api_key_env", APIConfig.api_key_env)),
        base_url=data.get("base_url", APIConfig.base_url),
        temperature=float(data.get("temperature", APIConfig.temperature)),
        max_tokens=_parse_int(data, "max_tokens", APIConfig.max_tokens, "api", minimum=1),
        request_timeout_sec=_parse_int(data, "request_timeout_sec", APIConfig.request_timeout_sec, "api", minimum=1),
        use_responses_file_input=_parse_bool(data, "use_responses_file_input", False, "api"),
        use_json_mode=_parse_bool(data, "use_json_mode", False, "api"),
        use_env_proxy=_parse_bool(data, "use_env_proxy", False, "api"),
        extra_headers=extra_headers,
    )


def _parse_stage_api(data: dict[str, Any], base_api: APIConfig, context: str) -> APIConfig | None:
    """解析阶段级 API 覆盖；未配置时返回 None。"""
    if "api" not in data:
        return None
    stage_data = _require_mapping(data.get("api"), f"{context}.api")
    merged = asdict(base_api)
    merged.update(stage_data)
    return _parse_api(merged)


def _parse_substage_apis(
    data: dict[str, Any],
    inherited_api: APIConfig,
    context: str,
    allowed: set[str],
) -> dict[str, APIConfig]:
    """解析子阶段 API 覆盖；每个子阶段继承阶段级 API。"""
    if "substage_apis" not in data:
        return {}
    raw = _require_mapping(data.get("substage_apis"), f"{context}.substage_apis")
    parsed: dict[str, APIConfig] = {}
    for raw_name, raw_api in raw.items():
        name = str(raw_name).strip().lower()
        if name not in allowed:
            joined = "/".join(sorted(allowed))
            raise ValueError(f"{context}.substage_apis contains unsupported substage '{raw_name}'; allowed: {joined}")
        substage_data = _require_mapping(raw_api, f"{context}.substage_apis.{name}")
        merged = asdict(inherited_api)
        merged.update(substage_data)
        parsed[name] = _parse_api(merged)
    return parsed


def load_paper_extract_config(path: str) -> PaperExtractAgentConfig:
    """从 YAML 文件加载 paper_extract_agent 配置。"""
    raw_path = Path(path)
    config_path = raw_path.resolve()
    if not config_path.exists() and not raw_path.is_absolute():
        project_relative = PROJECT_ROOT / raw_path
        if project_relative.exists():
            config_path = project_relative.resolve()
    # Let each copied project/config directory carry its own .env. This matters
    # for parallel ablation folders that intentionally use different API keys.
    load_dotenv(config_path.parent / ".env", override=True)
    raw = yaml.safe_load(config_path.read_text(encoding="utf-8")) or {}
    if not isinstance(raw, dict):
        raise ValueError("config root must be a mapping")
    if "plan" in raw:
        raise ValueError("legacy top-level plan section is not supported; use paper_extract_agent.plan_evo")
    base_dir = config_path.parent
    agent_data = _require_mapping(raw.get("paper_extract_agent", {}), "paper_extract_agent")
    plan_data = _require_mapping(agent_data.get("plan_evo", {}), "paper_extract_agent.plan_evo")
    extract_data = _require_mapping(agent_data.get("extract_review", {}), "paper_extract_agent.extract_review")
    intent_data = _require_mapping(agent_data.get("intent_interpretation", {}), "paper_extract_agent.intent_interpretation")
    target_data = _require_mapping(extract_data.get("target_input", {}), "paper_extract_agent.extract_review.target_input")
    target_run_mode = _parse_enum(
        extract_data,
        "target_run_mode",
        "both",
        {"final", "best", "both"},
        "paper_extract_agent.extract_review",
    )
    downstream_schema_source = _parse_enum(
        plan_data,
        "downstream_schema_source",
        "best",
        {"best", "final", "both"},
        "paper_extract_agent.plan_evo",
    )

    base_api = _parse_api(raw.get("api"))
    plan_api = _parse_stage_api(plan_data, base_api, "paper_extract_agent.plan_evo")
    extract_api = _parse_stage_api(extract_data, base_api, "paper_extract_agent.extract_review")
    intent_api = _parse_stage_api(intent_data, base_api, "paper_extract_agent.intent_interpretation")

    return PaperExtractAgentConfig(
        api=base_api,
        goal="",
        output_dir=_resolve_path(base_dir, agent_data.get("output_dir", "./output")),
        output_layout=_parse_enum(
            agent_data,
            "output_layout",
            "bucketed",
            {"bucketed", "flat"},
            "paper_extract_agent",
        ),
        output_language=str(agent_data.get("output_language", "auto")).strip() or "auto",
        clean_output=_parse_bool(agent_data, "clean_output", False, "paper_extract_agent"),
        reuse_optimized_assets=_parse_bool(agent_data, "reuse_optimized_assets", True, "paper_extract_agent"),
        pdf_text_min_chars=_parse_int(agent_data, "pdf_text_min_chars", 80, "paper_extract_agent", minimum=0),
        pdf_ocr_enabled=_parse_bool(agent_data, "pdf_ocr_enabled", False, "paper_extract_agent"),
        textgrad_context_max_chars=_parse_int(agent_data, "textgrad_context_max_chars", 0, "paper_extract_agent", minimum=0),
        intent_interpretation=IntentInterpretationConfig(
            enabled=_parse_bool(intent_data, "enabled", False, "paper_extract_agent.intent_interpretation"),
            api=intent_api,
            use_compiled_intent_goal=_parse_bool(intent_data, "use_compiled_intent_goal", True, "paper_extract_agent.intent_interpretation"),
            max_pdf_filenames=_parse_int(intent_data, "max_pdf_filenames", 20, "paper_extract_agent.intent_interpretation", minimum=0),
        ),
        plan_evo=PlanEvoConfig(
            api=plan_api,
            substage_apis=_parse_substage_apis(
                plan_data,
                plan_api or base_api,
                "paper_extract_agent.plan_evo",
                {"asset_generation", "framework", "schema_evolution", "judge", "judge_update", "textgrad"},
            ),
            optimization_enabled=_parse_bool(plan_data, "optimization_enabled", True, "paper_extract_agent.plan_evo"),
            iterations=_parse_int(plan_data, "iterations", PlanEvoConfig.iterations, "paper_extract_agent.plan_evo", minimum=0),
            reference_pdfs=_parse_path_list(base_dir, plan_data, "reference_pdfs", "paper_extract_agent.plan_evo"),
            sample_pdfs=_parse_path_list(base_dir, plan_data, "sample_pdfs", "paper_extract_agent.plan_evo"),
            validation_pdfs=_parse_path_list(base_dir, plan_data, "validation_pdfs", "paper_extract_agent.plan_evo"),
            schema_rounds=_parse_int(plan_data, "schema_rounds", PlanEvoConfig.schema_rounds, "paper_extract_agent.plan_evo", minimum=1),
            schema_reference_mode=_parse_enum(
                plan_data,
                "schema_reference_mode",
                PlanEvoConfig.schema_reference_mode,
                {"round_robin", "chunked"},
                "paper_extract_agent.plan_evo",
            ),
            reference_context_max_chars=_parse_int(
                plan_data,
                "reference_context_max_chars",
                PlanEvoConfig.reference_context_max_chars,
                "paper_extract_agent.plan_evo",
                minimum=0,
            ),
            dynamic_judge_enabled=_parse_bool(plan_data, "dynamic_judge_enabled", True, "paper_extract_agent.plan_evo"),
            selection_rubric=_parse_enum(
                plan_data,
                "selection_rubric",
                PlanEvoConfig.selection_rubric,
                {"first", "final"},
                "paper_extract_agent.plan_evo",
            ),
            downstream_schema_source=downstream_schema_source,
            use_pdf_upload=_parse_bool(plan_data, "use_pdf_upload", False, "paper_extract_agent.plan_evo"),
            multi_sample_judge_enabled=_parse_bool(plan_data, "multi_sample_judge_enabled", True, "paper_extract_agent.plan_evo"),
            batch_gradient_gating=_parse_enum(
                plan_data,
                "batch_gradient_gating",
                PlanEvoConfig.batch_gradient_gating,
                {"all", "lower_half"},
                "paper_extract_agent.plan_evo",
            ),
            dynamic_judge_max_active_supplements=_parse_int(
                plan_data, "dynamic_judge_max_active_supplements",
                PlanEvoConfig.dynamic_judge_max_active_supplements, "paper_extract_agent.plan_evo", minimum=0,
            ),
            dynamic_judge_ttl_steps=_parse_int(
                plan_data, "dynamic_judge_ttl_steps",
                PlanEvoConfig.dynamic_judge_ttl_steps, "paper_extract_agent.plan_evo", minimum=1,
            ),
            dynamic_judge_max_new_per_step=_parse_int(
                plan_data, "dynamic_judge_max_new_per_step",
                PlanEvoConfig.dynamic_judge_max_new_per_step, "paper_extract_agent.plan_evo", minimum=0,
            ),
            dynamic_judge_max_criterion_chars=_parse_int(
                plan_data, "dynamic_judge_max_criterion_chars",
                PlanEvoConfig.dynamic_judge_max_criterion_chars, "paper_extract_agent.plan_evo", minimum=1,
            ),
            dynamic_judge_dedup_threshold=_parse_float(
                plan_data, "dynamic_judge_dedup_threshold",
                PlanEvoConfig.dynamic_judge_dedup_threshold, "paper_extract_agent.plan_evo", minimum=0.0, maximum=1.0,
            ),
        ),
        extract_review=ExtractReviewConfig(
            api=extract_api,
            substage_apis=_parse_substage_apis(
                extract_data,
                extract_api or base_api,
                "paper_extract_agent.extract_review",
                {"asset_generation", "candidate", "resolve", "review", "judge", "judge_update", "textgrad"},
            ),
            optimization_enabled=_parse_bool(extract_data, "optimization_enabled", True, "paper_extract_agent.extract_review"),
            iterations=_parse_int(extract_data, "iterations", ExtractReviewConfig.iterations, "paper_extract_agent.extract_review", minimum=0),
            sample_pdfs=_parse_path_list(base_dir, extract_data, "sample_pdfs", "paper_extract_agent.extract_review"),
            validation_pdfs=_parse_path_list(base_dir, extract_data, "validation_pdfs", "paper_extract_agent.extract_review"),
            rejudge_train_for_diagnostics=_parse_bool(
                extract_data,
                "rejudge_train_for_diagnostics",
                ExtractReviewConfig.rejudge_train_for_diagnostics,
                "paper_extract_agent.extract_review",
            ),
            sample_section_count=_parse_int(extract_data, "sample_section_count", 3, "paper_extract_agent.extract_review", minimum=0),
            target_input=TargetInputConfig(
                path=_resolve_path(base_dir, target_data.get("path", "./pdf")),
                pattern=str(target_data.get("pattern", "*.pdf")),
            ),
            review_max_retries=_parse_int(extract_data, "review_max_retries", 1, "paper_extract_agent.extract_review", minimum=0),
            dynamic_judge_enabled=_parse_bool(extract_data, "dynamic_judge_enabled", True, "paper_extract_agent.extract_review"),
            selection_rubric=_parse_enum(
                extract_data,
                "selection_rubric",
                ExtractReviewConfig.selection_rubric,
                {"first", "final"},
                "paper_extract_agent.extract_review",
            ),
            textgrad_artifact_mode=_parse_enum(
                extract_data,
                "textgrad_artifact_mode",
                ExtractReviewConfig.textgrad_artifact_mode,
                {"summary", "compact_full", "full_section"},
                "paper_extract_agent.extract_review",
            ),
            max_workers=_parse_int(extract_data, "max_workers", 1, "paper_extract_agent.extract_review", minimum=1),
            section_max_workers=_parse_int(extract_data, "section_max_workers", 1, "paper_extract_agent.extract_review", minimum=1),
            use_pdf_upload=_parse_bool(extract_data, "use_pdf_upload", False, "paper_extract_agent.extract_review"),
            target_run_mode=target_run_mode,
            skip_completed_documents=_parse_bool(
                extract_data,
                "skip_completed_documents",
                False,
                "paper_extract_agent.extract_review",
            ),
            batch_loss_enabled=_parse_bool(
                extract_data,
                "batch_loss_enabled",
                False,
                "paper_extract_agent.extract_review",
            ),
            batch_size=_parse_int(
                extract_data,
                "batch_size",
                0,
                "paper_extract_agent.extract_review",
                minimum=0,
            ),
            batch_gradient_gating=_parse_enum(
                extract_data,
                "batch_gradient_gating",
                ExtractReviewConfig.batch_gradient_gating,
                {"all", "lower_half"},
                "paper_extract_agent.extract_review",
            ),
            dynamic_judge_max_active_supplements=_parse_int(
                extract_data, "dynamic_judge_max_active_supplements",
                ExtractReviewConfig.dynamic_judge_max_active_supplements, "paper_extract_agent.extract_review", minimum=0,
            ),
            dynamic_judge_ttl_steps=_parse_int(
                extract_data, "dynamic_judge_ttl_steps",
                ExtractReviewConfig.dynamic_judge_ttl_steps, "paper_extract_agent.extract_review", minimum=1,
            ),
            dynamic_judge_max_new_per_step=_parse_int(
                extract_data, "dynamic_judge_max_new_per_step",
                ExtractReviewConfig.dynamic_judge_max_new_per_step, "paper_extract_agent.extract_review", minimum=0,
            ),
            dynamic_judge_max_criterion_chars=_parse_int(
                extract_data, "dynamic_judge_max_criterion_chars",
                ExtractReviewConfig.dynamic_judge_max_criterion_chars, "paper_extract_agent.extract_review", minimum=1,
            ),
            dynamic_judge_dedup_threshold=_parse_float(
                extract_data, "dynamic_judge_dedup_threshold",
                ExtractReviewConfig.dynamic_judge_dedup_threshold, "paper_extract_agent.extract_review", minimum=0.0, maximum=1.0,
            ),
        ),
    )
