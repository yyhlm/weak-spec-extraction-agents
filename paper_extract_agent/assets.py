"""paper_extract_agent 阶段资产的解析与校验。

阶段资产指 LLM 自动生成的 `initial_prompts`、`judge_rubric` 和 `output_contract`。这些内容是后续 TextGrad 的优化对象和评价依据，所以必须先做结构校验，避免坏 JSON 静悄悄进入流程。
"""

from __future__ import annotations

from typing import Any

import inspect
import json

from .json_utils import extract_json_object


def parse_stage_assets(raw: str, expected_stage: str) -> dict[str, Any]:
    """把 LLM 回复解析成某个阶段的资产 JSON。"""
    data = extract_json_object(raw)
    if not isinstance(data, dict):
        raise ValueError("Stage assets must be a JSON object")

    if str(data.get("stage_name", "")).strip() != expected_stage:
        raise ValueError(f"Stage assets have wrong stage_name: expected {expected_stage}")

    prompts = data.get("initial_prompts")
    if not isinstance(prompts, dict) or not prompts:
        raise ValueError("Stage assets require non-empty initial_prompts")

    judge_rubric = data.get("judge_rubric")
    if isinstance(judge_rubric, dict):
        # judge_rubric 可以由 LLM 以结构化对象返回；这里仅做格式归一化，
        # 不补充任何缺失内容，方便后续统一拼进 judge prompt。
        data["judge_rubric"] = json.dumps(judge_rubric, ensure_ascii=False, indent=2)
    elif not str(judge_rubric or "").strip():
        raise ValueError("Stage assets require judge_rubric")

    contract = data.get("output_contract")
    if not isinstance(contract, dict) or not contract:
        raise ValueError("Stage assets require non-empty output_contract")

    data.pop("success_criteria", None)
    return data


def _is_non_empty_asset_value(value: Any, allowed_types: tuple[type, ...]) -> bool:
    """判断 LLM 是否显式给出了非空资产内容；不做任何默认内容补全。"""
    if not isinstance(value, allowed_types):
        return False
    if isinstance(value, str):
        return bool(value.strip())
    return bool(value)


def validate_seed_assets(seed: dict[str, Any] | None, stage_name: str) -> None:
    """Validate that *seed* contains the required stage asset keys.

    When ``seed_assets`` is provided (e.g. from fixedprompt baseline or asset
    seed reuse), this check prevents a malformed dict from silently passing
    through and crashing later with a cryptic ``KeyError`` deep inside the
    optimizer.  It enforces the same contract as :func:`parse_stage_assets`.
    """
    if not seed:
        return  # None / empty — caller will fall back to normal generation
    if not isinstance(seed, dict):
        raise ValueError("seed_assets must be a dict, got %s" % type(seed).__name__)
    prompts = seed.get("initial_prompts")
    if not isinstance(prompts, dict) or not prompts:
        raise ValueError(
            "seed_assets.initial_prompts must be a non-empty dict; "
            "it should contain the executable prompts for %s" % stage_name
        )
    rubric = seed.get("judge_rubric")
    if not rubric or not str(rubric).strip():
        raise ValueError(
            "seed_assets.judge_rubric must be a non-empty string (or dict); "
            "it is used by the internal judge to evaluate %s" % stage_name
        )
    contract = seed.get("output_contract")
    if not isinstance(contract, dict) or not contract:
        raise ValueError(
            "seed_assets.output_contract must be a non-empty dict; "
            "it defines the machine-readable contract for %s" % stage_name
        )


def generate_stage_assets_with_retry(
    llm: Any,
    prompt: str,
    system_prompt: str,
    expected_stage: str,
) -> dict[str, Any]:
    """生成阶段资产；关键字段缺失时只重试，不自动补默认值。"""
    last_raw = ""
    last_error = ""
    current_prompt = prompt
    max_attempts = 3
    for attempt in range(max_attempts):
        raw = generate_text_with_max_tokens(
            llm,
            current_prompt,
            system_prompt=system_prompt,
            json_mode=True,
            max_tokens=8192,
        )
        last_raw = raw
        try:
            return parse_stage_assets(raw, expected_stage=expected_stage)
        except ValueError as exc:
            last_error = str(exc)
            if attempt < max_attempts - 1:
                current_prompt += (
                    "\n\nRETRY INSTRUCTION:\n"
                    "Your previous response violated the required JSON contract. "
                    f"The validation error was: {last_error}. "
                    "Return ONLY one valid JSON object with non-empty keys: "
                    "stage_name, initial_prompts, judge_rubric, output_contract. "
                    "Do not omit, rename, or replace these required keys. "
                    f"stage_name must be exactly {expected_stage}. No markdown."
                )
                continue
    raise RuntimeError(
        f"Failed to generate valid {expected_stage} assets after {max_attempts} attempts. "
        f"Last error: {last_error}. Last response preview: {last_raw[:800]}"
    )


def generate_text(llm: Any, prompt: str, system_prompt: str | None = None, json_mode: bool = False) -> str:
    """兼容调用真实 LLMClient 和测试 FakeLLM。"""
    method = llm.generate
    kwargs: dict[str, Any] = {}
    supported = _supported_keyword_names(method)
    if _accepts_any_keyword(method) or "system_prompt" in supported:
        kwargs["system_prompt"] = system_prompt
    elif "system" in supported:
        kwargs["system"] = system_prompt or ""
    if _accepts_any_keyword(method) or "json_mode" in supported:
        kwargs["json_mode"] = json_mode
    return method(prompt, **kwargs)


def generate_text_with_max_tokens(
    llm: Any,
    prompt: str,
    system_prompt: str | None = None,
    json_mode: bool = False,
    max_tokens: int | None = None,
) -> str:
    """Temporarily cap max_tokens for short meta-generation calls such as assets."""
    config = getattr(llm, "config", None)
    if max_tokens is None or not hasattr(config, "max_tokens"):
        return generate_text(llm, prompt, system_prompt=system_prompt, json_mode=json_mode)
    old_max_tokens = int(getattr(config, "max_tokens"))
    setattr(config, "max_tokens", min(old_max_tokens, int(max_tokens)))
    try:
        return generate_text(llm, prompt, system_prompt=system_prompt, json_mode=json_mode)
    finally:
        setattr(config, "max_tokens", old_max_tokens)


def call_with_supported_kwargs(func: Any, *args: Any, **kwargs: Any) -> Any:
    """只传入 callable 签名支持的关键字，避免吞掉真实 TypeError。"""
    if _accepts_any_keyword(func):
        return func(*args, **kwargs)
    supported = _supported_keyword_names(func)
    filtered = {key: value for key, value in kwargs.items() if key in supported}
    return func(*args, **filtered)


def _supported_keyword_names(func: Any) -> set[str]:
    """读取 callable 可接受的关键字参数名；无法读取时保守返回空集合。"""
    try:
        signature = inspect.signature(func)
    except (TypeError, ValueError):
        return set()
    return {
        name
        for name, parameter in signature.parameters.items()
        if parameter.kind in {inspect.Parameter.POSITIONAL_OR_KEYWORD, inspect.Parameter.KEYWORD_ONLY}
    }


def _accepts_any_keyword(func: Any) -> bool:
    """判断 callable 是否接受 **kwargs。"""
    try:
        signature = inspect.signature(func)
    except (TypeError, ValueError):
        return False
    return any(parameter.kind == inspect.Parameter.VAR_KEYWORD for parameter in signature.parameters.values())
