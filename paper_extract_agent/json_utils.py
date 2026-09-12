"""LLM 回复中的 JSON 提取工具。"""

from __future__ import annotations

import json
import re
from typing import Any


def strip_code_fences(text: str) -> str:
    """去掉 LLM 回复最外层的 markdown 代码块标记。"""
    text = text.strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*", "", text, flags=re.IGNORECASE)
        text = re.sub(r"\s*```$", "", text)
    return text.strip()


def extract_json_object(text: str) -> dict[str, Any] | None:
    """从文本中提取 JSON object；失败时返回 None。"""
    cleaned = strip_code_fences(text)
    try:
        value = json.loads(cleaned)
        return value if isinstance(value, dict) else None
    except json.JSONDecodeError:
        pass

    for candidate in _iter_json_object_candidates(cleaned):
        try:
            value = json.loads(candidate)
            if isinstance(value, dict):
                return value
        except json.JSONDecodeError:
            continue
    return None


def extract_json_value(text: str) -> Any | None:
    """从文本中提取任意 JSON 值；用于 schema 这类可能返回 list 的场景。"""
    cleaned = strip_code_fences(text)
    try:
        return json.loads(cleaned)
    except json.JSONDecodeError:
        pass

    for candidate in _iter_json_value_candidates(cleaned):
        try:
            return json.loads(candidate)
        except json.JSONDecodeError:
            continue
    return None


def _iter_json_object_candidates(text: str) -> list[str]:
    """按出现顺序切出完整 JSON object，避免多个对象时被 rfind 粘在一起。"""
    return [
        candidate
        for candidate in _iter_json_value_candidates(text)
        if candidate.lstrip().startswith("{")
    ]


def _iter_json_value_candidates(text: str) -> list[str]:
    """按出现顺序切出完整 JSON object/array，正确跳过字符串里的括号。"""
    candidates: list[str] = []
    start: int | None = None
    stack: list[str] = []
    in_string = False
    escaped = False
    for index, char in enumerate(text):
        if in_string:
            if escaped:
                escaped = False
            elif char == "\\":
                escaped = True
            elif char == '"':
                in_string = False
            continue
        if char == '"':
            in_string = True
            continue
        if char in "{[":
            if not stack:
                start = index
            stack.append("}" if char == "{" else "]")
            continue
        if char in "}]":
            if not stack:
                continue
            if char != stack[-1]:
                stack = []
                start = None
                continue
            stack.pop()
            if not stack and start is not None:
                candidates.append(text[start : index + 1])
                start = None
    return candidates


def _coerce_score(value: Any) -> float:
    """把 judge 常见分数字段转换成 float;失败时返回 -1.0(打分失败)。

    打分失败返回 -1.0,让 ``_select_best_step`` 能区分"打了 0 分"和"压根没打分"。
    """
    if isinstance(value, bool):
        return -1.0
    if isinstance(value, (int, float)):
        return float(value)
    if isinstance(value, str):
        try:
            return float(value.strip())
        except ValueError:
            return -1.0
    return -1.0


def _parse_score(feedback: str) -> float:
    """从 judge feedback 中解析 0-10 分;无法解析时返回 -1.0 表示打分失败。

    注意 0.0 是合法分数,因此不能用 ``or`` 链式 fallback(那会把 0 当 falsy 跳过)。
    打分失败返回 -1.0,让 ``_select_best_step`` 能区分"打了 0 分"和"压根没打分"。
    """
    parsed = extract_json_object(feedback)
    if not isinstance(parsed, dict):
        return -1.0
    for key in ("score", "overall_score", "overallScore", "overall score", "rating"):
        if key in parsed:
            return _coerce_score(parsed[key])
    return -1.0


def _aggregate_batch_scores(scores: list[float]) -> float:
    """Lower-half mean: mean of the lower half of valid scores.

    Prevents high-scoring documents from masking documents that collapsed,
    so TextGrad cannot trade a hard document for a higher average. With too
    few valid scores to halve, falls back to the plain mean.

    ``half`` uses ``ceil(N/2)`` so the score aggregation matches the
    ``_lower_half_doc_indices`` gradient-gating rule exactly (see the batch
    gradient gating design).
    """
    valid = sorted(s for s in scores if s >= 0)
    if not valid:
        return -1.0
    half = (len(valid) + 1) // 2
    if half == 0:
        return sum(valid) / len(valid)
    return sum(valid[:half]) / half


def _lower_half_doc_indices(scores: list[float]) -> list[int]:
    """Return indices of the lower half of valid scores, ascending.

    Lower half = the ``ceil(N/2)`` lowest-scoring valid documents (stable
    sort keeps ties in original order). Invalid scores (< 0) are excluded
    from the count and never selected. When no valid score exists, returns
    an empty list (caller falls back to all documents).
    """
    valid = [(score, idx) for idx, score in enumerate(scores) if score >= 0]
    if not valid:
        return []
    valid.sort(key=lambda pair: (pair[0], pair[1]))
    half = (len(valid) + 1) // 2
    return [idx for _, idx in valid[:half]]
