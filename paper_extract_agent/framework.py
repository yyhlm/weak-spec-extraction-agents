"""framework.json 的解析与后处理工具。"""

from __future__ import annotations

from typing import Any

from .json_utils import extract_json_object


def parse_framework_output(goal: str, raw: str) -> dict[str, Any]:
    """把一次 LLM framework 回复解析成稳定的 framework dict。"""
    parsed = extract_json_object(raw)
    if not parsed:
        raise ValueError("LLM response does not contain a valid framework JSON object")

    framework = _normalize_framework(parsed)
    if not framework["key_elements"]:
        raise ValueError("Framework JSON has no usable key_elements")
    framework["raw_framework_text"] = raw
    framework["user_domain_description"] = goal
    return framework


def format_key_elements_description(framework: dict[str, Any]) -> str:
    """把 framework 的 key_elements 转成后续 prompt 可读文本。"""
    lines: list[str] = []
    for idx, elem in enumerate(framework.get("key_elements", []), 1):
        lines.append(f"{idx}) {elem.get('name', '')}")
        if elem.get("description"):
            lines.append(f"   {elem['description']}")
        for sub in elem.get("sub_fields", []) or []:
            _append_sub_field(lines, sub, indent="   - ")
        lines.append("")
    return "\n".join(lines).rstrip() + "\n"


def _append_sub_field(lines: list[str], field: dict[str, Any], indent: str) -> None:
    """递归追加一个子字段及其嵌套子字段。"""
    name = field.get("name", "")
    desc = field.get("description", "")
    lines.append(f"{indent}{name}: {desc}".rstrip())
    for child in field.get("sub_fields", []) or []:
        _append_sub_field(lines, child, indent="     - ")


def _normalize_framework(data: dict[str, Any]) -> dict[str, Any]:
    """只保留后续流程需要的 framework 顶层键。"""
    if not data.get("domain_name") and not data.get("key_elements"):
        converted = _schema_like_to_framework(data)
        if converted is not None:
            data = converted
    domain_name = str(data.get("domain_name") or "").strip()
    role_description = str(data.get("role_description") or "").strip()
    if not domain_name:
        raise ValueError("Framework JSON is missing domain_name")
    if not role_description:
        raise ValueError("Framework JSON is missing role_description")
    key_elements = [
        _normalize_element(elem)
        for elem in data.get("key_elements", [])
        if isinstance(elem, dict)
    ]
    return {
        "domain_name": domain_name,
        "role_description": role_description,
        "key_elements": _flatten_grouping_wrappers(key_elements),
    }


_GROUPING_WRAPPER_NAMES = {
    "core_elements",
    "optional_extensions",
    "mandatory_elements",
    "required_elements",
    "optional_elements",
    "core_information",
    "optional_information",
    "essential_elements",
    "supplementary_elements",
}


def _flatten_grouping_wrappers(elements: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """把“必选/可选”等元分类包装层展开成真正的领域 section。

    LLM 偶尔会把顶层 key_elements 组织成 core_elements / optional_extensions。
    这种 JSON 合法，但会污染后续 schema 的 section 粒度，导致不同实验不可比。
    如果检测到这类包装层，就把其 sub_fields 提升为顶层 key_elements。
    """
    if not any(elem.get("name") in _GROUPING_WRAPPER_NAMES for elem in elements):
        return elements

    flattened: list[dict[str, Any]] = []
    for elem in elements:
        if elem.get("name") in _GROUPING_WRAPPER_NAMES and elem.get("sub_fields"):
            flattened.extend(elem["sub_fields"])
        else:
            flattened.append(elem)
    return flattened


def _schema_like_to_framework(data: dict[str, Any]) -> dict[str, Any] | None:
    """把模型误返回的 JSON-Schema-like 草稿转成 framework。

    TextGrad 优化后的 plan_prompt 偶尔会让模型直接返回 `definitions` 或
    `properties`。这些内容仍然包含可用的领域要素，因此这里做结构转换，
    而不是让整组长时间实验因为顶层键名不同直接中断。
    """
    source = data.get("definitions")
    if not isinstance(source, dict):
        source = data.get("properties")
    if not isinstance(source, dict):
        source = data.get("framework")
    if not isinstance(source, dict) or not source:
        return None

    title = str(data.get("title") or data.get("$id") or "extraction_framework").strip()
    description = str(
        data.get("description")
        or "Framework converted from a schema-like model response."
    ).strip()
    key_elements = []
    for name, spec in source.items():
        if not isinstance(spec, dict):
            spec = {"description": str(spec)}
        key_elements.append(
            {
                "name": name,
                "description": str(spec.get("description") or spec.get("title") or ""),
                "sub_fields": _schema_properties_to_sub_fields(
                    spec.get("properties", {}) or _schema_like_inline_fields(spec)
                ),
            }
        )
    return {
        "domain_name": title,
        "role_description": description,
        "key_elements": key_elements,
    }


def _schema_properties_to_sub_fields(properties: Any) -> list[dict[str, Any]]:
    """把 JSON Schema properties 转成 framework sub_fields。"""
    if not isinstance(properties, dict):
        return []
    fields: list[dict[str, Any]] = []
    for name, spec in properties.items():
        if not isinstance(spec, dict):
            spec = {"description": str(spec)}
        fields.append(
            {
                "name": name,
                "description": str(spec.get("description") or spec.get("title") or spec.get("type") or ""),
                "sub_fields": _schema_properties_to_sub_fields(spec.get("properties", {})),
            }
        )
    return fields


def _schema_like_inline_fields(spec: dict[str, Any]) -> dict[str, Any]:
    """提取 `framework: {Section: {field: {type: ...}}}` 这类内联字段。"""
    reserved = {"type", "description", "title", "required", "enum", "items", "additionalProperties"}
    return {key: value for key, value in spec.items() if key not in reserved}


def _normalize_element(elem: dict[str, Any]) -> dict[str, Any]:
    """递归规范化一个 key element 或 sub_field。"""
    # 不同模型很容易把约定的 `name/sub_fields` 写成语义相近的
    # `category_name/sub_elements`、`field_name/fields` 等。这里做轻量
    # 兼容，避免因为同义键名导致整轮优化中断。
    name = str(
        elem.get("name")
        or elem.get("category_name")
        or elem.get("field_name")
        or elem.get("key")
        or elem.get("title")
        or ""
    ).strip()
    if not name:
        raise ValueError("Framework element is missing name")
    sub_fields = (
        elem.get("sub_fields")
        or elem.get("sub_elements")
        or elem.get("fields")
        or elem.get("children")
        or elem.get("properties")
        or []
    )
    return {
        "name": _snake_like(name),
        "description": str(elem.get("description") or elem.get("details") or elem.get("summary") or ""),
        "sub_fields": [
            _normalize_element(_coerce_sub_field(sub))
            for sub in _iter_sub_fields(sub_fields)
        ],
    }


def _iter_sub_fields(value: Any) -> list[Any]:
    """把 list/dict 形式的子字段统一转成可遍历列表。"""
    if isinstance(value, list):
        return value
    if isinstance(value, dict):
        return [
            {"name": key, **sub} if isinstance(sub, dict) else {"name": key, "description": str(sub)}
            for key, sub in value.items()
        ]
    return []


def _coerce_sub_field(value: Any) -> dict[str, Any]:
    """把字符串子字段补成对象，便于后续统一规范化。"""
    if isinstance(value, dict):
        return value
    return {"name": str(value), "description": ""}


def _snake_like(text: str) -> str:
    """尽力把自由文本标签转换成类似 snake_case 的机器可读 id。"""
    cleaned = []
    prev_underscore = False
    for char in text.strip():
        if char.isalnum():
            cleaned.append(char.lower())
            prev_underscore = False
        elif not prev_underscore:
            cleaned.append("_")
            prev_underscore = True
    value = "".join(cleaned).strip("_")
    return value or "unnamed"
