"""framework 到 schema 的转换与校验工具。

旧流程里 plan 阶段产物 `framework.json` 会进入 schema evolution。这里先提供
一个确定性的初始转换：每个顶层 key element 变成 schema section，每个
sub_field 递归变成 section 内的 property。
"""

from __future__ import annotations

from typing import Any

from .logging_utils import print_event


def framework_to_initial_schema(framework: dict[str, Any]) -> dict[str, Any]:
    """把 `framework.json` 转换成初始抽取 schema。

    Forbidden section names (``_FORBIDDEN_SECTION_NAMES``) are silently dropped
    with a warning — they should never be in the framework, but if prompt drift
    produces one, filtering is safer than crashing the pipeline.
    """
    schema: dict[str, Any] = {}
    dropped: list[str] = []
    for element in framework.get("key_elements", []):
        name = str(element.get("name", "")).strip()
        if not name:
            continue
        if name.lower() in _FORBIDDEN_SECTION_NAMES:
            dropped.append(name)
            continue
        schema[name] = {
            "type": "object",
            "required": True,
            "description": str(element.get("description", "")).strip(),
            "introduced_in_round": 0,
            "properties": _fields_to_properties(element.get("sub_fields", [])),
        }
    if dropped:
        print_event(
            f"framework_to_initial_schema: dropped forbidden section(s): {dropped}. "
            "These should not appear as framework key_elements; check plan_prompt for drift.",
            level="WARNING",
            module="paper_extract_agent.schema",
        )
    # Soft breadth guard: each key_element becomes a top-level section, so an
    # over-broad framework (intent produced too many categories) bloats the
    # schema. Warn (do not fail — broad coverage is a design goal) so the
    # operator notices and can tune intent prompts.
    if len(schema) > 12:
        print_event(
            f"framework_to_initial_schema: {len(schema)} top-level sections "
            f"(>12 is broad; consider merging related key_elements in intent). "
            f"sections={list(schema.keys())}",
            level="WARNING",
            module="paper_extract_agent.schema",
        )
    validate_schema(schema)
    return schema


def normalize_schema(schema: dict[str, Any] | list[Any]) -> dict[str, Any]:
    """把 LLM 生成的 schema 归一化为内部 section-wise schema。"""
    if isinstance(schema, list):
        section_map = _sections_list_to_map(schema)
        if not section_map:
            raise ValueError("schema list must contain section objects with name")
        return normalize_schema(section_map)
    if not isinstance(schema, dict):
        raise ValueError("schema must be a non-empty object")

    # 模型经常返回标准 JSON Schema Draft-07 风格:把 section 写成 $ref,
    # 真正定义放在 definitions/$defs 下。直接归一化会把 {"$ref": "..."} 当成
    # 没有 properties 的空 section。这里先把所有 $ref 内联展开。
    schema = _inline_ref_definitions(schema)

    # The plan_evo rich-schema contract stores actual extraction sections under
    # ``section_schema`` and keeps entity/evidence/normalization policies as
    # sibling metadata. Never fall through to the loose-map path here: doing
    # so silently turns those metadata objects into the extraction schema and
    # discards every domain section.
    if "section_schema" in schema:
        return _normalize_rich_section_schema(schema["section_schema"])

    # Draft-07 顶层经常是 {"type":"object","properties":{...},"required":[...],
    # "$schema":"...","title":"...","definitions":{...}}。把顶层 properties 当
    # 真正的 section map,required 用于标记 section 是否必填。
    if _looks_like_draft_root(schema):
        required_sections = _required_names(schema.get("required"))
        properties = schema.get("properties") or {}
        normalized = {
            str(section): _normalize_section_spec(
                spec,
                section_required=str(section) in required_sections,
            )
            for section, spec in properties.items()
            if str(section).strip()
        }
        validate_schema(normalized)
        return normalized

    unwrapped = _unwrap_schema_filename_key(schema)
    if unwrapped is not schema:
        return normalize_schema(unwrapped)

    contained = _unwrap_schema_container(schema)
    if contained is not schema:
        return normalize_schema(contained)

    # 有些模型会返回标准 JSON Schema：
    # {"type":"object","properties":{"section": {...}}}
    # 但后续 extract/review 流程按顶层 section 逐个抽取，因此这里把 properties
    # 展开成内部 schema section map。已经是内部格式的 schema 会原样校验返回。
    properties = schema.get("properties")
    if isinstance(properties, dict):
        if properties and not _looks_like_internal_schema(schema) and _has_section_like_entry(properties):
            required_sections = _required_names(schema.get("required"))
            normalized = {
                str(section): _normalize_section_spec(
                    spec,
                    section_required=str(section) in required_sections,
                )
                for section, spec in properties.items()
                if str(section).strip()
            }
            validate_schema(normalized)
            return normalized

    normalized = _normalize_internal_schema_map(schema)
    validate_schema(normalized)
    return normalized


def _looks_like_draft_root(schema: dict[str, Any]) -> bool:
    """判断 schema 是否是 JSON Schema Draft-07 的顶层 ``{type:object, properties:{...}}``。

    内部 schema 不会带 ``type`` / ``$schema`` 这些顶层 metadata,真正的 section
    是顶层的 key,而不是 ``properties`` 下面的 key。出现以下任一信号就当 Draft 处理:
    顶层显式声明 ``type=object`` 且有非空 ``properties``,或者携带 ``$schema``、
    ``$defs``/``definitions`` 这类 Draft-only 元数据。
    """
    properties = schema.get("properties")
    if not isinstance(properties, dict) or not properties:
        return False
    if str(schema.get("type", "")).strip().lower() == "object":
        return True
    return any(key in schema for key in ("$schema", "$id", "definitions", "$defs"))


def _inline_ref_definitions(schema: dict[str, Any], max_depth: int = 8) -> dict[str, Any]:
    """递归把 schema 内所有 $ref 替换成 definitions/$defs 里对应的真实定义。

    仅支持本地引用形如 ``#/definitions/Foo`` 与 ``#/$defs/Foo``;外部引用保持原样,
    最终会在 normalize 阶段被忽略或报错。带循环引用时按 ``max_depth`` 截断,
    防止无限展开。
    """
    if not isinstance(schema, dict):
        return schema
    defs = {}
    for container_key in ("definitions", "$defs"):
        container = schema.get(container_key)
        if isinstance(container, dict):
            defs.update({str(name): spec for name, spec in container.items() if isinstance(spec, dict)})
    if not defs:
        return schema

    def resolve(node: Any, depth: int) -> Any:
        if depth <= 0:
            return node
        if isinstance(node, dict):
            ref = node.get("$ref")
            if isinstance(ref, str):
                target = _lookup_ref(ref, defs)
                if target is not None:
                    merged = {key: value for key, value in node.items() if key != "$ref"}
                    expanded = resolve(target, depth - 1)
                    if isinstance(expanded, dict):
                        for key, value in expanded.items():
                            merged.setdefault(key, value)
                        return merged
                    return expanded
            return {key: resolve(value, depth - 1) for key, value in node.items()}
        if isinstance(node, list):
            return [resolve(item, depth - 1) for item in node]
        return node

    inlined = resolve(schema, max_depth)
    if not isinstance(inlined, dict):
        return schema
    # 已展开,definitions 本身就不再需要保留;normalize 后续也会忽略它们,
    # 这里清理一下避免占用 prompt token 或被误解析为顶层 section。
    for container_key in ("definitions", "$defs"):
        inlined.pop(container_key, None)
    return inlined


def _lookup_ref(ref: str, defs: dict[str, Any]) -> dict[str, Any] | None:
    """解析 ``#/definitions/Foo`` 或 ``#/$defs/Foo`` 形式的本地引用。"""
    if not ref.startswith("#/"):
        return None
    parts = ref.lstrip("#/").split("/")
    if len(parts) != 2 or parts[0] not in {"definitions", "$defs"}:
        return None
    target = defs.get(parts[1])
    return target if isinstance(target, dict) else None


def _unwrap_schema_filename_key(schema: dict[str, Any]) -> dict[str, Any]:
    """去掉模型偶尔生成的 `schema_final.json` / `schema.final.json` 外层包装。"""
    if len(schema) != 1:
        return schema
    key, value = next(iter(schema.items()))
    if not isinstance(value, dict):
        return schema
    normalized_key = str(key).strip().lower().replace("-", "_")
    wrapper_keys = {
        "schema",
        "final_schema",
        "schema_final",
        "schema_final_json",
        "schema_final.json",
        "schema.final.json",
        "schema.json",
    }
    if normalized_key in wrapper_keys or normalized_key.endswith(".json"):
        return value
    return schema


def _unwrap_schema_container(schema: dict[str, Any]) -> dict[str, Any]:
    """解开模型常见的 sections/schema 容器，同时忽略同级 metadata。"""
    for key in ("sections", "schema", "schema_sections", "key_sections", "entities"):
        value = schema.get(key)
        if isinstance(value, dict) and (
            _has_section_like_entry(value)
            or any(container in value for container in ("sections", "schema_sections", "key_sections", "entities"))
        ):
            return value
        if isinstance(value, list):
            section_map = _sections_list_to_map(value)
            if section_map:
                return section_map
    return schema


def _normalize_rich_section_schema(section_schema: Any) -> dict[str, Any]:
    """Normalize the rich plan_evo ``section_schema`` container fail-closed."""
    if isinstance(section_schema, list):
        section_map = _sections_list_to_map(section_schema)
    elif isinstance(section_schema, dict):
        section_map = section_schema
    else:
        raise ValueError("rich schema section_schema must be a section object or list")

    if not section_map:
        raise ValueError("rich schema section_schema must contain at least one named section")
    if not any(
        _is_section_like_spec(spec) or _is_loose_section_field_map(spec)
        for spec in section_map.values()
    ):
        raise ValueError("rich schema section_schema contains no usable extraction sections")

    normalized = _normalize_internal_schema_map(section_map)
    if not normalized:
        raise ValueError("rich schema section_schema collapsed during normalization")
    validate_schema(normalized)
    return normalized


def _normalize_internal_schema_map(schema: dict[str, Any]) -> dict[str, Any]:
    """把接近内部格式的 schema map 清理成严格 section-wise schema。"""
    without_metadata = {
        str(section): spec
        for section, spec in schema.items()
        if str(section).strip() and not _is_schema_metadata_key(str(section))
    }
    normalized = {
        section: _normalize_section_spec(spec)
        for section, spec in without_metadata.items()
        if _is_section_like_spec(spec)
    }
    if normalized:
        return normalized
    loose_sections = {
        section: _normalize_loose_section_fields(spec)
        for section, spec in without_metadata.items()
        if _is_loose_section_field_map(spec)
    }
    if loose_sections:
        return loose_sections
    return schema


def _has_section_like_entry(schema: dict[str, Any]) -> bool:
    """判断对象里是否至少包含一个像 schema section 的条目。"""
    return any(_is_section_like_spec(spec) for spec in schema.values())


def _is_section_like_spec(spec: Any) -> bool:
    """判断某个顶层值是否像可抽取 section，而不是 metadata。"""
    return isinstance(spec, dict) and (
        isinstance(spec.get("properties"), (dict, list))
        or isinstance(spec.get("fields"), (dict, list))
        or isinstance(spec.get("sub_fields"), (list, dict))
        or isinstance(spec.get("attributes"), (dict, list))
    )


def _is_loose_section_field_map(spec: Any) -> bool:
    """判断 section 是否是 `{field: {description: ...}}` 这种松散字段映射。"""
    if not isinstance(spec, dict) or not spec:
        return False
    if any(key in spec for key in ("type", "properties", "fields", "sub_fields", "attributes")):
        return False
    return any(isinstance(value, dict) for value in spec.values())


def _normalize_loose_section_fields(spec: dict[str, Any]) -> dict[str, Any]:
    """把松散 section 字段映射转成内部 section spec。"""
    return {
        "type": "object",
        "required": False,
        "description": str(spec.get("description", "")).strip() if isinstance(spec.get("description"), str) else "",
        "properties": {
            str(name).strip(): _normalize_field_spec(value)
            for name, value in spec.items()
            if str(name).strip() and name not in {"description", "example", "examples"}
        },
    }


def _is_schema_metadata_key(key: str) -> bool:
    """识别 LLM 常塞进 schema 顶层的非抽取 metadata key。"""
    raw = key.strip()
    # $ 开头的 key(如 $schema、$id、$defs、$comment)是 JSON Schema 元信息,统一忽略。
    if raw.startswith("$"):
        return True
    normalized = raw.lower().replace("-", "_")
    return normalized in {
        "$schema",
        "$defs",
        "definitions",
        "schema_metadata",
        "metadata",
        "framework",
        "_metadata",
        "meta",
        "version",
        "title",
        "description",
        "required",
        "type",
        "additionalproperties",
        "additional_properties",
    }


def _fields_to_properties(fields: list[dict[str, Any]] | None) -> dict[str, Any]:
    """递归把 framework 的 sub_fields 转成 schema properties。"""
    properties: dict[str, Any] = {}
    for field in fields or []:
        name = str(field.get("name", "")).strip()
        if not name:
            continue
        child_fields = field.get("sub_fields", [])
        if child_fields:
            properties[name] = {
                "type": "object",
                "required": False,
                "description": str(field.get("description", "")).strip(),
                "introduced_in_round": 0,
                "properties": _fields_to_properties(child_fields),
            }
        else:
            properties[name] = {
                "type": "string",
                "required": False,
                "description": str(field.get("description", "")).strip(),
                "introduced_in_round": 0,
            }
    return properties


def _looks_like_internal_schema(schema: dict[str, Any]) -> bool:
    """判断 schema 是否已经是 `{section: section_spec}` 的内部形状。"""
    if not schema:
        return False
    return all(isinstance(spec, dict) and "properties" in spec for spec in schema.values())


def _sections_list_to_map(sections: list[Any]) -> dict[str, Any]:
    """把 LLM 常见的 section object list 转成 `{section_name: section_spec}`。"""
    mapped: dict[str, Any] = {}
    for item in sections:
        if not isinstance(item, dict):
            continue
        name = item.get("name") or item.get("section_name") or item.get("key") or item.get("id")
        section_name = str(name or "").strip()
        if not section_name:
            continue
        spec = dict(item)
        for name_key in ("name", "section_name", "key", "id"):
            spec.pop(name_key, None)
        mapped[section_name] = spec
    return mapped


def _normalize_section_spec(spec: Any, section_required: bool | None = None) -> dict[str, Any]:
    """把标准 JSON Schema 的一个顶层 property 转成内部 section spec。"""
    if not isinstance(spec, dict):
        return {
            "type": "object",
            "required": bool(section_required),
            "description": "",
            "properties": {},
        }

    properties_source = _properties_source(spec)
    field_required_names = _required_names(spec.get("required"))
    section_type = _schema_type(
        spec.get("type"),
        default="object" if _has_properties_source(properties_source) else "string",
    )
    if section_type == "object":
        properties = _normalize_properties(properties_source, field_required_names)
    elif section_type == "array" and isinstance(spec.get("items"), dict):
        items = spec["items"]
        properties = _normalize_properties(_properties_source(items), _required_names(items.get("required")))
        if not properties:
            properties = {
                "items": {
                    "type": _schema_type(spec["items"].get("type"), default="string"),
                    "required": False,
                    "description": str(spec.get("description", "")).strip(),
                }
            }
    else:
        if _has_properties_source(properties_source):
            properties = _normalize_properties(properties_source, field_required_names)
        else:
            properties = {
                "value": {
                    "type": section_type,
                    "required": False,
                    "description": str(spec.get("description", "")).strip(),
                }
            }

    introduced = spec.get("introduced_in_round")
    if not isinstance(introduced, (int, str)):
        introduced = "unchanged"
    return {
        "type": "object",
        "required": bool(section_required) if section_required is not None else _required_bool(spec.get("required")),
        "description": str(spec.get("description", "")).strip(),
        "introduced_in_round": introduced,
        "properties": properties,
    }


def _normalize_properties(properties: Any, required_names: set[str] | None = None) -> dict[str, Any]:
    """递归规范化 section 内的 properties，保证抽取阶段能稳定遍历字段。"""
    required_names = required_names or set()
    if isinstance(properties, list):
        properties = _properties_list_to_map(properties)
    if not isinstance(properties, dict):
        return {}
    normalized: dict[str, Any] = {}
    for name, spec in properties.items():
        field_name = str(name).strip()
        if not field_name:
            continue
        normalized[field_name] = _normalize_field_spec(spec, required=field_name in required_names)
    return normalized


def _properties_list_to_map(properties: list[Any]) -> dict[str, Any]:
    """把 `[{name, type, ...}]` 形式的字段列表转成 JSON Schema properties dict。"""
    mapped: dict[str, Any] = {}
    for item in properties:
        if not isinstance(item, dict):
            continue
        name = item.get("name") or item.get("field_name") or item.get("key") or item.get("id")
        field_name = str(name or "").strip()
        if not field_name:
            continue
        spec = dict(item)
        for name_key in ("name", "field_name", "key", "id"):
            spec.pop(name_key, None)
        mapped[field_name] = spec
    return mapped


def _normalize_field_spec(spec: Any, required: bool = False) -> dict[str, Any]:
    """把一个标准 JSON Schema 字段转成内部字段 spec。"""
    if not isinstance(spec, dict):
        return {"type": "string", "required": bool(required), "description": ""}

    properties_source = _properties_source(spec)
    field_type = _schema_type(
        spec.get("type"),
        default="object" if _has_properties_source(properties_source) else "string",
    )
    introduced = spec.get("introduced_in_round")
    if not isinstance(introduced, (int, str)):
        introduced = "unchanged"
    field: dict[str, Any] = {
        "type": field_type,
        "required": bool(required) or _required_bool(spec.get("required")),
        "description": str(spec.get("description", "")).strip(),
        "introduced_in_round": introduced,
    }
    if field_type == "object" and _has_properties_source(properties_source):
        field["properties"] = _normalize_properties(properties_source, _required_names(spec.get("required")))
    elif field_type == "array" and isinstance(spec.get("items"), dict):
        items = spec["items"]
        item_properties = _normalize_properties(_properties_source(items), _required_names(items.get("required")))
        if item_properties:
            field["items"] = {"type": "object", "properties": item_properties}
        else:
            field["items"] = {"type": _schema_type(items.get("type"), default="string")}
    return field


def _properties_source(spec: dict[str, Any]) -> Any:
    """从模型常见字段名中取出属性定义。"""
    for key in ("properties", "fields", "sub_fields", "attributes"):
        value = spec.get(key)
        if isinstance(value, (dict, list)):
            return value
    return {}


def _has_properties_source(value: Any) -> bool:
    """判断属性源是否非空。"""
    return (isinstance(value, dict) and bool(value)) or (isinstance(value, list) and bool(value))


def _required_names(required: Any) -> set[str]:
    """把 JSON Schema 的 required 列表转成字段名集合。"""
    if not isinstance(required, list):
        return set()
    return {str(item).strip() for item in required if str(item).strip()}


def _required_bool(required: Any) -> bool:
    """内部 schema 用布尔 required；JSON Schema 的 required list 不当作 section required。"""
    return bool(required) if isinstance(required, bool) else False


def _schema_type(raw_type: Any, default: str = "string") -> str:
    """归一化 JSON Schema type；兼容 `['string', 'null']`。"""
    if isinstance(raw_type, list):
        for item in raw_type:
            value = str(item or "").strip().lower()
            if value and value != "null":
                return value
        return default
    value = str(raw_type or "").strip().lower()
    return value or default


# Section/field names that would make the schema encode extraction *behavior* or
# publication *metadata* instead of domain information.  The prompt already
# instructs the LLM to avoid these, but code-level enforcement is a defense-in-depth
# backstop in case the prompt is ignored or the LLM "helps" by adding metadata.
_FORBIDDEN_SECTION_NAMES: frozenset[str] = frozenset({
    "missing_value_handling",
    "evidence_and_source",
    "document_metadata",
    "title",
    "authors",
    "journal",
    "doi",
    "publication_metadata",
    "extraction_metadata",
    "confidence",
    "extraction_notes",
})

# Field-level keys that must not appear on any schema section or field spec.
# `priority` is the most common offender — it leaks TextGrad internal semantics
# into the extraction contract.
_FORBIDDEN_FIELD_KEYS: frozenset[str] = frozenset({"priority"})


def _validate_section_name(section: str) -> None:
    """Reject section names that encode extraction behavior or publication metadata."""
    normalized = str(section).strip().lower().replace(" ", "_").replace("-", "_")
    if normalized in _FORBIDDEN_SECTION_NAMES:
        raise ValueError(
            f"schema section '{section}' is forbidden: sections must be domain-information "
            f"extraction targets only, not extraction behavior or publication metadata. "
            f"Forbidden names: {sorted(_FORBIDDEN_SECTION_NAMES)}"
        )
    # Snake-case guard: section names should use snake_case for consistency.
    # Allow alphanumeric + underscore; reject spaces, hyphens, CamelCase, dots.
    raw = str(section).strip()
    if raw != raw.lower() or any(ch in raw for ch in (" ", "-", ".")):
        raise ValueError(
            f"schema section name '{section}' must be snake_case (lowercase, "
            f"underscore-separated, no spaces/hyphens/dots/CamelCase)"
        )


def _validate_field_spec(name: str, spec: dict[str, Any]) -> None:
    """Reject forbidden keys on a field spec."""
    for forbidden in _FORBIDDEN_FIELD_KEYS:
        if forbidden in spec:
            raise ValueError(
                f"field '{name}' contains forbidden key '{forbidden}': "
                f"this key must not appear in the extraction schema contract"
            )


def _validate_section_spec(section: str, spec: dict[str, Any]) -> None:
    """Validate a single section spec and its nested fields recursively."""
    for forbidden in _FORBIDDEN_FIELD_KEYS:
        if forbidden in spec:
            raise ValueError(
                f"section '{section}' contains forbidden key '{forbidden}': "
                f"this key must not appear in the extraction schema contract"
            )
    properties = spec.get("properties")
    if isinstance(properties, dict):
        for field_name, field_spec in properties.items():
            if isinstance(field_spec, dict):
                _validate_field_spec(field_name, field_spec)
                # Recurse into nested objects
                nested = field_spec.get("properties")
                if isinstance(nested, dict):
                    for nested_name, nested_spec in nested.items():
                        if isinstance(nested_spec, dict):
                            _validate_field_spec(f"{field_name}.{nested_name}", nested_spec)


def validate_schema(schema: dict[str, Any]) -> None:
    """校验 schema 是否具有后续抽取阶段需要的基本形状。

    除基本结构校验外，还执行 defense-in-depth 约束：
    - 禁止抽取行为/发表元数据类 section（如 missing_value_handling）
    - 要求 section 名称使用 snake_case
    - 禁止 priority 等 TextGrad 内部语义泄漏到 extraction contract
    """
    if not isinstance(schema, dict) or not schema:
        raise ValueError("schema must be a non-empty object")
    for section, spec in schema.items():
        _validate_section_name(section)
        if not isinstance(spec, dict):
            raise ValueError(f"schema section must be object: {section}")
        if spec.get("type") != "object":
            raise ValueError(f"schema section type must be object: {section}")
        if "properties" not in spec or not isinstance(spec["properties"], dict):
            raise ValueError(f"schema section requires properties: {section}")
        _validate_section_spec(section, spec)
