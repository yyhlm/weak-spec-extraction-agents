"""Single-shot goal clarification + contract-safe dual-goal compilation.

Minimal two-layer pipeline:

    LLM prompt → hard gate → assemble

The LLM outputs only 3 fields.  No intent_ir, no execution_spec, no self_check.
No ensemble selection, no PCFG, no scoring, no retry. Parse/gate failure returns
None so the caller falls back to the raw goal.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from .assets import generate_text
from .intent_interpreter import _write_json
from .json_utils import extract_json_object
from .logging_utils import print_event

# ---------------------------------------------------------------------------
# config
# ---------------------------------------------------------------------------

_MIN_GOAL_CHARS = 20
_MAX_GOAL_CHARS = 3000


# ---------------------------------------------------------------------------
# public entry point
# ---------------------------------------------------------------------------


def run_intent_compiler(
    raw_goal: str,
    llm: Any,
    output_dir: Path,
    output_language: str = "auto",
    pdf_filename_hints: dict[str, Any] | None = None,
) -> dict[str, Any] | None:
    """Compile a raw user goal into a clean dual-goal intent.

    Returns an intent dict with ``schema_design_goal`` / ``extraction_execution_goal``
    consumed by the downstream pipeline, or ``None`` on parse/gate failure (the
    caller then falls back to the raw goal).
    """
    stage_dir = output_dir / "intent_interpreter"
    stage_dir.mkdir(parents=True, exist_ok=True)
    audit_dir = output_dir / "intent_compiler"
    audit_dir.mkdir(parents=True, exist_ok=True)

    # --- L1: LLM call ---
    raw = _call_llm(raw_goal, llm, output_language, pdf_filename_hints)
    parsed = _parse_compiler_output(raw)

    if parsed is None:
        _write_audit(audit_dir, raw_goal, parse_ok=False, gate_ok=False, fallback_reason="compiler_parse_failed")
        print_event(
            "Intent compiler: LLM output unparseable; falling back to raw goal.",
            level="WARNING", module="paper_extract_agent.intent_compiler",
        )
        return None

    # --- L2: hard gate ---
    ok, issues, warnings = _hard_gate_intent(parsed, raw_goal)

    if not ok:
        _write_audit(audit_dir, raw_goal, parse_ok=True, gate_ok=False, fallback_reason="hard_gate_rejected",
                     issues=issues, warnings=warnings, compiler_output=parsed)
        print_event(
            f"Intent compiler: hard gate rejected; falling back to raw goal. "
            f"Issues: {'; '.join(issues)}",
            level="WARNING", module="paper_extract_agent.intent_compiler",
        )
        return None

    # --- L3: assemble ---
    # gate guarantees schema_design_goal / extraction_execution_goal are non-empty.
    schema_goal = parsed["schema_design_goal"]
    execution_goal = parsed["extraction_execution_goal"]

    intent_data = {
        "raw_goal": raw_goal,
        "schema_design_goal": schema_goal,
        "extraction_execution_goal": execution_goal,
    }

    # --- audit ---
    _write_audit(audit_dir, raw_goal, parse_ok=True, gate_ok=True, fallback_reason=None,
                 issues=issues, warnings=warnings, compiler_output=parsed, selected_source="intent_compiler")
    _write_json(stage_dir / "intent.json", intent_data)

    print_event(
        f"Intent compiler: schema_goal ({len(schema_goal)} chars), "
        f"execution_goal ({len(execution_goal)} chars)",
        module="paper_extract_agent.intent_compiler",
    )
    return intent_data


def recompile_intent_goal(
    *,
    raw_goal: str,
    field: str,
    current_value: str,
    feedback: str,
    llm: Any,
    output_language: str = "auto",
    pdf_filename_hints: dict[str, Any] | None = None,
) -> str | None:
    """Recompile a single goal field using downstream judge feedback.

    Used inside TextGrad loops: when an iteration scores below threshold, the
    judge feedback is fed back here to revise just that field. Returns the new
    field value, or None on parse/gate failure (caller keeps the old value).
    """
    if field not in ("schema_design_goal", "extraction_execution_goal"):
        return None

    prompt = _build_recompile_prompt(
        raw_goal=raw_goal,
        field=field,
        current_value=current_value,
        feedback=feedback,
        output_language=output_language,
        pdf_filename_hints=pdf_filename_hints,
    )
    raw = generate_text(
        llm,
        prompt,
        system_prompt=(
            "You are an intent compiler for a scientific paper extraction pipeline. "
            "Return only valid JSON."
        ),
        json_mode=True,
    )
    parsed = extract_json_object(raw)
    if not isinstance(parsed, dict):
        return None
    new_value = str(parsed.get(field) or "").strip()
    if not new_value:
        return None

    ok, issues, _ = _hard_gate_intent({field: new_value}, raw_goal, only_field=field)
    if not ok:
        print_event(
            f"Intent recompile: gate rejected new {field}. Issues: {'; '.join(issues)}",
            level="WARNING", module="paper_extract_agent.intent_compiler",
        )
        return None
    return new_value


# ---------------------------------------------------------------------------
# LLM call
# ---------------------------------------------------------------------------


def _call_llm(
    raw_goal: str,
    llm: Any,
    output_language: str,
    pdf_filename_hints: dict[str, Any] | None,
) -> dict[str, Any]:
    prompt = _build_prompt(raw_goal, output_language, pdf_filename_hints)
    raw = generate_text(
        llm,
        prompt,
        system_prompt=(
            "You are an intent compiler for a scientific paper extraction pipeline. "
            "Return only valid JSON."
        ),
        json_mode=True,
    )
    parsed = extract_json_object(raw)
    return parsed if isinstance(parsed, dict) else {}


def _build_prompt(
    raw_goal: str,
    output_language: str,
    pdf_filename_hints: dict[str, Any] | None,
) -> str:
    language = str(output_language or "auto").strip().lower()
    lang_inst = ""
    if language == "english":
        lang_inst = "Language: write both goals in English, even if the raw goal is Chinese.\n"

    filename_block = ""
    if pdf_filename_hints:
        hint = json.dumps(pdf_filename_hints, ensure_ascii=False, indent=2)
        filename_block = f"Document filename hints (weak context, not document content):\n{hint}\n"

    return (
        "Goal: " + raw_goal + "\n\n"
        + filename_block
        + lang_inst
        + "Return only:\n"
        '{"schema_design_goal": "...", "extraction_execution_goal": "..."}\n\n'
        "- schema_design_goal: what the schema should represent; do not include extraction instructions.\n"
        "- extraction_execution_goal: how to extract with the schema; do not redesign the schema.\n"
        "- Conservatively expand short goals without inventing unsupported domain requirements."
    )


def _build_recompile_prompt(
    *,
    raw_goal: str,
    field: str,
    current_value: str,
    feedback: str,
    output_language: str,
    pdf_filename_hints: dict[str, Any] | None,
) -> str:
    """Build a recompile prompt for one field, reusing the minimal style."""
    language = str(output_language or "auto").strip().lower()
    lang_inst = ""
    if language == "english":
        lang_inst = "Language: write the goal in English, even if the raw goal is Chinese.\n"

    return (
        "Goal: " + raw_goal + "\n\n"
        + lang_inst
        + f"Current {field}:\n{current_value}\n\n"
        + f"Previous attempt for {field} scored below 5.5. Failure feedback:\n{feedback}\n\n"
        + f"Revise {field} to address the feedback; keep the other goal's responsibility intact.\n\n"
        + "Full pipeline context: schema_design_goal drives schema formation; "
        "extraction_execution_goal drives extraction. Do not mix stage responsibilities.\n\n"
        + "Return JSON only:\n"
        + '{"' + field + '": "..."}'
    )


# ---------------------------------------------------------------------------
# parse
# ---------------------------------------------------------------------------


def _parse_compiler_output(raw: dict[str, Any]) -> dict[str, str] | None:
    """Extract the 2 required string fields.  Returns None if unparseable."""
    if not isinstance(raw, dict):
        return None
    schema = str(raw.get("schema_design_goal") or "").strip()
    execution = str(raw.get("extraction_execution_goal") or "").strip()

    if not schema and not execution:
        return None

    return {
        "schema_design_goal": schema,
        "extraction_execution_goal": execution,
    }


# ---------------------------------------------------------------------------
# hard gate (contract only, no scoring)
# ---------------------------------------------------------------------------


def _hard_gate_intent(
    parsed: dict[str, str], raw_goal: str,
    only_field: str | None = None,
) -> tuple[bool, list[str], list[str]]:
    """Contract checks. If only_field is set, check only that field
    (used by recompile_intent_goal which rewrites one field at a time)."""
    issues: list[str] = []
    warnings: list[str] = []

    if only_field is not None:
        fields = [(only_field, parsed.get(only_field) or "")]
    else:
        fields = [
            ("schema_design_goal", parsed.get("schema_design_goal") or ""),
            ("extraction_execution_goal", parsed.get("extraction_execution_goal") or ""),
        ]

    for label, value in fields:
        if not value:
            issues.append(f"{label} is empty")
        elif len(value) < _MIN_GOAL_CHARS:
            issues.append(f"{label} too short ({len(value)} < {_MIN_GOAL_CHARS})")
        elif len(value) > _MAX_GOAL_CHARS:
            issues.append(f"{label} too long ({len(value)} > {_MAX_GOAL_CHARS})")

    return len(issues) == 0, issues, warnings


# ---------------------------------------------------------------------------
# audit
# ---------------------------------------------------------------------------


def _write_audit(
    audit_dir: Path,
    raw_goal: str,
    *,
    parse_ok: bool,
    gate_ok: bool,
    fallback_reason: str | None,
    issues: list[str] | None = None,
    warnings: list[str] | None = None,
    compiler_output: dict[str, str] | None = None,
    selected_source: str = "legacy_intent_interpreter",
) -> None:
    audit: dict[str, Any] = {
        "mode": "single_intent_compiler",
        "raw_goal": raw_goal,
        "compiler_parse_ok": parse_ok,
        "compiler_gate_ok": gate_ok,
        "fallback_used": fallback_reason is not None,
        "fallback_reason": fallback_reason,
        "selected_source": selected_source,
    }
    if issues is not None or warnings is not None:
        audit["hard_gate"] = {"ok": gate_ok, "issues": issues or [], "warnings": warnings or []}
    if compiler_output is not None:
        audit["compiler_output"] = compiler_output
    _write_json(audit_dir / "audit.json", audit)
