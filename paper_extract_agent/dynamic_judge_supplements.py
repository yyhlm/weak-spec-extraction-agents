"""Dynamic judge supplement memory.

Replaces the old "LLM returns the full rubric" pattern with a controlled
working-memory model:

    candidate_supplements = LLM(base_rubric + active_supplements + feedback)
    active_supplements    = program_update(candidates, active_supplements, ...)
    effective_judge_rubric = base_rubric + render(active_supplements)

The base rubric (the initial judge_rubric produced during asset generation) is
frozen for the duration of a run. Only short supplemental criteria are added,
deduplicated, refreshed, TTL-expired and capacity-pruned — all by deterministic
program logic. The LLM only *proposes* new criteria; it never rewrites the
base rubric.

This module is shared by plan_evo_optimizer and extract_review_optimizer.
"""

from __future__ import annotations

import hashlib
import json
import re
from typing import Any

# --- tunable defaults (overridable via config / call site) ---

DEFAULT_MAX_ACTIVE_SUPPLEMENTS = 8
DEFAULT_TTL_STEPS = 3
DEFAULT_MAX_NEW_PER_STEP = 2
DEFAULT_MAX_CRITERION_CHARS = 320
DEFAULT_DEDUP_THRESHOLD = 0.55
DEFAULT_AMBIGUOUS_LOWER = 0.30

_STOPWORDS = frozenset(
    {
        "the", "a", "an", "of", "to", "and", "or", "that", "whose", "with",
        "for", "in", "on", "is", "are", "be", "as", "at", "by", "this",
        "it", "its", "if", "not", "do", "does", "should", "shall", "when",
        "then", "than", "from", "into", "any", "all", "each", "such",
    }
)


def count_rubric_dimensions(rubric_text: str) -> int:
    """Estimate the number of scoring dimensions in a judge rubric text.

    Attempts, in order:
    1. Parse as JSON → count ``dimensions`` array length.
    1b. If JSON parsing fails (e.g. extra text appended by normalizer), isolate
        the JSON object and retry.
    2. Count numbered lines matching ``N.`` or ``N)`` patterns (heuristic).
    3. Count ``dimension:`` / ``criterion:`` / ``rubric:`` section headers.
    4. Return 0 if no reliable count can be determined.
    """
    text = (rubric_text or "").strip()
    if not text:
        return 0

    # Strip any non-JSON prefix (e.g. "Evaluation context:\n- Goal: ...\n") before
    # the first { or [ so strategy-1 JSON parsing works.
    json_start = text.find("{")
    array_start = text.find("[")
    if json_start >= 0 and (array_start < 0 or json_start < array_start):
        text = text[json_start:]
    elif array_start >= 0:
        text = text[array_start:]

    def _try_json(s: str) -> int | None:
        """Return dimension count if s is valid JSON with a scoring-dimensions array, else None."""
        try:
            parsed = json.loads(s)
            if isinstance(parsed, dict):
                for key in ("dimensions", "angles", "criteria"):
                    dims = parsed.get(key)
                    if isinstance(dims, list):
                        return len(dims)
            elif isinstance(parsed, list):
                return len(parsed)
        except (json.JSONDecodeError, ValueError):
            pass
        return None

    # --- strategy 1: direct JSON parse ---
    n = _try_json(text)
    if n is not None:
        return n

    # --- strategy 1b: strip trailing non-JSON content and retry ---
    # _normalize_plan_evo_judge_rubric appends PROJECT SCHEMA CONTRACT text after
    # the JSON rubric, making json.loads fail. Find the outermost closing brace.
    brace_end = text.rfind("}")
    if brace_end > 0:
        n = _try_json(text[: brace_end + 1])
        if n is not None:
            return n
    array_end = text.rfind("]")
    if array_end > 0 and (n is None or n == 0):
        n = _try_json(text[: array_end + 1])
        if n is not None:
            return n

    # --- strategy 2: numbered patterns like "1. ", "(1) ", "1) " ---
    # Look at the first N lines for numbered items.
    lines = text.split("\n")
    numbered = 0
    for line in lines:
        stripped = line.strip()
        if re.match(r"^\d+[\.\)]", stripped) and len(stripped) > 3:
            numbered += 1
    if numbered >= 2:
        return numbered
    # --- strategy 3: count "dimension" / "criterion" / "rubric" section headers ---
    header_count = 0
    for line in lines:
        low = line.strip().lower()
        if low.startswith(("dimension ", "dimension:", "criterion ", "criterion:", "rubric ", "rubric:")):
            header_count += 1
    if header_count >= 2:
        return header_count
    return 0


def sha256_of(text: str) -> str:
    return hashlib.sha256((text or "").encode("utf-8")).hexdigest()


def propose_supplement_candidates(
    llm: Any,
    base_rubric: str,
    active_supplements: list[dict[str, Any]],
    judge_feedback: str,
    stage_name: str,
    *,
    max_new_per_step: int = DEFAULT_MAX_NEW_PER_STEP,
    max_criterion_chars: int = DEFAULT_MAX_CRITERION_CHARS,
    goal_context: str = "",
    workflow_context: str = "",
) -> list[dict[str, Any]]:
    """Ask the LLM to propose new supplemental criteria (JSON only).

    ``goal_context`` and ``workflow_context`` are fixed anchors shown to
    the LLM to prevent supplement drift toward local feedback.
    """
    active_summary = _render_supplements_for_proposal(active_supplements)
    _goal_block = f"Goal:\n{goal_context}\n\n" if goal_context else ""
    _workflow_block = f"Workflow role:\n{workflow_context}\n\n" if workflow_context else ""
    if stage_name == "plan_evo":
        stage_role = "plan_evo judges framework/schema artifacts for the current task."
    else:
        stage_role = "extract_review judges reviewed extraction artifacts for the current task."

    prompt = (
        "You maintain a small set of supplemental criteria for a judge.\n\n"
        "Base rubric is immutable and for context only. Do not rewrite it.\n\n"
        f"Stage: {stage_name}\n\n"
        f"Stage role:\n{stage_role}\n\n"
        f"{_goal_block}"
        f"{_workflow_block}"
        f"Base rubric:\n{base_rubric}\n\n"
        f"Active supplements:\n{active_summary}\n\n"
        f"Latest judge feedback:\n{judge_feedback}\n\n"
        f"Propose at most {max_new_per_step} concise supplemental criteria from the latest judge feedback.\n\n"
        "Return ONLY valid JSON:\n"
        "{\n"
        '  "supplements": [\n'
        "    {\n"
        '      "dimension": "optional — may be empty",\n'
        '      "criterion": "one concise supplemental evaluation criterion",\n'
        '      "rationale": "why this criterion is generalizable"\n'
        "    }\n"
        "  ]\n"
        "}\n\n"
        f"Each criterion must be at most {max_criterion_chars} characters.\n"
    )
    # Lazy import to avoid a hard cycle at module load time.
    from .assets import generate_text  # noqa: WPS433

    raw = generate_text(
        llm,
        prompt,
        system_prompt="You propose supplemental judge criteria. Return only valid JSON.",
        json_mode=True,
    )
    return _parse_supplement_candidates(raw)


def _parse_supplement_candidates(raw: str) -> list[dict[str, Any]]:
    """Best-effort parse of the LLM's JSON response into candidate dicts."""
    if not raw or not raw.strip():
        return []
    # Lazy import: extract_json_object lives in json_utils.
    from .json_utils import extract_json_object  # noqa: WPS433

    parsed = extract_json_object(raw)
    if not isinstance(parsed, dict):
        return []
    items = parsed.get("supplements")
    if not isinstance(items, list):
        return []
    candidates: list[dict[str, Any]] = []
    for item in items:
        if not isinstance(item, dict):
            continue
        criterion = str(item.get("criterion", "") or "").strip()
        if not criterion:
            continue
        candidates.append(
            {
                "dimension": str(item.get("dimension", "") or "").strip(),
                "criterion": criterion,
                "rationale": str(item.get("rationale", "") or "").strip(),
            }
        )
    return candidates


def validate_supplement_candidate(
    candidate: dict[str, Any],
    *,
    max_criterion_chars: int = DEFAULT_MAX_CRITERION_CHARS,
    stage_name: str = "plan_evo",
) -> tuple[bool, str]:
    """Mechanical supplement validator. Returns (ok, reason)."""
    criterion = candidate.get("criterion", "")
    if not criterion:
        return False, "empty criterion"
    if len(criterion) > max_criterion_chars:
        return False, f"criterion too long ({len(criterion)} > {max_criterion_chars})"

    return True, "ok"


def _merge_supplement(
    existing: dict[str, Any],
    candidate: dict[str, Any],
    llm: Any,
    step_index: int,
    *,
    max_criterion_chars: int = DEFAULT_MAX_CRITERION_CHARS,
    stage_name: str = "plan_evo",
) -> dict[str, Any]:
    """Merge a textually different candidate into an existing supplement via LLM.

    When the dedup system finds two criteria that say the same thing but are
    worded differently, consolidate them into one sharper criterion instead of
    just bumping a counter.

    Updates *existing* in-place only when the LLM merge result passes re-validation.
    Otherwise acts as a no-op (only the caller bumps trigger_count).

    Returns merge metadata dict::
        {"merge_method": str, "merge_success": bool, "merge_fail_reason": str | None}

    ``merge_method`` values:
        refresh_near_identical   — Jaccard ≥ 0.7, texts nearly identical
        none_validator_rejected — LLM merge failed re-validation (see fail_reason)
        none_parse_failed     — LLM returned unparseable JSON
        llm_merge             — successful LLM merge, criterion replaced
    """
    old_criterion = (existing.get("criterion") or "").strip()
    new_criterion = (candidate.get("criterion") or "").strip()
    if not old_criterion or not new_criterion:
        return {"merge_method": "refresh_near_identical", "merge_success": False}

    old_tokens = _token_set(old_criterion)
    new_tokens = _token_set(new_criterion)
    if not old_tokens or not new_tokens:
        return {"merge_method": "refresh_near_identical", "merge_success": False}
    union = old_tokens | new_tokens
    if not union:
        return {"merge_method": "refresh_near_identical", "merge_success": False}
    overlap = len(old_tokens & new_tokens) / len(union)
    if overlap >= 0.7:
        return {"merge_method": "refresh_near_identical", "merge_success": False}

    old_rationale = (existing.get("rationale") or "").strip()
    new_rationale = (candidate.get("rationale") or "").strip()

    from .assets import generate_text  # noqa: WPS433
    from .json_utils import extract_json_object  # noqa: WPS433

    prompt = (
        "Merge these duplicate judge criteria into one concise criterion.\n\n"
        f"A: {old_criterion}\n"
        f"Rationale A: {old_rationale}\n\n"
        f"B: {new_criterion}\n"
        f"Rationale B: {new_rationale}\n\n"
        'Return ONLY valid JSON:\n'
        '{\n'
        '  "merged_criterion": "the consolidated criterion",\n'
        '  "merged_rationale": "the consolidated rationale"\n'
        '}'
    )
    raw = generate_text(llm, prompt, system_prompt="", json_mode=True)
    if not raw or not raw.strip():
        return {"merge_method": "none_parse_failed", "merge_success": False, "merge_fail_reason": "empty_llm_response"}
    parsed = extract_json_object(raw)
    if not isinstance(parsed, dict):
        return {"merge_method": "none_parse_failed", "merge_success": False, "merge_fail_reason": "not_a_json_object"}
    merged_criterion = parsed.get("merged_criterion", "")
    merged_rationale = parsed.get("merged_rationale", "")
    if not merged_criterion:
        return {"merge_method": "none_parse_failed", "merge_success": False, "merge_fail_reason": "empty_merged_criterion"}

    # --- Re-validation: merged criterion must pass the same validator as any new candidate ---
    ok, reason = validate_supplement_candidate(
        {"criterion": merged_criterion},
        max_criterion_chars=max_criterion_chars,
        stage_name=stage_name,
    )
    if not ok:
        return {"merge_method": "none_validator_rejected", "merge_success": False, "merge_fail_reason": reason}

    merged_from = list(existing.get("merged_from") or [])
    merged_from.append(
        {
            "criterion": old_criterion,
            "rationale": old_rationale,
            "merged_at_step": step_index,
        }
    )
    existing["criterion"] = str(merged_criterion).strip()
    existing["rationale"] = str(merged_rationale).strip() if merged_rationale else old_rationale
    existing["merged_from"] = merged_from
    return {"merge_method": "llm_merge", "merge_success": True, "merge_fail_reason": None}


def _normalize_text(s: str) -> str:
    s = (s or "").lower()
    s = re.sub(r"[^a-z0-9_ ]+", " ", s)
    return re.sub(r"\s+", " ", s).strip()


def _token_set(s: str) -> set[str]:
    return {t for t in _normalize_text(s).split() if t and t not in _STOPWORDS}


def find_duplicate_supplement(
    candidate: dict[str, Any],
    active_supplements: list[dict[str, Any]],
    llm: Any | None = None,
    *,
    threshold: float = DEFAULT_DEDUP_THRESHOLD,
    ambiguous_lower: float = DEFAULT_AMBIGUOUS_LOWER,
) -> dict[str, Any] | None:
    """Three-tier dedup: lexical → LLM binary judge → new.

    1. Jaccard token overlap >= threshold (0.55) → duplicate.
    2. Jaccard in [ambiguous_lower, threshold) → LLM binary judge.
    3. Jaccard < ambiguous_lower (0.30) → new supplement.

    When an LLM judge is called, it sees only the two criterion texts and
    returns a binary yes/no — no PDF content, no rubric, no domain context.
    """
    cand_tokens = _token_set(candidate.get("criterion", ""))
    if not cand_tokens:
        return None

    candidates_for_llm: list[tuple[dict[str, Any], float]] = []
    for item in active_supplements:
        item_tokens = _token_set(item.get("criterion", ""))
        if not item_tokens:
            continue
        union = cand_tokens | item_tokens
        if not union:
            continue
        overlap = len(cand_tokens & item_tokens) / len(union)

        if overlap >= threshold:
            return item  # lexical match

        if overlap >= ambiguous_lower:
            candidates_for_llm.append((item, overlap))

    if not candidates_for_llm or llm is None:
        return None

    # --- LLM binary judge for the ambiguous zone ---
    from .assets import generate_text  # noqa: WPS433

    cand_criterion = candidate.get("criterion", "")
    for item, _ in candidates_for_llm:
        prompt = (
            "Do these two judge criteria target the same evaluation issue?\n\n"
            f"A: {cand_criterion}\n\n"
            f"B: {item.get('criterion', '')}\n\n"
            "Return ONLY valid JSON:\n"
            '{"duplicate": true}\n'
            'or\n'
            '{"duplicate": false}'
        )
        raw = generate_text(llm, prompt, system_prompt="", json_mode=True)
        try:
            from .json_utils import extract_json_object  # noqa: WPS433

            result = extract_json_object(raw)
            if isinstance(result, dict) and result.get("duplicate") is True:
                return item
        except Exception:
            continue

    return None


def _make_supplement_id(active: list[dict[str, Any]], archived: list[dict[str, Any]]) -> str:
    used = {str(s.get("id", "")) for s in active + archived if isinstance(s, dict)}
    n = 1
    while f"supp_{n:04d}" in used:
        n += 1
    return f"supp_{n:04d}"


def update_dynamic_judge_supplements(
    llm: Any,
    base_rubric: str,
    active_supplements: list[dict[str, Any]],
    archived_supplements: list[dict[str, Any]],
    judge_feedback: str,
    step_index: int,
    stage_name: str,
    *,
    max_new_per_step: int = DEFAULT_MAX_NEW_PER_STEP,
    max_active: int = DEFAULT_MAX_ACTIVE_SUPPLEMENTS,
    ttl_steps: int = DEFAULT_TTL_STEPS,
    max_criterion_chars: int = DEFAULT_MAX_CRITERION_CHARS,
    dedup_threshold: float = DEFAULT_DEDUP_THRESHOLD,
    base_fields_count: int = 0,
    goal_context: str = "",
    workflow_context: str = "",
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    """One round of supplement-memory update.

    Args:
        base_fields_count: Number of scoring dimensions in the base rubric
            (for logging / metadata; 0 = unknown).
        goal_context: Frozen goal text shown to candidate LLM as anchor.
        workflow_context: Frozen stage-aware workflow role description.

    Returns (active_supplements, archived_supplements, update_meta).
    """
    candidates = propose_supplement_candidates(
        llm,
        base_rubric,
        active_supplements,
        judge_feedback,
        stage_name,
        max_new_per_step=max_new_per_step,
        max_criterion_chars=max_criterion_chars,
        goal_context=goal_context,
        workflow_context=workflow_context,
    )

    accepted: list[str] = []
    rejected: list[dict[str, Any]] = []
    refreshed: list[str] = []
    merged_count = 0
    merge_details: list[dict[str, Any]] = []

    for cand in candidates:
        ok, reason = validate_supplement_candidate(cand, max_criterion_chars=max_criterion_chars, stage_name=stage_name)
        if not ok:
            rejected.append({"candidate": cand, "reason": reason})
            continue
        dup = find_duplicate_supplement(cand, active_supplements, llm, threshold=dedup_threshold, ambiguous_lower=0.30)
        if dup is not None:
            merge_result = _merge_supplement(dup, cand, llm, step_index, max_criterion_chars=max_criterion_chars, stage_name=stage_name)
            dup["last_triggered_step"] = step_index
            dup["trigger_count"] = int(dup.get("trigger_count", 0)) + 1
            refreshed.append(str(dup.get("id", "")))
            if merge_result.get("merge_method") == "llm_merge":
                merged_count += 1
            merge_details.append(
                {
                    "id": str(dup.get("id", "")),
                    "candidate_criterion": cand.get("criterion", "")[:120],
                    **merge_result,
                }
            )
            continue
        new_item = {
            "id": _make_supplement_id(active_supplements, archived_supplements),
            "dimension": cand.get("dimension", ""),
            "criterion": str(cand.get("criterion", "")).strip(),
            "rationale": cand.get("rationale", ""),
            "created_at_step": step_index,
            "last_triggered_step": step_index,
            "trigger_count": 1,
            "status": "active",
            "merged_from": [],
        }
        active_supplements.append(new_item)
        accepted.append(new_item["id"])

    active_supplements, newly_archived = prune_supplements(
        active_supplements,
        step_index=step_index,
        ttl_steps=ttl_steps,
        max_active=max_active,
    )
    archived_supplements.extend(newly_archived)

    update_meta = {
        "step_index": step_index,
        "stage_name": stage_name,
        "base_fields_count": base_fields_count,
        "accepted": accepted,
        "refreshed": refreshed,
        "merged_count": merged_count,
        "merge_details": merge_details,
        "rejected": rejected,
        "archived": [x["id"] for x in newly_archived],
        "active_count": len(active_supplements),
    }
    return active_supplements, archived_supplements, update_meta


def prune_supplements(
    active_supplements: list[dict[str, Any]],
    *,
    step_index: int,
    ttl_steps: int,
    max_active: int,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """TTL-expire and capacity-prune. Returns (kept_active, archived)."""
    kept: list[dict[str, Any]] = []
    archived: list[dict[str, Any]] = []
    for item in active_supplements:
        created = int(item.get("created_at_step", step_index))
        last_trig = int(item.get("last_triggered_step", created))
        age = step_index - last_trig
        if age >= ttl_steps:
            item = dict(item)
            item["status"] = "inactive"
            item["inactive_at_step"] = step_index
            item["inactive_reason"] = "ttl_expired"
            archived.append(item)
        else:
            kept.append(item)

    if len(kept) > max_active:
        kept_sorted = sorted(
            kept,
            key=lambda x: (int(x.get("trigger_count", 0)), int(x.get("last_triggered_step", 0))),
            reverse=True,
        )
        still_active = kept_sorted[:max_active]
        overflow = kept_sorted[max_active:]
        for item in overflow:
            item = dict(item)
            item["status"] = "inactive"
            item["inactive_at_step"] = step_index
            item["inactive_reason"] = "capacity_pruned"
            archived.append(item)
        kept = sorted(still_active, key=lambda x: int(x.get("created_at_step", 0)))

    return kept, archived


def render_effective_judge_rubric(
    base_rubric: str,
    active_supplements: list[dict[str, Any]],
    goal_context: str = "",
    workflow_context: str = "",
) -> str:
    """Build the rubric actually fed to the judge LLM for a given step.

    ``goal_context`` and ``workflow_context`` are fixed anchors prepended as
    ``Evaluation context:`` so the judge sees the overall task framing every
    round, not just the latest active supplements.
    """
    base = (base_rubric or "").strip()
    # Avoid double-prefixing: the persisted base_rubric may already carry the
    # "Evaluation context:" block from a prior render_effective_judge_rubric call
    # (e.g. after resume).  When it does, skip re-adding the prefix.
    has_prefix = "Evaluation context:" in base[:200]
    prefix_parts: list[str] = []
    if not has_prefix and (goal_context or workflow_context):
        prefix_parts.append("Evaluation context:")
        if goal_context:
            prefix_parts.append(f"- Goal: {goal_context}")
        if workflow_context:
            prefix_parts.append(f"- Workflow role: {workflow_context}")
        prefix_parts.append("")
    if not active_supplements:
        return "\n".join(prefix_parts + [base]).strip()
    lines = prefix_parts + [base, "", "Supplemental evaluation criteria:"]
    for i, item in enumerate(active_supplements, start=1):
        dim = item.get("dimension", "")
        criterion = item.get("criterion", "")
        if dim:
            lines.append(f"{i}. [{dim}] {criterion}")
        else:
            lines.append(f"{i}. {criterion}")
    return "\n".join(lines).strip()


def _render_supplements_for_proposal(active_supplements: list[dict[str, Any]]) -> str:
    if not active_supplements:
        return "(none)"
    lines = []
    for i, item in enumerate(active_supplements, start=1):
        dim = item.get("dimension", "")
        criterion = item.get("criterion", "")
        if dim:
            lines.append(f"{i}. [{dim}] {criterion}")
        else:
            lines.append(f"{i}. {criterion}")
    return "\n".join(lines)
