"""Intent interpretation helpers.

The heavy intent-IR / ambiguity / downstream-injection machinery has been
removed — ``run_intent_compiler`` now produces only ``raw_goal`` +
``schema_design_goal`` + ``extraction_execution_goal``. This module keeps the
small helpers that the pipeline and compiler still depend on:

- ``collect_pdf_filename_hints`` — weak filename-hint manifest for the prompt.
- ``compile_schema_design_goal`` / ``compile_extraction_execution_goal`` —
  identity-style goal accessors kept so the pipeline reuse path stays uniform.
- ``_write_json`` — small JSON writer shared with ``intent_compiler``.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any


# ---------------------------------------------------------------------------
# PDF filename hints
# ---------------------------------------------------------------------------

_GENERIC_FILENAME_TOKENS = {
    "download",
    "paper",
    "article",
    "document",
    "file",
    "untitled",
    "fulltext",
    "main",
    "supplementary",
    "supplement",
    "supporting",
    "sciencedirect",
}

# Download-id / publisher prefixes matched against the *raw* stem (before
# normalization strips punctuation), since they are punctuation-bearing.
_GENERIC_FILENAME_PREFIXES = (
    "1-s2.0",   # ScienceDirect download prefix
    "si_",      # supporting information
)


def _normalize_stem(stem: str) -> str:
    """Collapse a filename stem into a dedup key: lowercase, alnum+space only."""
    text = re.sub(r"[^0-9a-zA-Z]+", " ", stem).strip().lower()
    return re.sub(r"\s+", " ", text)


def _is_generic_stem(stem: str) -> bool:
    raw = str(stem or "")
    key = _normalize_stem(raw)
    if not key:
        return True
    # purely numeric (e.g. "12345678" download ids)
    if key.replace(" ", "").isdigit():
        return True
    # publisher download-id prefixes (checked on raw stem, punctuation-aware)
    raw_lower = raw.lower()
    for prefix in _GENERIC_FILENAME_PREFIXES:
        if raw_lower.startswith(prefix):
            return True
    tokens = [t for t in key.split() if t]
    # A short stem (1-2 tokens) that is itself a generic word, or starts with
    # one (e.g. "paper1", "file2"), carries no domain signal. A long real title
    # that merely contains "paper" among many tokens is kept.
    if len(tokens) <= 2 and any(
        tok in _GENERIC_FILENAME_TOKENS or any(tok.startswith(g) for g in _GENERIC_FILENAME_TOKENS)
        for tok in tokens
    ):
        return True
    return False


def _looks_like_title(stem: str) -> bool:
    """Heuristic: a real paper title usually has >=3 word tokens after normalization."""
    key = _normalize_stem(stem)
    tokens = [t for t in key.split() if t]
    return len(tokens) >= 3


def collect_pdf_filename_hints(
    pdf_paths: list[Path],
    raw_goal: str,
    max_filenames: int = 20,
) -> dict[str, Any] | None:
    """Build a small, deterministic filename-hint manifest for the intent prompt.

    Only the *stem* (basename minus extension) is used — no paths, no contents.
    Stems are normalized for dedup, generic/placeholder names are dropped, and
    the survivors are ranked (relevance to the raw goal first, then title-
    likeness) before being capped by count.

    Returns None when there is nothing useful to show or when max_filenames==0,
    so callers can simply skip injection. The manifest is meant as a *weak*
    hint: it must not be treated as authoritative evidence.
    """
    if max_filenames <= 0:
        return None

    # Goal keyword set for relevance ranking (deterministic, language-agnostic
    # token overlap — no semantic inference).
    goal_tokens = set(re.findall(r"[0-9a-zA-Z]+", raw_goal.lower()))

    seen_keys: dict[str, str] = {}  # normalized key -> original stem (first wins)
    for path in pdf_paths or []:
        stem = Path(path).stem
        if _is_generic_stem(stem):
            continue
        key = _normalize_stem(stem)
        if not key or key in seen_keys:
            continue
        seen_keys[key] = stem

    if not seen_keys:
        return None

    def _relevance(stem: str) -> tuple[int, int, str]:
        tokens = set(_normalize_stem(stem).split())
        overlap = len(tokens & goal_tokens) if goal_tokens else 0
        title_bonus = 1 if _looks_like_title(stem) else 0
        # rank: more goal overlap first, then title-like, then stable alpha
        return (-overlap, -title_bonus, stem.lower())

    ranked = sorted(seen_keys.values(), key=_relevance)

    selected: list[str] = ranked[:max_filenames]

    if not selected:
        return None

    return {
        "available_document_filenames": selected,
        "pdf_file_count_total": len(seen_keys),
        "pdf_filenames_shown": len(selected),
        "filename_selection_policy": (
            "deduplicated, normalized, relevance/diversity ranked; "
            "filenames are weak hints only"
        ),
    }


# ---------------------------------------------------------------------------
# goal accessors (identity for the lightweight compiler path)
# ---------------------------------------------------------------------------


def compile_schema_design_goal(intent: dict[str, Any], schema_design_goal: str = "") -> str:
    """Return the schema-design goal consumed by plan_evo.

    The IR/constraint expansion path has been removed; the compiler already
    produces a clean ``schema_design_goal`` string, so this is now an accessor
    that prefers the explicit argument and falls back to the persisted field.
    """
    return str(schema_design_goal or intent.get("schema_design_goal") or "").strip()


def compile_extraction_execution_goal(intent: dict[str, Any], extraction_execution_goal: str = "") -> str:
    """Return the extraction-execution goal consumed by extract_review.

    The IR/constraint expansion path has been removed; the compiler already
    produces a clean ``extraction_execution_goal`` string, so this is now an
    accessor that prefers the explicit argument and falls back to the
    persisted field.
    """
    return str(extraction_execution_goal or intent.get("extraction_execution_goal") or "").strip()


# ---------------------------------------------------------------------------
# small helpers
# ---------------------------------------------------------------------------


def _write_json(path: Path, data: Any) -> None:
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
