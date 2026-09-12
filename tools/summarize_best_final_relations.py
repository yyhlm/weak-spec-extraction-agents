"""Summarize best/final relation metadata across Paper Extract Agent runs."""

from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path
from typing import Any

RELATIONS = (
    "earlier_strictly_best",
    "final_strictly_best",
    "score_tie_earlier_best",
    "same_checkpoint",
    "unknown",
)


def collect_relation_rows(input_root: Path) -> list[dict[str, Any]]:
    """Collect one row per optimization_trace.json under input_root."""
    rows: list[dict[str, Any]] = []
    root = input_root.resolve()
    for trace_path in sorted(root.rglob("optimization_trace.json")):
        try:
            data = json.loads(trace_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        if not isinstance(data, dict):
            continue
        stage = str(data.get("stage_name") or trace_path.parent.name)
        rows.append(
            {
                "group": _infer_group(root, trace_path),
                "variant": _infer_variant(root, trace_path),
                "stage": stage,
                "relation": str(data.get("best_final_relation") or "unknown"),
                "best_score": data.get("best_score", ""),
                "final_score": data.get("final_score", ""),
                "best_round": data.get("best_round", ""),
                "final_round": data.get("final_round", ""),
                "best_equals_final": data.get("best_equals_final", ""),
                "best_selection_policy": data.get("best_selection_policy", ""),
                "trace_path": str(trace_path),
            }
        )
    return rows


def summarize_relation_rows(rows: list[dict[str, Any]]) -> dict[tuple[str, str], dict[str, Any]]:
    """Summarize counts and proportions by (stage, relation)."""
    totals: dict[str, int] = defaultdict(int)
    counts: dict[tuple[str, str], int] = defaultdict(int)
    for row in rows:
        stage = str(row.get("stage") or "unknown")
        relation = str(row.get("relation") or "unknown")
        totals[stage] += 1
        counts[(stage, relation)] += 1
    summary: dict[tuple[str, str], dict[str, Any]] = {}
    for (stage, relation), count in sorted(counts.items()):
        total = totals[stage]
        summary[(stage, relation)] = {
            "stage": stage,
            "relation": relation,
            "count": count,
            "stage_total": total,
            "proportion": round(count / total, 4) if total else 0.0,
        }
    return summary


def write_details_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    fieldnames = [
        "group", "variant", "stage", "relation", "best_score", "final_score",
        "best_round", "final_round", "best_equals_final", "best_selection_policy", "trace_path",
    ]
    _write_csv(path, rows, fieldnames)


def write_summary_csv(path: Path, summary: dict[tuple[str, str], dict[str, Any]]) -> None:
    rows = list(summary.values())
    _write_csv(path, rows, ["stage", "relation", "count", "stage_total", "proportion"])


def write_summary_md(path: Path, summary: dict[tuple[str, str], dict[str, Any]], rows: list[dict[str, Any]]) -> None:
    lines = [
        "# Best/Final Relation Summary",
        "",
        f"- Trace files: {len(rows)}",
        "",
        "| stage | relation | count | stage total | proportion |",
        "| --- | --- | ---: | ---: | ---: |",
    ]
    for item in summary.values():
        lines.append(
            f"| {item['stage']} | {item['relation']} | {item['count']} | "
            f"{item['stage_total']} | {item['proportion']:.4f} |"
        )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _write_csv(path: Path, rows: list[dict[str, Any]], fieldnames: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: row.get(key, "") for key in fieldnames})


def _infer_group(input_root: Path, trace_path: Path) -> str:
    rel = trace_path.resolve().relative_to(input_root.resolve()).parts
    if len(rel) >= 3:
        return rel[0]
    return input_root.name


def _infer_variant(input_root: Path, trace_path: Path) -> str:
    rel = trace_path.resolve().relative_to(input_root.resolve()).parts
    # Common layout: <group>/<variant>/<stage>/optimization_trace.json.
    if len(rel) >= 4:
        return rel[1]
    # Single-group layout: <variant>/<stage>/optimization_trace.json.
    if len(rel) >= 3:
        return rel[0]
    return ""


def main() -> None:
    parser = argparse.ArgumentParser(description="Summarize best/final relation metadata across runs.")
    parser.add_argument("--input-root", default="./result/validate")
    parser.add_argument("--output-prefix", default="best_final_relations")
    args = parser.parse_args()

    input_root = Path(args.input_root)
    rows = collect_relation_rows(input_root)
    summary = summarize_relation_rows(rows)
    write_details_csv(input_root / f"{args.output_prefix}_details.csv", rows)
    write_summary_csv(input_root / f"{args.output_prefix}_summary.csv", summary)
    write_summary_md(input_root / f"{args.output_prefix}_summary.md", summary, rows)
    print(f"relation traces: {len(rows)}")
    print(f"details: {input_root / f'{args.output_prefix}_details.csv'}")
    print(f"summary: {input_root / f'{args.output_prefix}_summary.csv'}")


if __name__ == "__main__":
    main()
