#!/usr/bin/env python
"""Diagnose best==final status across plan_evo and extract_review stages.

Usage:
    python tools/diagnose_best_final.py [result_dir]

Scans a run_full_ablation result directory and prints, for each variant,
whether plan_evo best==final, extract_review best==final, and the actual
directory layout. Useful for understanding what the evaluation scripts
see when paths reference best/ vs final/.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------


def _load_json(path: Path) -> dict | None:
    if not path.is_file():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return None


def _file_hash(path: Path) -> str | None:
    if not path.is_file():
        return None
    return hashlib.md5(path.read_bytes()).hexdigest()[:12]


def _dir_hash(dir_path: Path, glob_pattern: str = "*.json") -> str | None:
    """Stable hash of a directory's json files, sensitive to content not filenames."""
    if not dir_path.is_dir():
        return None
    items = sorted(dir_path.glob(glob_pattern))
    if not items:
        return None
    digests = []
    for p in items:
        data = _load_json(p)
        if data is None:
            return None
        digests.append(json.dumps(data, sort_keys=True, ensure_ascii=False))
    return hashlib.md5("".join(digests).encode()).hexdigest()[:12]


# ---------------------------------------------------------------------------
# diagnosis
# ---------------------------------------------------------------------------


def diagnose_one(variant_root: Path) -> dict:
    name = variant_root.name
    pe = variant_root / "plan_evo"
    er = variant_root / "extract_review"

    # --- plan_evo ---
    pe_best_schema = pe / "best" / "schema.json"
    pe_final_schema = pe / "final" / "schema.json"
    pe_best_exists = pe_best_schema.is_file()
    pe_final_exists = pe_final_schema.is_file()

    pe_best_hash = _file_hash(pe_best_schema) if pe_best_exists else None
    pe_final_hash = _file_hash(pe_final_schema) if pe_final_exists else None
    pe_same = None
    if pe_best_exists and pe_final_exists:
        pe_same = pe_best_hash == pe_final_hash

    # --- extract_review (handles bucketed: final|best/target_documents and flat: target_documents/ or legacy documents/) ---
    er_best_docs = er / "best" / "target_documents"
    er_final_docs = er / "final" / "target_documents"
    # notextgrad/fixedprompt: flat layout, no best/final subdirs. New runs use
    # target_documents; legacy runs may still use documents.
    er_flat_docs = er / "target_documents"
    if not er_flat_docs.is_dir():
        er_flat_docs = er / "documents"

    er_best_exists = er_best_docs.is_dir()
    er_final_exists = er_final_docs.is_dir()
    er_flat_exists = er_flat_docs.is_dir()

    er_best_hash = _dir_hash(er_best_docs, "*.json") if er_best_exists else None
    er_final_hash = _dir_hash(er_final_docs, "*.json") if er_final_exists else None
    er_flat_hash = _dir_hash(er_flat_docs, "*.json") if er_flat_exists else None

    er_same = None
    if er_best_exists and er_final_exists:
        er_same = er_best_hash == er_final_hash

    pe_flat = pe_final_exists and not pe_best_exists
    er_flat = er_final_exists and not er_best_exists
    er_no_opt = er_flat_exists and not er_final_exists and not er_best_exists

    return {
        "name": name,
        # plan_evo
        "pe_final": pe_final_exists,
        "pe_best": pe_best_exists,
        "pe_same": pe_same,
        "pe_flat": pe_flat,
        "pe_final_hash": pe_final_hash,
        "pe_best_hash": pe_best_hash,
        # extract_review
        "er_final": er_final_exists,
        "er_best": er_best_exists,
        "er_same": er_same,
        "er_flat": er_flat,
        "er_no_opt": er_no_opt,
        "er_final_hash": er_final_hash,
        "er_best_hash": er_best_hash,
        "er_flat_hash": er_flat_hash,
    }


# ---------------------------------------------------------------------------
# output
# ---------------------------------------------------------------------------


def status_label(value: bool | None) -> str:
    if value is True:
        return "SAME"
    if value is False:
        return "DIFF"
    return "N/A"


def exists_label(value: bool) -> str:
    return "YES" if value else "NO"


def print_table(results: list[dict]) -> None:
    # Column widths
    lines = []
    sep = "  "

    # Header
    cols = [
        ("Variant", 16),
        ("PE schema SAME?", 17),
        ("PE best/ exist", 15),
        ("ER extract SAME?", 18),
        ("ER best/ exist", 15),
    ]
    header = sep.join(f"{label:<{w}}" for label, w in cols)
    lines.append(header)
    lines.append("-" * len(header))

    for r in results:
        row = sep.join([
            f"{r['name']:<16}",
            f"{status_label(r['pe_same']):<17}",
            f"{exists_label(r['pe_best']):<15}",
            f"{status_label(r['er_same']):<18}",
            f"{exists_label(r['er_best']):<15}",
        ])
        lines.append(row)

    print("\n".join(lines))
    print()


def print_details(results: list[dict]) -> None:
    print("Explanation:")
    print()

    for r in results:
        pe_note = _explain_pe(r)
        er_note = _explain_er(r)
        if pe_note or er_note:
            print(f"  [{r['name']}]")

        if pe_note:
            print(f"    plan_evo: {pe_note}")
        if er_note:
            print(f"    extract_review: {er_note}")
        print()


def _explain_pe(r: dict) -> str | None:
    if r["pe_flat"]:
        return "best/ directory absent -- best==final, only final/ used (flat layout)"
    if r["pe_same"] is True:
        return f"best/exists but SAME as final (hash {r['pe_final_hash']} == {r['pe_best_hash']})"
    if r["pe_same"] is False:
        return f"best/ and final/ DIFFER (hash {r['pe_final_hash']} != {r['pe_best_hash']})"
    if r["pe_final"] and not r["pe_best"]:
        return "only final/ exists (notextgrad/fixedprompt: no optimization)"
    return None


def _explain_er(r: dict) -> str | None:
    if r.get("er_no_opt"):
        return "flat documents/ layout (no optimization, no best/final split)"
    if r["er_flat"]:
        return "best/ directory absent -- plan_evo best==final caused extract_review to only get one schema run"
    if r["er_same"] is True:
        return "both best/ and final/ exist but content is SAME"
    if r["er_same"] is False:
        return "best/ and final/ exist and DIFFER"
    if not r["er_final"] and not r["er_best"]:
        return "no target_documents found yet (run may be incomplete)"
    return None


def print_tree(results: list[dict], root: Path) -> None:
    print("Directory layout (plan_evo + extract_review only):")
    print()

    for r in results:
        vr = root / r["name"]
        print(f"  [{r['name']}]")
        # plan_evo
        pe = vr / "plan_evo"
        if pe.is_dir():
            print(f"    plan_evo/")
            for mode in ("final", "best"):
                md = pe / mode
                if md.is_dir():
                    schema = md / "schema.json"
                    h = _file_hash(schema)
                    h_str = f" (hash={h})" if h else " (missing)"
                    print(f"      {mode}/  schema.json{h_str}")
        # extract_review
        er = vr / "extract_review"
        if er.is_dir():
            print(f"    extract_review/")
            # Check flat (no-opt) layout first: new target_documents, legacy documents
            flat_docs = er / "target_documents"
            if not flat_docs.is_dir():
                flat_docs = er / "documents"
            if flat_docs.is_dir():
                n = len([p for p in flat_docs.glob("*/*.json") if p.is_file()])
                n_er = len([p for p in flat_docs.glob("*/*.json") if "reviewed_extraction" in p.name and p.is_file()])
                print(f"      {flat_docs.name}/  {n_er} reviewed extractions (flat, no best/final)")
            else:
                for mode in ("final", "best"):
                    md = er / mode
                    if md.is_dir():
                        docs = md / "target_documents"
                        if docs.is_dir():
                            n = len([p for p in docs.glob("*.json") if "reviewed_extraction" in p.name])
                            h = _dir_hash(docs, "*.json")
                            h_str = f" (hash={h})" if h else ""
                            print(f"      {mode}/  target_documents/  {n} reviewed extractions{h_str}")
                        else:
                            assets = md / "assets.json"
                            if assets.is_file():
                                print(f"      {mode}/  assets.json (no target_documents yet)")
                            else:
                                print(f"      {mode}/  (empty)")
        print()


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Diagnose best==final status for ablation results."
    )
    parser.add_argument(
        "result_dir",
        nargs="?",
        default="result/validate/10",
        help="Path to run_full_ablation result directory",
    )
    parser.add_argument(
        "--tree",
        action="store_true",
        default=True,
        help="Print directory tree (default: on)",
    )
    parser.add_argument(
        "--no-tree",
        action="store_false",
        dest="tree",
        help="Skip directory tree",
    )
    args = parser.parse_args()

    root = Path(args.result_dir)
    if not root.is_dir():
        print(f"ERROR: directory not found: {root}")
        print(f"  resolved to: {root.resolve()}")
        sys.exit(1)

    results = []
    for subdir in sorted(root.iterdir()):
        if not subdir.is_dir():
            continue
        if (subdir / "plan_evo").is_dir() or (subdir / "extract_review").is_dir():
            results.append(diagnose_one(subdir))

    if not results:
        print(f"No variant directories found in {root}")
        sys.exit(1)

    print()
    print(f"Best/Final Diagnosis: {root.resolve()}")
    print()
    print_table(results)
    print_details(results)
    if args.tree:
        print_tree(results, root)


if __name__ == "__main__":
    main()