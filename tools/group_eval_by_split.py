"""按 train-seen / held-out 分组汇总评估结果。

混合池（pdf_extract = 8 train-seen + 12 held-out）的评估分数必须按来源分开报，
否则 TextGrad 在 train-seen 上的表现会虚高整体分。本脚本读评估器产出的
results.jsonl（per-document 模式），对每个 variant 按文档来源分组重算：
  - train_seen_overall  : train-seen 文献的 overall 均值
  - held_out_overall    : held-out 文献的 overall 均值
  - overall             : 全部文献的 overall 均值（与评估器一致）

train-seen 集合自动扫描训练池目录（pdf_extract_textgrad / pdf_extract_validation /
pdf_schema_validation），以 PDF 完整文件名（stem）为基准匹配。

用法:
  python tools/group_eval_by_split.py <results.jsonl> [results2.jsonl ...]
  或
  python tools/group_eval_by_split.py --input-root <dir> [--prefix v2]
  或
  python tools/group_eval_by_split.py --all-under <root>

输出: 每个 variant 一行，含 overall / train_seen_overall / held_out_overall 及分组文档数。
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path


# --- train-seen 文件名集合（自动扫训练池目录）---
_TRAIN_DIRS = (
    "project/pdf/pdf_extract_textgrad",
    "project/pdf/pdf_extract_validation",
    "project/pdf/pdf_schema_validation",
)


def _locate_project_root() -> Path:
    """从当前目录向上找仓库根（能解析 project/pdf/... 训练目录的那层）。"""
    cur = Path.cwd()
    while True:
        # 仓库根特征：cur/project/pdf 存在
        if (cur / "project" / "pdf").is_dir():
            return cur
        # 若 cur 本身是仓库根的 project/（cur/pdf 存在），退回父级
        if (cur / "pdf").is_dir() and (cur.parent / "project" / "pdf").is_dir():
            return cur.parent
        if cur.parent == cur:
            break
        cur = cur.parent
    return Path.cwd()


def _discover_train_seen_stems(project_root: Path) -> set[str]:
    """扫描训练池目录，返回 PDF 完整文件名（含 .pdf）集合。"""
    stems: set[str] = set()
    for rel in _TRAIN_DIRS:
        d = project_root / rel
        if not d.is_dir():
            continue
        for f in os.listdir(d):
            if f.lower().endswith(".pdf"):
                stems.add(f)
    return stems


def _document_source_name(doc: dict) -> str:
    """从 document_inputs 项取 PDF 完整文件名（basename）。"""
    sf = doc.get("source_file") or ""
    return os.path.basename(sf)


def _per_doc_overall(document_inputs: list[dict], raw_feedback: list[dict],
                     pdf_sha_allowlist: set[str] | None = None) -> dict[str, float]:
    """把每篇 document（按 source basename）映射到 raw_document_feedback 的 overall_score。

    匹配键：raw_document_feedback 项的 document（安全名）↔ document_inputs 项的 document（安全名）。
    若传入 pdf_sha_allowlist，则只保留 source_sha256 命中 allowlist 的文档（用于剔除混入 legacy/其他池
    的脏文档，如混合池 20 篇之外的旧文献）。
    返回 {source_basename: overall_score}。
    """
    # 用 document 安全名对齐两列表
    name_to_basename: dict[str, str] = {}
    for d in document_inputs:
        if pdf_sha_allowlist is not None:
            src_sha = str(d.get("source_sha256", "")).strip().lower()
            if src_sha and src_sha not in pdf_sha_allowlist:
                continue  # 不在混合池 allowlist 里，剔除（如 legacy 残留）
        doc_name = str(d.get("document", ""))
        if doc_name:
            name_to_basename[doc_name] = _document_source_name(d)
    out: dict[str, float] = {}
    for r in raw_feedback:
        if not isinstance(r, dict):
            continue
        doc_name = str(r.get("document", ""))
        score = r.get("overall_score")
        if doc_name in name_to_basename and isinstance(score, (int, float)):
            out[name_to_basename[doc_name]] = float(score)
    return out


def _mean(values: list[float]) -> float | None:
    return round(sum(values) / len(values), 3) if values else None


def _process_row(row: dict, train_seen: set[str], pdf_sha_allowlist: set[str] | None = None) -> dict | None:
    document_inputs = row.get("document_inputs") or []
    feedback = row.get("feedback") or {}
    raw_feedback = feedback.get("raw_document_feedback") or []
    if not document_inputs:
        return None

    per_doc = _per_doc_overall(document_inputs, raw_feedback, pdf_sha_allowlist)
    if not per_doc:
        return None

    all_scores: list[float] = []
    train_scores: list[float] = []
    held_scores: list[float] = []
    train_names: list[str] = []
    held_names: list[str] = []
    for basename, score in per_doc.items():
        all_scores.append(score)
        if basename in train_seen:
            train_scores.append(score)
            train_names.append(basename)
        else:
            held_scores.append(score)
            held_names.append(basename)

    return {
        "variant": row.get("variant", ""),
        "overall": _mean(all_scores),
        "train_seen_overall": _mean(train_scores),
        "held_out_overall": _mean(held_scores),
        "n_total": len(all_scores),
        "n_train_seen": len(train_scores),
        "n_held_out": len(held_scores),
        "train_seen_docs": sorted(train_names),
        "held_out_docs": sorted(held_names),
    }


def _resolve_results_files(args) -> list[Path]:
    files: list[Path] = []
    if args.files:
        for f in args.files:
            p = Path(f)
            if p.is_file():
                files.append(p)
    if args.input_root:
        root = Path(args.input_root)
        prefix = args.prefix or ""
        for candidate in sorted(root.iterdir()):
            if candidate.is_dir() and (not prefix or prefix in candidate.name):
                r = candidate / "rubric1" / "results.jsonl"
                if r.is_file():
                    files.append(r)
    if args.all_under:
        root = Path(args.all_under)
        for r in sorted(root.rglob("results.jsonl")):
            files.append(r)
    # 去重
    seen = set()
    out = []
    for f in files:
        s = str(f)
        if s not in seen:
            seen.add(s)
            out.append(f)
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("files", nargs="*", help="一个或多个 results.jsonl 路径")
    parser.add_argument("--input-root", type=str, default=None,
                        help="评估输出根目录，自动找其下含 rubric1/results.jsonl 的子目录")
    parser.add_argument("--prefix", type=str, default=None,
                        help="配合 --input-root 只处理名字含该前缀的评估子目录")
    parser.add_argument("--all-under", type=str, default=None,
                        help="递归扫描该目录下所有 results.jsonl")
    parser.add_argument("--project-root", type=str, default=None,
                        help="项目根目录（默认当前目录），用于定位训练池")
    parser.add_argument(
        "--pdf-sha-allowlist",
        type=str,
        default=None,
        help="可选：一个文本文件，每行一个 PDF SHA-256。只统计 source_sha256 命中的文档，"
             "剔除混入 legacy/其他池的脏文档（如混合池 20 篇之外的旧文献）。与评估脚本同名参数一致。",
    )
    args = parser.parse_args()

    pdf_sha_allowlist: set[str] | None = None
    if args.pdf_sha_allowlist:
        allow_path = Path(args.pdf_sha_allowlist).expanduser()
        if not allow_path.is_file():
            parser.error(f"--pdf-sha-allowlist 文件不存在: {allow_path}")
        pdf_sha_allowlist = {
            line.strip().lower()
            for line in allow_path.read_text(encoding="utf-8").splitlines()
            if line.strip() and not line.strip().startswith("#")
        }
        print(f"pdf-sha-allowlist: {len(pdf_sha_allowlist)} 个 SHA-256 (来源 {allow_path})", file=sys.stderr)

    if not (args.files or args.input_root or args.all_under):
        parser.error("需要提供 results.jsonl 路径、--input-root 或 --all-under 之一")

    # 项目根 = 传入的 project-root，否则自动定位到"能解析训练池目录"的层（仓库根）。
    # 训练目录是相对仓库根的 project/pdf/...，所以 project_root 必须是仓库根（含 project/ 的层）。
    if args.project_root:
        project_root = Path(args.project_root)
    else:
        project_root = _locate_project_root()
    train_seen = _discover_train_seen_stems(project_root)
    if not train_seen:
        print(f"警告: 未从 {_TRAIN_DIRS} 扫描到 train-seen 文件，可加 --project-root <仓库根> 指定", file=sys.stderr)

    files = _resolve_results_files(args)
    if not files:
        print("未找到任何 results.jsonl", file=sys.stderr)
        sys.exit(1)

    for f in files:
        print(f"\n===== {f} =====")
        rows = []
        with open(f, encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                try:
                    row = json.loads(line)
                except json.JSONDecodeError:
                    continue
                out = _process_row(row, train_seen, pdf_sha_allowlist)
                if out:
                    rows.append(out)
        if not rows:
            print("  (无有效 per-document 行)")
            continue
        # 按 overall 降序
        rows.sort(key=lambda r: (r["overall"] is None, -(r["overall"] or 0)))
        hdr = f"{'variant':<24} {'overall':>8} {'train_seen':>10} {'held_out':>9} {'n_tr':>4} {'n_ho':>4}"
        print("  " + hdr)
        print("  " + "-" * len(hdr))
        for r in rows:
            ov = f"{r['overall']:.3f}" if r["overall"] is not None else "  -  "
            tr = f"{r['train_seen_overall']:.3f}" if r["train_seen_overall"] is not None else "   -   "
            ho = f"{r['held_out_overall']:.3f}" if r["held_out_overall"] is not None else "   -   "
            print(f"  {r['variant']:<24} {ov:>8} {tr:>10} {ho:>9} {r['n_train_seen']:>4} {r['n_held_out']:>4}")


if __name__ == "__main__":
    main()
