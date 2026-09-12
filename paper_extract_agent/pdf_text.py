"""文档文本读取、PDF 文本质量检测和可选 OCR fallback。"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .logging_utils import print_event


@dataclass
class DocumentTextResult:
    """一次文档文本读取的文本与质量元信息。"""

    text: str
    quality: dict[str, Any]
    warnings: list[str]
    ocr_attempted: bool = False
    ocr_used: bool = False


def assess_text_quality(text: str, min_chars: int = 80) -> dict[str, Any]:
    """根据最小字符数等轻量指标判断本地 PDF 文本是否足够可用。"""
    normalized = "".join(ch for ch in text if not ch.isspace())
    warnings: list[str] = []
    if len(normalized) < int(min_chars):
        warnings.append(f"text too short: {len(normalized)} chars < {int(min_chars)}")
    return {
        "char_count": len(normalized),
        "min_chars": int(min_chars),
        "is_usable": not warnings,
        "warnings": warnings,
    }


def read_document_text(path: Path, min_chars: int = 80, ocr_enabled: bool = False) -> DocumentTextResult:
    """读取文本/Markdown/JSON/PDF；PDF 文本过短时可尝试 OCR。"""
    path = Path(path)
    if path.suffix.lower() == ".pdf":
        text = _extract_pdf_text(path)
        quality = assess_text_quality(text, min_chars=min_chars)
        warnings = list(quality["warnings"])
        ocr_attempted = False
        ocr_used = False
        if not quality["is_usable"] and ocr_enabled:
            ocr_attempted = True
            try:
                ocr_text = _extract_pdf_text_with_ocr(path)
                ocr_quality = assess_text_quality(ocr_text, min_chars=min_chars)
                if ocr_quality["is_usable"]:
                    text = ocr_text
                    quality = ocr_quality
                    warnings = list(ocr_quality["warnings"])
                    ocr_used = True
                else:
                    warnings.extend(f"OCR {warning}" for warning in ocr_quality["warnings"])
            except Exception as exc:
                warnings.append(f"OCR unavailable or failed: {type(exc).__name__}: {exc}")
        if warnings:
            print_event(
                f"PDF text quality warning for {path}: {'; '.join(warnings)}",
                level="WARNING",
                module="paper_extract_agent.pdf_text",
            )
        return DocumentTextResult(
            text=text,
            quality=quality,
            warnings=warnings,
            ocr_attempted=ocr_attempted,
            ocr_used=ocr_used,
        )

    text = path.read_text(encoding="utf-8", errors="ignore")
    quality = assess_text_quality(text, min_chars=1)
    return DocumentTextResult(text=text, quality=quality, warnings=list(quality["warnings"]))


def _extract_pdf_text(path: Path) -> str:
    """使用 pypdf 提取 PDF 文本。"""
    from pypdf import PdfReader

    reader = PdfReader(str(path))
    return "\n".join(page.extract_text() or "" for page in reader.pages)


def _extract_pdf_text_with_ocr(path: Path) -> str:
    """使用可选 OCR 依赖提取扫描版 PDF 文本。"""
    try:
        from pdf2image import convert_from_path
        import pytesseract
    except ImportError as exc:
        raise RuntimeError("OCR requires optional dependencies: pdf2image and pytesseract") from exc

    images = convert_from_path(str(path))
    return "\n".join(pytesseract.image_to_string(image) for image in images)
