"""Run direct zero-shot, few-shot, and self-refine extraction baselines.

This baseline intentionally bypasses plan_evo, candidate/resolve/review,
TextGrad, and dynamic judging. Failed requests or invalid JSON may be blindly
retried with the exact same inputs; no repair feedback is added.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
import threading
import uuid
from types import TracebackType
from concurrent.futures import ThreadPoolExecutor, as_completed
from copy import deepcopy
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from paper_extract_agent.config import APIConfig, load_paper_extract_config  # noqa: E402
from paper_extract_agent.json_utils import extract_json_object  # noqa: E402
from paper_extract_agent.llm import LLMClient  # noqa: E402


BASELINE_NAME = "direct_zero_shot"
MODE_BASELINES = {
    "zero-shot": "direct_zero_shot",
    "few-shot": "direct_few_shot",
    "self-refine": "direct_self_refine",
}
_USAGE_LEDGER_LOCK = threading.Lock()
SYSTEM_PROMPT = (
    "You are a scientific document information-extraction system. Extract only "
    "information supported by the attached document. Do not use outside knowledge "
    "to fill missing facts. Return exactly one valid JSON object and no commentary."
)
ZERO_SHOT_SYSTEM_PROMPT = "Heterogeneous catalysis literature information extraction."


class _TeeStream:
    """Copy console output to the persistent run log."""

    def __init__(self, original: Any, log_file: Any) -> None:
        self.original = original
        self.log_file = log_file

    def write(self, value: str) -> int:
        try:
            self.original.write(value)
        except UnicodeEncodeError:
            encoding = getattr(self.original, "encoding", None) or "utf-8"
            self.original.write(value.encode(encoding, errors="replace").decode(encoding, errors="replace"))
        self.log_file.write(value)
        self.log_file.flush()
        return len(value)

    def flush(self) -> None:
        self.original.flush()
        self.log_file.flush()


class _ConsoleLogger:
    def __init__(self, output_root: Path, log_path: Path, label: str = "direct_zs") -> None:
        self.output_root = output_root
        self.path = log_path
        self._file: Any | None = None
        self._stdout: Any | None = None
        self._stderr: Any | None = None
        self.label = label

    def __enter__(self) -> "_ConsoleLogger":
        self.output_root.mkdir(parents=True, exist_ok=True)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._file = self.path.open("a", encoding="utf-8")
        self._stdout = sys.stdout
        self._stderr = sys.stderr
        sys.stdout = _TeeStream(sys.stdout, self._file)
        sys.stderr = _TeeStream(sys.stderr, self._file)
        print(f"[{self.label}] log file: {self.path}")
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        if self._stdout is not None:
            sys.stdout = self._stdout
        if self._stderr is not None:
            sys.stderr = self._stderr
        if self._file is not None:
            self._file.close()


def _canonical_json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def _sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def _sha256_text(value: str) -> str:
    return _sha256_bytes(value.encode("utf-8"))


def _safe_stem(path: Path) -> str:
    """Mirror the producer/evaluator document-directory naming contract."""
    cleaned = re.sub(r"[^0-9A-Za-z_\-\u4e00-\u9fff]+", "_", path.stem).strip("_") or "document"
    if len(cleaned) <= 60:
        return cleaned
    digest = hashlib.sha1(path.stem.encode("utf-8")).hexdigest()[:8]
    return f"{cleaned[:50]}_{digest}"


def build_zero_shot_prompt(schema: dict[str, Any], prompt_style: str = "minimal") -> str:
    """Build the fixed, domain-neutral Direct-ZS extraction prompt."""
    schema_text = json.dumps(schema, ensure_ascii=False, indent=2)
    if prompt_style == "minimal":
        return (
            "Extract the attached scientific document according to the target schema below.\n"
            "Return only the resulting JSON object.\n\n"
            f"Target schema:\n{schema_text}"
        )
    if prompt_style != "standard":
        raise ValueError("prompt_style must be 'standard' or 'minimal'")
    return (
        "Extract the attached scientific document into the supplied target schema.\n\n"
        "Rules:\n"
        "1. Treat the schema as the requested output structure, not as evidence.\n"
        "2. Include only claims and values supported by the document.\n"
        "3. Preserve units, conditions, qualifiers, uncertainty, and evidence references when the schema supports them.\n"
        "4. Do not invent values. Use null or an empty collection where the schema requires a field but the document lacks evidence.\n"
        "5. Do not add unrelated top-level sections.\n"
        "6. Return exactly one JSON object with no Markdown fences or explanation.\n\n"
        f"Target schema:\n{schema_text}"
    )


def load_few_shot_examples(path: str | Path) -> list[dict[str, Any]]:
    """Load demonstration PDF/output pairs, resolving paths beside the manifest."""
    manifest_path = Path(path).expanduser().resolve(strict=True)
    manifest = _read_json_object(manifest_path)
    rows = manifest.get("examples") if isinstance(manifest, dict) else None
    if not isinstance(rows, list) or not rows:
        raise ValueError(f"Few-shot examples file must contain a non-empty 'examples' list: {manifest_path}")
    examples: list[dict[str, Any]] = []
    for index, row in enumerate(rows, start=1):
        if not isinstance(row, dict):
            raise ValueError(f"Few-shot example {index} must be an object")
        pdf_value = row.get("pdf")
        extraction_value = row.get("extraction")
        if not isinstance(pdf_value, str) or not isinstance(extraction_value, str):
            raise ValueError(f"Few-shot example {index} requires string 'pdf' and 'extraction' paths")
        pdf_path = (manifest_path.parent / pdf_value).resolve() if not Path(pdf_value).is_absolute() else Path(pdf_value).resolve()
        extraction_path = (
            (manifest_path.parent / extraction_value).resolve()
            if not Path(extraction_value).is_absolute()
            else Path(extraction_value).resolve()
        )
        if not pdf_path.is_file() or pdf_path.suffix.lower() != ".pdf":
            raise FileNotFoundError(f"Few-shot example PDF does not exist or is not a PDF: {pdf_path}")
        extraction = _read_json_object(extraction_path)
        if extraction is None:
            raise ValueError(f"Few-shot extraction must contain one JSON object: {extraction_path}")
        examples.append({"pdf": pdf_path, "extraction": extraction, "extraction_file": extraction_path})
    return examples


def validate_few_shot_example_count(examples: list[dict[str, Any]]) -> None:
    if not 2 <= len(examples) <= 4:
        raise ValueError("Direct few-shot requires exactly 2, 3, or 4 examples")


def select_few_shot_examples_for_target(
    source_file: str | Path, examples: list[dict[str, Any]]
) -> list[dict[str, Any]]:
    source = Path(source_file).expanduser().resolve(strict=True)
    source_sha256 = _sha256_bytes(source.read_bytes())
    return [
        example
        for example in examples
        if _sha256_bytes(
            Path(example["pdf"]).expanduser().resolve(strict=True).read_bytes()
        ) != source_sha256
    ]


def build_few_shot_prompt(schema: dict[str, Any], examples: list[dict[str, Any]]) -> str:
    outputs = []
    for index, example in enumerate(examples, start=1):
        outputs.append(
            f"Demonstration {index} output for attached PDF {index}:\n"
            f"{json.dumps(example['extraction'], ensure_ascii=False, indent=2)}"
        )
    return (
        "Extract the final attached scientific PDF into the supplied target schema. "
        "The preceding attached PDFs correspond in order to the demonstration outputs below. "
        "Use them only as formatting and extraction-behavior demonstrations; do not copy their facts into the target.\n\n"
        f"Target schema:\n{json.dumps(schema, ensure_ascii=False, indent=2)}\n\n"
        + "\n\n".join(outputs)
        + "\n\nReturn exactly one valid JSON object for the final attached target PDF, with no commentary."
    )


def build_self_refine_prompt(schema: dict[str, Any], draft: dict[str, Any]) -> str:
    return (
        "Review and revise the draft extraction against the attached scientific PDF. "
        "Correct unsupported claims, missing evidence, parameter-condition mismatches, units, and schema violations. "
        "Do not add facts not supported by the PDF. Return exactly one valid JSON object and no commentary.\n\n"
        f"Target schema:\n{json.dumps(schema, ensure_ascii=False, indent=2)}\n\n"
        f"Draft extraction:\n{json.dumps(draft, ensure_ascii=False, indent=2)}"
    )


def _extract_zero_shot_object(raw_response: str) -> tuple[dict[str, Any] | None, bool]:
    """Parse normal JSON, or a complete JSON suffix after a malformed restart."""
    parsed = extract_json_object(raw_response)
    if isinstance(parsed, dict):
        return parsed, False
    # Some providers have been observed to restart a JSON object immediately
    # after an unterminated string (``...text{\n  \"root\": ...``), so the
    # replacement root is not necessarily at the beginning of a line.
    for match in re.finditer(r"\{", raw_response):
        candidate = raw_response[match.start():].strip()
        try:
            value = json.loads(candidate)
        except json.JSONDecodeError:
            continue
        if isinstance(value, dict):
            return value, match.start() > 0
    return None, False


def _run_identity(
    *,
    source_sha256: str,
    schema: dict[str, Any],
    prompt: str,
    api_type: str,
    model: str,
    baseline: str = BASELINE_NAME,
    system_prompt: str = ZERO_SHOT_SYSTEM_PROMPT,
    extra: dict[str, str] | None = None,
) -> dict[str, str]:
    identity = {
        "baseline": baseline,
        "source_sha256": source_sha256,
        "schema_sha256": _sha256_text(_canonical_json(schema)),
        "prompt_sha256": _sha256_text(system_prompt + "\n\n" + prompt),
        "api_type": api_type,
        "model": model,
    }
    identity.update(extra or {})
    return identity


def _read_json_object(path: Path) -> dict[str, Any] | None:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    return value if isinstance(value, dict) else None


def _write_json(path: Path, value: Any) -> None:
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")


def _usage_snapshot(llm: Any) -> dict[str, Any]:
    tracker = getattr(llm, "usage_tracker", None)
    snapshot = getattr(tracker, "snapshot", None)
    if callable(snapshot):
        value = snapshot()
        if isinstance(value, dict):
            return value
    return {"calls": 0, "input_tokens": 0, "output_tokens": 0, "total_tokens": 0, "records": []}


def _append_usage_ledger(path: Path, record: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with _USAGE_LEDGER_LOCK:
        with path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")


def _can_reuse(doc_dir: Path, identity: dict[str, str]) -> bool:
    extraction = _read_json_object(doc_dir / "reviewed_extraction.json")
    sidecar = _read_json_object(doc_dir / "evaluation_log.json")
    if extraction is None or sidecar is None or sidecar.get("status") != "completed":
        return False
    return all(sidecar.get(key) == value for key, value in identity.items())


def _recover_matching_failed_response(doc_dir: Path, identity: dict[str, str]) -> bool:
    """Promote a now-parseable failed response without another model call."""
    sidecar = _read_json_object(doc_dir / "evaluation_log.json")
    response_path = doc_dir / "model_response.txt"
    if sidecar is None or sidecar.get("status") != "failed" or not response_path.is_file():
        return False
    if not all(sidecar.get(key) == value for key, value in identity.items()):
        return False
    try:
        raw_response = response_path.read_text(encoding="utf-8")
    except OSError:
        return False
    parsed, restarted = _extract_zero_shot_object(raw_response)
    if not isinstance(parsed, dict):
        return False
    _write_json(doc_dir / "reviewed_extraction.json", parsed)
    previous_error = sidecar.pop("document_error", "")
    sidecar.update(
        {
            "status": "completed",
            "response_recovered_from_restart": restarted,
            "recovered_existing_response_at": datetime.now(timezone.utc).isoformat(),
        }
    )
    if previous_error:
        sidecar["previous_document_error"] = previous_error
    _write_json(doc_dir / "evaluation_log.json", sidecar)
    return True


def _generate_json_with_retries(
    *,
    call: Callable[[], str],
    doc_dir: Path,
    source_name: str,
    response_prefix: str,
    max_generation_attempts: int,
) -> dict[str, Any]:
    raw_response = ""
    errors: list[dict[str, Any]] = []
    recovered = False
    for attempt in range(1, max_generation_attempts + 1):
        try:
            raw_response = call()
            parsed, restarted = _extract_zero_shot_object(raw_response)
            recovered = recovered or restarted
            if isinstance(parsed, dict):
                (doc_dir / f"{response_prefix}.attempt_{attempt}.txt").write_text(raw_response, encoding="utf-8")
                return {
                    "parsed": parsed,
                    "raw_response": raw_response,
                    "call_count": attempt,
                    "attempt_errors": errors,
                    "recovered_from_restart": recovered,
                    "error": "",
                }
            attempt_error = "Model response did not contain a valid JSON object."
        except Exception as exc:  # noqa: BLE001 - unchanged blind retry
            raw_response = ""
            attempt_error = f"{type(exc).__name__}: {exc}"
        errors.append({"attempt": attempt, "error": attempt_error})
        (doc_dir / f"{response_prefix}.attempt_{attempt}.txt").write_text(raw_response, encoding="utf-8")
        action = "retrying unchanged request" if attempt < max_generation_attempts else "attempts exhausted"
        print(
            f"[direct_baseline] document={source_name} stage={response_prefix} "
            f"attempt={attempt}/{max_generation_attempts} failed: {attempt_error}; {action}"
        )
    return {
        "parsed": None,
        "raw_response": raw_response,
        "call_count": max_generation_attempts,
        "attempt_errors": errors,
        "recovered_from_restart": recovered,
        "error": f"No valid JSON object after {max_generation_attempts} unchanged generation attempt(s).",
    }


def _example_identity(examples: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], str]:
    normalized = []
    identity_rows = []
    for example in examples:
        pdf = Path(example["pdf"]).expanduser().resolve(strict=True)
        extraction = example.get("extraction")
        if not isinstance(extraction, dict):
            raise ValueError(f"Few-shot example extraction must be a JSON object: {pdf}")
        pdf_sha = _sha256_bytes(pdf.read_bytes())
        extraction_sha = _sha256_text(_canonical_json(extraction))
        normalized.append({**example, "pdf": pdf, "extraction": extraction})
        identity_rows.append({"pdf_sha256": pdf_sha, "extraction_sha256": extraction_sha})
    return normalized, _sha256_text(_canonical_json(identity_rows))


def run_few_shot_document(
    *,
    llm: Any,
    source_file: str | Path,
    schema: dict[str, Any],
    examples: list[dict[str, Any]],
    output_root: str | Path,
    api_type: str,
    model: str,
    skip_completed: bool = False,
    max_generation_attempts: int = 3,
) -> dict[str, Any]:
    source = Path(source_file).expanduser().resolve(strict=True)
    normalized, demonstration_set_sha256 = _example_identity(examples)
    source_sha256 = _sha256_bytes(source.read_bytes())
    if any(_sha256_bytes(Path(example["pdf"]).read_bytes()) == source_sha256 for example in normalized):
        raise ValueError(f"Target PDF is also present in few-shot examples: {source}")
    doc_dir = Path(output_root).expanduser().resolve() / "extract_review" / "target_documents" / _safe_stem(source)
    doc_dir.mkdir(parents=True, exist_ok=True)
    prompt = build_few_shot_prompt(schema, normalized)
    identity = _run_identity(
        source_sha256=source_sha256,
        schema=schema,
        prompt=prompt,
        api_type=api_type,
        model=model,
        baseline="direct_few_shot",
        extra={"demonstration_set_sha256": demonstration_set_sha256},
    )
    if skip_completed and _can_reuse(doc_dir, identity):
        return {"source_file": str(source), "output_dir": str(doc_dir), "status": "reused", "usage": _usage_snapshot(llm)}
    (doc_dir / "reviewed_extraction.json").unlink(missing_ok=True)
    started_at = datetime.now(timezone.utc).isoformat()
    example_refs = [llm.upload_pdf_and_wait(str(example["pdf"])) for example in normalized]
    target_ref = llm.upload_pdf_and_wait(str(source))
    generated = _generate_json_with_retries(
        call=lambda: llm.generate_with_files(
            [*example_refs, target_ref], prompt, system_prompt=SYSTEM_PROMPT, json_mode=True, strict_json_mode=True
        ),
        doc_dir=doc_dir,
        source_name=source.name,
        response_prefix="model_response",
        max_generation_attempts=max_generation_attempts,
    )
    (doc_dir / "model_response.txt").write_text(generated["raw_response"], encoding="utf-8")
    status = "failed" if generated["error"] else "completed"
    if status == "completed":
        _write_json(doc_dir / "reviewed_extraction.json", generated["parsed"])
    sidecar = {
        "source_file": str(source),
        **identity,
        "status": status,
        "demonstration_count": len(normalized),
        "generation_call_count": generated["call_count"],
        "max_generation_attempts": max_generation_attempts,
        "attempt_errors": generated["attempt_errors"],
        "response_recovered_from_restart": generated["recovered_from_restart"],
        "started_at": started_at,
        "completed_at": datetime.now(timezone.utc).isoformat(),
        "sections": {},
    }
    if generated["error"]:
        sidecar["document_error"] = generated["error"]
    _write_json(doc_dir / "evaluation_log.json", sidecar)
    return {
        "source_file": str(source), "output_dir": str(doc_dir), "status": status,
        "error": generated["error"], "generation_call_count": generated["call_count"],
        "semantic_call_count": 1, "usage": _usage_snapshot(llm),
    }


def run_self_refine_document(
    *,
    llm: Any,
    source_file: str | Path,
    schema: dict[str, Any],
    output_root: str | Path,
    api_type: str,
    model: str,
    skip_completed: bool = False,
    max_generation_attempts: int = 3,
) -> dict[str, Any]:
    source = Path(source_file).expanduser().resolve(strict=True)
    source_sha256 = _sha256_bytes(source.read_bytes())
    doc_dir = Path(output_root).expanduser().resolve() / "extract_review" / "target_documents" / _safe_stem(source)
    doc_dir.mkdir(parents=True, exist_ok=True)
    draft_prompt = build_zero_shot_prompt(schema)
    contract_prompt = draft_prompt + "\n\nSELF_REFINE_STAGE:\n" + build_self_refine_prompt(schema, {"<draft>": "runtime"})
    identity = _run_identity(
        source_sha256=source_sha256,
        schema=schema,
        prompt=contract_prompt,
        api_type=api_type,
        model=model,
        baseline="direct_self_refine",
    )
    if skip_completed and _can_reuse(doc_dir, identity):
        return {"source_file": str(source), "output_dir": str(doc_dir), "status": "reused", "usage": _usage_snapshot(llm)}
    (doc_dir / "reviewed_extraction.json").unlink(missing_ok=True)
    started_at = datetime.now(timezone.utc).isoformat()
    file_ref = llm.upload_pdf_and_wait(str(source))
    draft_result = _generate_json_with_retries(
        call=lambda: llm.generate_with_file(
            file_ref, draft_prompt, system_prompt=SYSTEM_PROMPT, json_mode=True, strict_json_mode=True
        ),
        doc_dir=doc_dir,
        source_name=source.name,
        response_prefix="draft_response",
        max_generation_attempts=max_generation_attempts,
    )
    draft = draft_result["parsed"]
    refine_result: dict[str, Any] | None = None
    if isinstance(draft, dict):
        _write_json(doc_dir / "draft_extraction.json", draft)
        refine_prompt = build_self_refine_prompt(schema, draft)
        refine_result = _generate_json_with_retries(
            call=lambda: llm.generate_with_file(
                file_ref, refine_prompt, system_prompt=SYSTEM_PROMPT, json_mode=True, strict_json_mode=True
            ),
            doc_dir=doc_dir,
            source_name=source.name,
            response_prefix="refine_response",
            max_generation_attempts=max_generation_attempts,
        )
    final_result = refine_result or draft_result
    final = refine_result.get("parsed") if refine_result else None
    status = "completed" if isinstance(final, dict) else "failed"
    raw_final = refine_result["raw_response"] if refine_result else draft_result["raw_response"]
    (doc_dir / "model_response.txt").write_text(raw_final, encoding="utf-8")
    if status == "completed":
        _write_json(doc_dir / "reviewed_extraction.json", final)
    call_count = draft_result["call_count"] + (refine_result["call_count"] if refine_result else 0)
    error = "" if status == "completed" else final_result["error"]
    sidecar = {
        "source_file": str(source),
        **identity,
        "status": status,
        "semantic_call_count": 2 if refine_result else 1,
        "generation_call_count": call_count,
        "max_generation_attempts_per_stage": max_generation_attempts,
        "draft_attempt_errors": draft_result["attempt_errors"],
        "refine_attempt_errors": refine_result["attempt_errors"] if refine_result else [],
        "started_at": started_at,
        "completed_at": datetime.now(timezone.utc).isoformat(),
        "sections": {},
    }
    if error:
        sidecar["document_error"] = error
    _write_json(doc_dir / "evaluation_log.json", sidecar)
    return {
        "source_file": str(source), "output_dir": str(doc_dir), "status": status, "error": error,
        "generation_call_count": call_count, "semantic_call_count": 2 if refine_result else 1,
        "usage": _usage_snapshot(llm),
    }


def run_zero_shot_document(
    *,
    llm: Any,
    source_file: str | Path,
    schema: dict[str, Any],
    output_root: str | Path,
    api_type: str,
    model: str,
    skip_completed: bool = False,
    max_generation_attempts: int = 3,
    prompt_style: str = "minimal",
    system_prompt: str = SYSTEM_PROMPT,
) -> dict[str, Any]:
    """Run one direct extraction and persist the unified-evaluator sidecars."""
    source = Path(source_file).expanduser().resolve(strict=True)
    if max_generation_attempts < 1:
        raise ValueError("max_generation_attempts must be >= 1")
    if source.suffix.lower() != ".pdf":
        raise ValueError(f"Direct zero-shot input must be a PDF: {source}")
    output_root = Path(output_root).expanduser().resolve()
    doc_dir = output_root / "extract_review" / "target_documents" / _safe_stem(source)
    doc_dir.mkdir(parents=True, exist_ok=True)

    source_sha256 = _sha256_bytes(source.read_bytes())
    prompt = build_zero_shot_prompt(schema, prompt_style=prompt_style)
    identity = _run_identity(
        source_sha256=source_sha256,
        schema=schema,
        prompt=prompt,
        api_type=api_type,
        model=model,
        system_prompt=system_prompt,
    )
    if skip_completed and _can_reuse(doc_dir, identity):
        return {
            "source_file": str(source),
            "output_dir": str(doc_dir),
            "status": "reused",
            "usage": _usage_snapshot(llm),
        }
    if skip_completed and _recover_matching_failed_response(doc_dir, identity):
        return {
            "source_file": str(source),
            "output_dir": str(doc_dir),
            "status": "reused",
            "recovered_failed_response": True,
            "usage": _usage_snapshot(llm),
        }

    # A stale extraction must never survive a failed replacement generation.
    (doc_dir / "reviewed_extraction.json").unlink(missing_ok=True)
    started_at = datetime.now(timezone.utc).isoformat()
    raw_response = ""
    error = ""
    generation_call_count = 0
    response_recovered_from_restart = False
    attempt_errors: list[dict[str, Any]] = []
    try:
        file_ref = llm.upload_pdf_and_wait(str(source))
        for attempt in range(1, max_generation_attempts + 1):
            generation_call_count += 1
            try:
                raw_response = llm.generate_with_file(
                    file_ref,
                    prompt,
                    system_prompt=system_prompt,
                    json_mode=True,
                    strict_json_mode=True,
                )
                parsed, restarted = _extract_zero_shot_object(raw_response)
                response_recovered_from_restart = response_recovered_from_restart or restarted
                if isinstance(parsed, dict):
                    _write_json(doc_dir / "reviewed_extraction.json", parsed)
                    error = ""
                    (doc_dir / f"model_response.attempt_{attempt}.txt").write_text(raw_response, encoding="utf-8")
                    break
                attempt_error = "Model response did not contain a valid JSON object."
            except Exception as exc:  # noqa: BLE001 - blind retry uses the unchanged request
                attempt_error = f"{type(exc).__name__}: {exc}"
                raw_response = ""
            attempt_errors.append({"attempt": attempt, "error": attempt_error})
            (doc_dir / f"model_response.attempt_{attempt}.txt").write_text(raw_response, encoding="utf-8")
            action = "retrying unchanged request" if attempt < max_generation_attempts else "attempts exhausted"
            print(
                f"[direct_zs] document={source.name} attempt={attempt}/{max_generation_attempts} "
                f"failed: {attempt_error}; {action}"
            )
        else:
            error = (
                f"No valid JSON object after {max_generation_attempts} unchanged generation attempt(s); "
                "no repair feedback was supplied."
            )
    except Exception as exc:  # noqa: BLE001 - persist per-document failure and continue the batch
        error = f"{type(exc).__name__}: {exc}"

    (doc_dir / "model_response.txt").write_text(raw_response, encoding="utf-8")
    status = "failed" if error else "completed"
    sidecar: dict[str, Any] = {
        "source_file": str(source),
        **identity,
        "status": status,
        "generation_call_count": generation_call_count,
        "max_generation_attempts": max_generation_attempts,
        "attempt_errors": attempt_errors,
        "response_recovered_from_restart": response_recovered_from_restart,
        "started_at": started_at,
        "completed_at": datetime.now(timezone.utc).isoformat(),
        "sections": {},
    }
    if error:
        sidecar["document_error"] = error
    _write_json(doc_dir / "evaluation_log.json", sidecar)
    return {
        "source_file": str(source),
        "output_dir": str(doc_dir),
        "status": status,
        "error": error,
        "generation_call_count": generation_call_count,
        "semantic_call_count": 1,
        "usage": _usage_snapshot(llm),
    }


def _direct_api_config(config: Any) -> APIConfig:
    """Use the extraction-stage model while requiring native JSON output."""
    api = deepcopy(config.extract_review.api or config.api)
    if api.api_type == "openai" and not api.use_responses_file_input:
        raise ValueError(
            "Direct zero-shot with an attached PDF requires api.use_responses_file_input=true "
            "for OpenAI-compatible providers."
        )
    api.use_json_mode = True
    return api


def _collect_pdfs(pdf_dir: Path, pattern: str) -> list[Path]:
    if not pdf_dir.is_dir():
        raise FileNotFoundError(f"PDF directory does not exist: {pdf_dir}")
    files = sorted(
        (path.resolve() for path in pdf_dir.glob(pattern) if path.is_file() and path.suffix.lower() == ".pdf"),
        key=lambda path: path.name.lower(),
    )
    if not files:
        raise FileNotFoundError(f"No PDF files matched {pattern!r} under {pdf_dir}")
    return files


def run_batch(
    *,
    pdf_files: list[Path],
    schema: dict[str, Any],
    output_root: Path,
    api: APIConfig,
    max_workers: int,
    skip_completed: bool,
    max_generation_attempts: int = 3,
    llm_factory: Callable[[], Any] | None = None,
    mode: str = "zero-shot",
    examples: list[dict[str, Any]] | None = None,
    ledger_path: Path | None = None,
    run_id: str = "",
    zero_shot_prompt_style: str = "minimal",
    zero_shot_system_prompt: str = ZERO_SHOT_SYSTEM_PROMPT,
) -> list[dict[str, Any]]:
    factory = llm_factory or (lambda: LLMClient(api))

    def run_one(pdf: Path) -> dict[str, Any]:
        llm = factory()
        common = {
            "llm": llm, "source_file": pdf, "schema": schema, "output_root": output_root,
            "api_type": api.api_type, "model": api.model, "skip_completed": skip_completed,
            "max_generation_attempts": max_generation_attempts,
        }
        if mode == "few-shot":
            target_examples = select_few_shot_examples_for_target(pdf, examples or [])
            validate_few_shot_example_count(target_examples)
            if len(target_examples) != len(examples or []):
                print(
                    f"[direct_fs] document={pdf.name} demonstrations={len(target_examples)} "
                    "leave_one_out=true"
                )
            result = run_few_shot_document(**common, examples=target_examples)
        elif mode == "self-refine":
            result = run_self_refine_document(**common)
        else:
            result = run_zero_shot_document(
                **common,
                prompt_style=zero_shot_prompt_style,
                system_prompt=zero_shot_system_prompt,
            )
        if ledger_path is not None:
            usage = result.get("usage") if isinstance(result.get("usage"), dict) else {}
            _append_usage_ledger(
                ledger_path,
                {
                    "run_id": run_id,
                    "recorded_at": datetime.now(timezone.utc).isoformat(),
                    "baseline": MODE_BASELINES.get(mode, mode),
                    "mode": mode,
                    "document": pdf.name,
                    "source_file": str(pdf.resolve()),
                    "status": result.get("status", ""),
                    "semantic_call_count": int(result.get("semantic_call_count", 0) or 0),
                    "generation_call_count": int(result.get("generation_call_count", 0) or 0),
                    "calls": int(usage.get("calls", 0) or 0),
                    "input_tokens": int(usage.get("input_tokens", 0) or 0),
                    "output_tokens": int(usage.get("output_tokens", 0) or 0),
                    "total_tokens": int(usage.get("total_tokens", 0) or 0),
                    "usage_records": usage.get("records", []),
                },
            )
        return result

    if max_workers == 1:
        return [run_one(pdf) for pdf in pdf_files]
    indexed: dict[Any, int] = {}
    results: list[dict[str, Any] | None] = [None] * len(pdf_files)
    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        for index, pdf in enumerate(pdf_files):
            indexed[executor.submit(run_one, pdf)] = index
        for future in as_completed(indexed):
            results[indexed[future]] = future.result()
    return [result for result in results if result is not None]


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run Direct zero-shot, few-shot, or self-refine baselines."
    )
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--mode", choices=["zero-shot", "few-shot", "self-refine"], default="zero-shot")
    parser.add_argument(
        "--examples-file",
        default="",
        help="Few-shot PDF/output manifest; required only for --mode few-shot.",
    )
    parser.add_argument("--schema", required=True, help="Fixed schema JSON used for every target PDF.")
    parser.add_argument("--pdf-dir", help="Target PDF directory; defaults to extract_review.target_input.path.")
    parser.add_argument("--pdf-pattern", help="PDF glob; defaults to extract_review.target_input.pattern.")
    parser.add_argument("--output-dir", required=True, help="Variant root, conventionally .../direct_zs.")
    parser.add_argument(
        "--zero-shot-prompt-style",
        choices=["standard", "minimal"],
        default="minimal",
        help="Prompt used by --mode zero-shot; minimal contains only the task, JSON request, and schema.",
    )
    parser.add_argument(
        "--system-prompt",
        default=ZERO_SHOT_SYSTEM_PROMPT,
        help="System prompt for --mode zero-shot. Use the short task goal for Direct-ZS-AgentCAT.",
    )
    parser.add_argument("--max-workers", type=int, default=None)
    parser.add_argument(
        "--max-generation-attempts",
        type=int,
        default=3,
        help="Maximum unchanged generation attempts per failed document (default: 3).",
    )
    parser.add_argument("--skip-completed-documents", action="store_true")
    parser.add_argument(
        "--log-file",
        default="",
        help="Realtime console log path. Defaults to <output-dir>/log.txt.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    output_root = Path(args.output_dir).expanduser().resolve()
    log_path = Path(args.log_file).expanduser().resolve() if args.log_file.strip() else output_root / "log.txt"
    label = {"zero-shot": "direct_zs", "few-shot": "direct_fs", "self-refine": "direct_self_refine"}[args.mode]
    with _ConsoleLogger(output_root, log_path, label=label):
        return _run_main(args, output_root)


def _run_main(args: argparse.Namespace, output_root: Path) -> int:
    config = load_paper_extract_config(args.config)
    api = _direct_api_config(config)
    schema_path = Path(args.schema).expanduser().resolve(strict=True)
    schema = _read_json_object(schema_path)
    if schema is None:
        raise ValueError(f"Schema must contain one JSON object: {schema_path}")

    pdf_dir = Path(args.pdf_dir or config.extract_review.target_input.path).expanduser().resolve()
    pattern = args.pdf_pattern or config.extract_review.target_input.pattern
    pdf_files = _collect_pdfs(pdf_dir, pattern)
    examples: list[dict[str, Any]] = []
    if args.mode == "few-shot":
        if not args.examples_file.strip():
            raise ValueError("--examples-file is required for --mode few-shot")
        examples = load_few_shot_examples(args.examples_file)
        validate_few_shot_example_count(examples)
    elif args.examples_file.strip():
        raise ValueError("--examples-file is only valid with --mode few-shot")
    _write_json(output_root / "schema.json", schema)

    max_workers = args.max_workers or config.extract_review.max_workers
    if max_workers < 1:
        raise ValueError("--max-workers must be >= 1")
    if args.max_generation_attempts < 1:
        raise ValueError("--max-generation-attempts must be >= 1")
    label = {"zero-shot": "direct_zs", "few-shot": "direct_fs", "self-refine": "direct_self_refine"}[args.mode]
    print(
        f"[{label}] documents={len(pdf_files)} model={api.model} "
        f"workers={max_workers} max_generation_attempts={args.max_generation_attempts} output={output_root}"
    )
    LLMClient.reset_usage()
    results = run_batch(
        pdf_files=pdf_files,
        schema=schema,
        output_root=output_root,
        api=api,
        max_workers=max_workers,
        skip_completed=args.skip_completed_documents,
        max_generation_attempts=args.max_generation_attempts,
        mode=args.mode,
        examples=examples,
        ledger_path=output_root / "usage_records.jsonl",
        run_id=uuid.uuid4().hex,
        zero_shot_prompt_style=args.zero_shot_prompt_style,
        zero_shot_system_prompt=args.system_prompt,
    )
    for result in results:
        detail = f" error={result['error']}" if result.get("error") else ""
        if result.get("recovered_failed_response"):
            detail += " recovered_failed_response=true"
        print(f"[{label}] document={Path(result['source_file']).name} status={result['status']}{detail}")
    counts = {name: sum(result["status"] == name for result in results) for name in ("completed", "reused", "failed")}
    summary = {
        "baseline": MODE_BASELINES[args.mode],
        "mode": args.mode,
        "status": "failed" if counts["failed"] else "completed",
        "schema_file": str(schema_path),
        "schema_sha256": _sha256_text(_canonical_json(schema)),
        "pdf_dir": str(pdf_dir),
        "pdf_pattern": pattern,
        "api_type": api.api_type,
        "model": api.model,
        "zero_shot_prompt_style": args.zero_shot_prompt_style,
        "system_prompt": args.system_prompt if args.mode == "zero-shot" else "",
        "max_generation_attempts": args.max_generation_attempts,
        "document_count": len(results),
        "counts": counts,
        "usage": {
            key: sum(int((result.get("usage") or {}).get(key, 0) or 0) for result in results)
            for key in ("calls", "input_tokens", "output_tokens", "total_tokens")
        },
        "documents": results,
    }
    _write_json(output_root / "run_summary.json", summary)
    print(f"[{label}] completed={counts['completed']} reused={counts['reused']} failed={counts['failed']}")
    return 1 if counts["failed"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
