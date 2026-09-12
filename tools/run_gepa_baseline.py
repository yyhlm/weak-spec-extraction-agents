"""Run an official-GEPA extraction-prompt baseline under a fixed rollout budget."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from copy import deepcopy
from pathlib import Path
from typing import Any, Mapping, Sequence

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import gepa
from gepa.core.adapter import EvaluationBatch

from paper_extract_agent.assets import call_with_supported_kwargs, generate_text
from paper_extract_agent.config import load_paper_extract_config
from paper_extract_agent.extract_review_optimizer import (
    _extract_and_review_one_file,
    _judge_extract_review_single,
    _run_document_batch,
)
from paper_extract_agent.json_utils import _parse_score
from paper_extract_agent.llm import LLMClient, UsageTracker
from paper_extract_agent.pipeline import _make_substage_llms


PROMPT_KEYS = ("candidate_prompt", "resolve_prompt", "review_prompt")
GEPA_STATE_DIRNAME = "gepa_state_valid_v1"


def console_safe_text(value: Any, encoding: str | None = None) -> str:
    text = str(value)
    target_encoding = encoding or getattr(sys.stdout, "encoding", None) or "utf-8"
    return text.encode(target_encoding, errors="backslashreplace").decode(target_encoding)


class Utf8GEPALogger:
    """Append GEPA messages as UTF-8 while keeping legacy Windows consoles safe."""

    def __init__(self, path: Path):
        self.path = path
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def log(self, message: str) -> None:
        text = str(message)
        print(console_safe_text(text))
        with self.path.open("a", encoding="utf-8", newline="") as stream:
            stream.write(text + "\n")


def call_gepa_optimize_compatibly(optimize: Any, **kwargs: Any) -> Any:
    """Call the installed GEPA API without passing version-specific kwargs it lacks."""
    return call_with_supported_kwargs(optimize, **kwargs)


def pdf_processing_options(config: Any) -> tuple[int, bool]:
    """Read PDF processing settings from the top-level agent configuration."""
    return int(config.pdf_text_min_chars), bool(config.pdf_ocr_enabled)


def build_weak_initialization(
    schema: dict[str, Any] | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Return a fixed domain-independent schema and minimal execution policy."""
    if schema is None:
        schema = {
            "extracted_information": {
                "type": "object",
                "required": False,
                "description": "Information from the document that is relevant to the user goal.",
                "properties": {
                    "records": {
                        "type": "array",
                        "required": False,
                        "description": "Document-supported information relevant to the user goal.",
                        "items": {
                            "type": "object",
                            "properties": {
                                "topic": {"type": "string", "required": False},
                                "information": {"type": "string", "required": False},
                                "source_evidence": {"type": "string", "required": False},
                            },
                        },
                    }
                },
            }
        }
    assets = {
        "stage_name": "extract_review",
        "initial_prompts": {
            "candidate_prompt": (
                "Collect document-supported evidence relevant to the user goal and the provided schema. "
                "Return JSON only."
            ),
            "resolve_prompt": (
                "Use only the collected evidence to populate the provided schema. "
                "Do not infer unsupported information. Return JSON only."
            ),
            "review_prompt": (
                "Compare the extraction with the document and correct unsupported or missing information "
                "without changing the schema. Return JSON only."
            ),
        },
        "judge_rubric": (
            "Score the extraction from 0 to 10 for relevance to the user goal, factual support from the "
            "document, completeness, and compliance with the provided schema. Identify concrete errors "
            "and omissions. Return JSON containing an overall_score and concise feedback."
        ),
        "output_contract": {
            "final_artifact": "reviewed_extraction.json",
            "contract_source": "built_in_weak_schema",
            "top_level_keys": list(schema),
        },
    }
    return schema, assets


def metric_call_budget(update_rounds: int, update_documents: int, selection_documents: int) -> int:
    """Budget seed plus one full six-document evaluation per candidate update."""
    if min(update_rounds, update_documents, selection_documents) < 0:
        raise ValueError("budget inputs must be non-negative")
    return (update_rounds + 1) * (update_documents + selection_documents)


def seed_candidate_from_assets(assets: dict[str, Any]) -> dict[str, str]:
    prompts = assets.get("initial_prompts") or {}
    candidate = {key: str(prompts.get(key) or "").strip() for key in PROMPT_KEYS}
    missing = [key for key, value in candidate.items() if not value]
    if missing:
        raise ValueError(f"seed assets missing extraction prompt(s): {missing}")
    return candidate


def _read_json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"expected a JSON object: {path}")
    return value


def resolve_initialization(
    initialization: str,
    schema_arg: str | None,
    seed_assets_arg: str | None,
) -> tuple[dict[str, Any], dict[str, Any], str, str]:
    if initialization == "weak":
        if seed_assets_arg:
            raise ValueError("--initialization weak must not be combined with --seed-assets")
        if schema_arg:
            schema_path = Path(schema_arg).resolve(strict=True)
            schema = _read_json(schema_path)
            schema_source = str(schema_path)
        else:
            schema = None
            schema_source = "built_in_weak_schema"
        resolved_schema, assets = build_weak_initialization(schema)
        return resolved_schema, assets, schema_source, "built_in_weak_assets"

    if not schema_arg or not seed_assets_arg:
        raise ValueError("--initialization files requires both --schema and --seed-assets")
    schema_path = Path(schema_arg).resolve(strict=True)
    seed_assets_path = Path(seed_assets_arg).resolve(strict=True)
    return (
        _read_json(schema_path),
        _read_json(seed_assets_path),
        str(schema_path),
        str(seed_assets_path),
    )


def _candidate_id(candidate: dict[str, str]) -> str:
    payload = json.dumps(candidate, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]


class ExtractionGEPAAdapter:
    """Official GEPA adapter for the existing candidate-resolve-review program."""

    propose_new_texts = None

    def __init__(self, *, config: Any, schema: dict[str, Any], seed_assets: dict[str, Any], run_root: Path):
        self.config = config
        self.schema = schema
        self.seed_assets = deepcopy(seed_assets)
        self.run_root = run_root
        self.usage_tracker = UsageTracker()
        api = config.extract_review.api or config.api
        self.llm = LLMClient(api, usage_tracker=self.usage_tracker)
        self.substage_llms = _make_substage_llms(config.extract_review.substage_apis, self.usage_tracker)

    def _assets(self, candidate: dict[str, str]) -> dict[str, Any]:
        assets = deepcopy(self.seed_assets)
        assets["initial_prompts"] = {key: candidate[key] for key in PROMPT_KEYS}
        return assets

    def evaluate(
        self,
        batch: list[dict[str, str]],
        candidate: dict[str, str],
        capture_traces: bool = False,
    ) -> EvaluationBatch[dict[str, Any], dict[str, Any]]:
        assets = self._assets(candidate)
        candidate_root = self.run_root / "rollouts" / _candidate_id(candidate)
        pdf_text_min_chars, pdf_ocr_enabled = pdf_processing_options(self.config)
        outputs: list[dict[str, Any]] = []
        scores: list[float] = []
        trajectories: list[dict[str, Any]] = []
        for index, item in enumerate(batch, start=1):
            source = Path(item["source_file"])
            split = item.get("split", "metric")
            try:
                document = _extract_and_review_one_file(
                    goal=self.config.goal,
                    llm=self.llm,
                    stage_dir=candidate_root,
                    documents_dir_name=split,
                    schema=self.schema,
                    assets=assets,
                    target_file=source,
                    review_max_retries=self.config.extract_review.review_max_retries,
                    use_pdf_upload=self.config.extract_review.use_pdf_upload,
                    pdf_text_min_chars=pdf_text_min_chars,
                    pdf_ocr_enabled=pdf_ocr_enabled,
                    section_max_workers=self.config.extract_review.section_max_workers,
                    substage_llms=self.substage_llms,
                    document_index=index,
                    document_total=len(batch),
                )
                feedback = _judge_extract_review_single(
                    self.config.goal,
                    self.substage_llms.get("judge", self.llm),
                    assets,
                    self.schema,
                    document,
                    self.config.extract_review.textgrad_artifact_mode,
                )
                score = max(0.0, min(10.0, float(_parse_score(feedback)))) / 10.0
                output = document["reviewed_extraction"]
            except Exception as exc:  # GEPA requires per-instance failures, not systemic raises.
                feedback = f"Rollout failed: {type(exc).__name__}: {exc}"
                score = 0.0
                output = {"error": feedback}
            outputs.append(output)
            scores.append(score)
            if capture_traces:
                serialized = json.dumps(output, ensure_ascii=False, default=str)
                trajectories.append(
                    {
                        "document": source.name,
                        "output": serialized[:12000],
                        "feedback": feedback[:6000],
                        "score": score,
                    }
                )
        return EvaluationBatch(
            outputs=outputs,
            scores=scores,
            trajectories=trajectories if capture_traces else None,
            num_metric_calls=len(batch),
        )

    def make_reflective_dataset(
        self,
        candidate: dict[str, str],
        eval_batch: EvaluationBatch[dict[str, Any], dict[str, Any]],
        components_to_update: list[str],
    ) -> Mapping[str, Sequence[Mapping[str, Any]]]:
        traces = eval_batch.trajectories or []
        records = [
            {
                "Inputs": {"document": trace["document"]},
                "Generated Outputs": trace["output"],
                "Feedback": trace["feedback"],
                "score": trace["score"],
            }
            for trace in traces
        ]
        return {component: records for component in components_to_update}


def _reflection_lm(client: LLMClient):
    def call(prompt: str | list[dict[str, Any]]) -> str:
        text = prompt if isinstance(prompt, str) else json.dumps(prompt, ensure_ascii=False)
        return generate_text(client, text, system_prompt="", json_mode=False)

    return call


def _files(paths: list[str]) -> list[Path]:
    files = [Path(path).resolve(strict=True) for path in paths]
    if not files:
        raise ValueError("configured document set is empty")
    return files


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Budget-matched official GEPA extraction-prompt baseline.")
    parser.add_argument("--config", required=True)
    parser.add_argument("--goal", required=True)
    parser.add_argument(
        "--initialization",
        choices=["files", "weak"],
        default="files",
        help="Use explicit schema/assets files or the built-in domain-independent weak initialization.",
    )
    parser.add_argument("--schema")
    parser.add_argument("--seed-assets")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--update-rounds", type=int, default=5)
    parser.add_argument("--max-workers", type=int, default=1)
    parser.add_argument("--skip-completed-documents", action="store_true")
    parser.add_argument("--seed", type=int, default=0)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    config = load_paper_extract_config(args.config)
    config.goal = args.goal
    schema, seed_assets, schema_source, seed_assets_source = resolve_initialization(
        args.initialization,
        args.schema,
        args.seed_assets,
    )
    seed_candidate = seed_candidate_from_assets(seed_assets)
    output_root = Path(args.output_dir).resolve()
    output_root.mkdir(parents=True, exist_ok=True)
    (output_root / "schema.json").write_text(json.dumps(schema, ensure_ascii=False, indent=2), encoding="utf-8")

    update_files = _files(config.extract_review.sample_pdfs)
    selection_files = _files(config.extract_review.validation_pdfs)
    trainset = [{"source_file": str(path), "split": "update"} for path in update_files]
    valset = [{"source_file": str(path), "split": "selection"} for path in selection_files]
    budget = metric_call_budget(args.update_rounds, len(update_files), len(selection_files))
    adapter = ExtractionGEPAAdapter(config=config, schema=schema, seed_assets=seed_assets, run_root=output_root / "gepa")
    reflection_client = adapter.substage_llms.get("textgrad", adapter.llm)

    result = call_gepa_optimize_compatibly(
        gepa.optimize,
        seed_candidate=seed_candidate,
        trainset=trainset,
        valset=valset,
        adapter=adapter,
        reflection_lm=_reflection_lm(reflection_client),
        module_selector="all",
        use_merge=False,
        max_metric_calls=budget,
        reflection_minibatch_size=len(update_files),
        candidate_selection_strategy="pareto",
        logger=Utf8GEPALogger(output_root / GEPA_STATE_DIRNAME / "run_log_utf8.txt"),
        run_dir=str(output_root / GEPA_STATE_DIRNAME),
        write_agent_state=True,
        cache_evaluation=True,
        seed=args.seed,
    )
    best_candidate = result.best_candidate
    if not isinstance(best_candidate, dict):
        raise RuntimeError("GEPA returned a non-mapping candidate")
    best_assets = deepcopy(seed_assets)
    best_assets["initial_prompts"] = {key: str(best_candidate[key]) for key in PROMPT_KEYS}
    best_dir = output_root / "extract_review" / "best"
    best_dir.mkdir(parents=True, exist_ok=True)
    (best_dir / "assets.json").write_text(json.dumps(best_assets, ensure_ascii=False, indent=2), encoding="utf-8")

    target_root = Path(config.extract_review.target_input.path)
    target_files = sorted(target_root.glob(config.extract_review.target_input.pattern), key=lambda path: path.name.casefold())
    pdf_text_min_chars, pdf_ocr_enabled = pdf_processing_options(config)
    _run_document_batch(
        goal=config.goal,
        llm=adapter.llm,
        stage_dir=output_root,
        documents_dir_name="extract_review/target_documents",
        schema=schema,
        assets=best_assets,
        target_files=target_files,
        review_max_retries=config.extract_review.review_max_retries,
        max_workers=args.max_workers,
        section_max_workers=config.extract_review.section_max_workers,
        use_pdf_upload=config.extract_review.use_pdf_upload,
        pdf_text_min_chars=pdf_text_min_chars,
        pdf_ocr_enabled=pdf_ocr_enabled,
        substage_llms=adapter.substage_llms,
        skip_completed_documents=args.skip_completed_documents,
    )
    summary = {
        "baseline": "gepa_weak_budget_matched" if args.initialization == "weak" else "gepa_budget_matched",
        "initialization": args.initialization,
        "official_gepa_version": getattr(gepa, "__version__", "unknown"),
        "update_rounds": args.update_rounds,
        "update_documents": len(update_files),
        "selection_documents": len(selection_files),
        "max_metric_calls": budget,
        "actual_metric_calls": result.total_metric_calls,
        "optimized_components": list(PROMPT_KEYS),
        "schema_source": schema_source,
        "seed_assets_source": seed_assets_source,
        "gepa_state_dir": str(output_root / GEPA_STATE_DIRNAME),
        "best_candidate": best_candidate,
        "usage": adapter.usage_tracker.snapshot(),
    }
    (output_root / "run_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({key: value for key, value in summary.items() if key != "best_candidate"}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
