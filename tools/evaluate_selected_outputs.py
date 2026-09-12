"""Evaluate selected ablation outputs with one unified external judge.

This is stricter than the broad artifact crawler: every variant is judged with
the same prompt, the same rubric, and explicit selected output paths.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
import socket
import tempfile
import sys
import threading
import time
import urllib.error
import urllib.request
import yaml
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from paper_extract_agent.assets import generate_text  # noqa: E402
from paper_extract_agent.config import APIConfig, load_paper_extract_config  # noqa: E402
from paper_extract_agent.json_utils import extract_json_object  # noqa: E402
from paper_extract_agent.llm import LLMClient  # noqa: E402
from paper_extract_agent.pdf_text import read_document_text  # noqa: E402


DEFAULT_VARIANTS = {
    "gepa_weak_budget_matched": {
        "schema": "gepa_weak_budget_matched/schema.json",
        "extractions": "gepa_weak_budget_matched/extract_review/target_documents",
    },
    "gepa_budget_matched": {
        "schema": "gepa_budget_matched/schema.json",
        "extractions": "gepa_budget_matched/extract_review/target_documents",
    },
    "textgrad_adaptive_off_best_best": {
        "schema": "textgrad_adaptive_off/plan_evo/best/schema.json",
        "extractions": "textgrad_adaptive_off/extract_review/best/best/target_documents",
    },
    "direct_zs_agentcat": {
        "schema": "direct_zs_agentcat/schema.json",
        "extractions": "direct_zs_agentcat/extract_review/target_documents",
    },
    "direct_fs": {
        "schema": "direct_fs/schema.json",
        "extractions": "direct_fs/extract_review/target_documents",
    },
    "direct_self_refine": {
        "schema": "direct_self_refine/schema.json",
        "extractions": "direct_self_refine/extract_review/target_documents",
    },
    "direct_zs": {
        "schema": "direct_zs/schema.json",
        "extractions": "direct_zs/extract_review/target_documents",
    },
    "notextgrad": {
        "schema": "notextgrad/plan_evo/final/schema.json",
        "extractions": "notextgrad/extract_review/target_documents",
    },
    "fixedprompt": {
        # Old-project fixed-prompt baseline (no TextGrad, own seed_assets).
        # Output layout mirrors notextgrad: single final schema + documents dir.
        "schema": "fixedprompt/plan_evo/final/schema.json",
        "extractions": "fixedprompt/extract_review/target_documents",
    },
    "fixedprompt_long": {
        # Same old fixed prompts but with the old long-form goal.
        "schema": "fixedprompt_long/plan_evo/final/schema.json",
        "extractions": "fixedprompt_long/extract_review/target_documents",
    },
    "textgrad1_best": {
        "schema": "textgrad1/plan_evo/best/schema.json",
        "extractions": "textgrad1/extract_review/best/target_documents",
    },
    "textgrad2_best": {
        "schema": "textgrad2/plan_evo/final/schema.json",
        "extractions": "textgrad2/extract_review/best/target_documents",
    },
    "textgrad_best_best": {
        "schema": "textgrad/plan_evo/best/schema.json",
        "extractions": "textgrad/extract_review/best/best/target_documents",
    },
}


ALL_BRANCH_VARIANTS = {
    "gepa_weak_budget_matched": {
        "schema": "gepa_weak_budget_matched/schema.json",
        "extractions": "gepa_weak_budget_matched/extract_review/target_documents",
    },
    "gepa_budget_matched": {
        "schema": "gepa_budget_matched/schema.json",
        "extractions": "gepa_budget_matched/extract_review/target_documents",
    },
    "textgrad_adaptive_off_best_best": {
        "schema": "textgrad_adaptive_off/plan_evo/best/schema.json",
        "extractions": "textgrad_adaptive_off/extract_review/best/best/target_documents",
    },
    "direct_zs_agentcat": {
        "schema": "direct_zs_agentcat/schema.json",
        "extractions": "direct_zs_agentcat/extract_review/target_documents",
    },
    "direct_fs": {
        "schema": "direct_fs/schema.json",
        "extractions": "direct_fs/extract_review/target_documents",
    },
    "direct_self_refine": {
        "schema": "direct_self_refine/schema.json",
        "extractions": "direct_self_refine/extract_review/target_documents",
    },
    "direct_zs": {
        "schema": "direct_zs/schema.json",
        "extractions": "direct_zs/extract_review/target_documents",
    },
    "notextgrad": {
        "schema": "notextgrad/plan_evo/final/schema.json",
        "extractions": "notextgrad/extract_review/target_documents",
    },
    "fixedprompt": {
        "schema": "fixedprompt/plan_evo/final/schema.json",
        "extractions": "fixedprompt/extract_review/target_documents",
    },
    "fixedprompt_long": {
        "schema": "fixedprompt_long/plan_evo/final/schema.json",
        "extractions": "fixedprompt_long/extract_review/target_documents",
    },
    "textgrad1_final": {
        "schema": "textgrad1/plan_evo/final/schema.json",
        "extractions": "textgrad1/extract_review/final/target_documents",
    },
    "textgrad1_best": {
        "schema": "textgrad1/plan_evo/best/schema.json",
        "extractions": "textgrad1/extract_review/best/target_documents",
    },
    "textgrad2_final": {
        "schema": "textgrad2/plan_evo/final/schema.json",
        "extractions": "textgrad2/extract_review/final/target_documents",
    },
    "textgrad2_best": {
        "schema": "textgrad2/plan_evo/final/schema.json",
        "extractions": "textgrad2/extract_review/best/target_documents",
    },
    "textgrad_final_final": {
        "schema": "textgrad/plan_evo/final/schema.json",
        "extractions": "textgrad/extract_review/final/final/target_documents",
    },
    "textgrad_final_best": {
        "schema": "textgrad/plan_evo/final/schema.json",
        "extractions": "textgrad/extract_review/final/best/target_documents",
    },
    "textgrad_best_final": {
        "schema": "textgrad/plan_evo/best/schema.json",
        "extractions": "textgrad/extract_review/best/final/target_documents",
    },
    "textgrad_best_best": {
        "schema": "textgrad/plan_evo/best/schema.json",
        "extractions": "textgrad/extract_review/best/best/target_documents",
    },
}

PRIMARY_BRANCH_VARIANTS = {
    name: paths
    for name, paths in ALL_BRANCH_VARIANTS.items()
    if name not in {"textgrad_final_best", "textgrad_best_final"}
}


def _select_variants(variant_set: str, explicit_names: str | None = None) -> dict[str, dict[str, str]]:
    if explicit_names:
        names = [name.strip() for name in explicit_names.split(",") if name.strip()]
        if not names:
            raise ValueError("--variants must contain at least one variant name")
        registry = {**ALL_BRANCH_VARIANTS, **DEFAULT_VARIANTS}
        unknown = [name for name in names if name not in registry]
        if unknown:
            raise ValueError(
                "unknown variant name(s): " + ", ".join(unknown)
                + "; available: " + ", ".join(sorted(registry))
            )
        return {name: registry[name] for name in names}
    if variant_set == "all-branches":
        return ALL_BRANCH_VARIANTS
    if variant_set == "primary-branches":
        return PRIMARY_BRANCH_VARIANTS
    return DEFAULT_VARIANTS

# Directory names that identify a prompt-group root under --input-root. Kept at
# module scope (mirrors evaluate_design_dimensions.py) so tests and reuse logic
# can reference it. fixedprompt is included so a prompt-group containing only
# the old fixed-prompt baseline is still discovered.
VARIANT_DIR_NAMES = {
    "direct_fs", "direct_self_refine", "direct_zs", "direct_zs_agentcat", "gepa_budget_matched", "gepa_weak_budget_matched", "notextgrad", "textgrad", "textgrad1", "textgrad2", "textgrad_adaptive_off", "fixedprompt", "fixedprompt_long"
}

DEFAULT_JUDGE_SCOPE = "per-document"


RUBRIC_QUALITY = """Using the supplied PDF text and the reviewed extraction output, evaluate the quality of heterogeneous catalysis information extraction according to the following fixed rubric.

Return ONLY valid JSON with this shape:

{
  "variant": "",
  "overall_score": 0.00,
  "dimension_scores": {
    "coverage": 0,
    "accuracy": 0,
    "specificity": 0,
    "usability": 0
  },
  "per_document_scores": [
    {
      "document": "",
      "coverage": 0,
      "accuracy": 0,
      "specificity": 0,
      "usability": 0,
      "major_errors": [],
      "missing_key_information": []
    }
  ],
  "critical_error_log": {
    "hallucinated_entities": [],
    "hallucinated_values": [],
    "omitted_core_information": [],
    "contradictions": []
  },
  "strengths": [],
  "weaknesses": [],
  "critical_errors": [],
  "recommendation": ""
}

Dimension scores are integers from 0 to 10. Be strict and use the full range:

0: unusable, empty, unrelated, or mostly fabricated.
1-2: severe failure; extremely sparse, mostly generic, or containing many unsupported claims.
3-4: weak; captures only a few obvious facts while missing substantial core information, or has notable factual/format problems.
5: marginal baseline quality; partially useful but incomplete, generic, or inconsistently grounded.
6: minimum acceptable quality; mostly accurate and parseable, but still missing important details or using shallow information items.
7: good; covers most central information with concrete facts and limited omissions.
8: strong; extracts most source-essential information, is highly accurate, specific, useful, and readable.
9: excellent; near-complete, highly specific, well-grounded, with only minor omissions.
10: exceptional; close to expert human annotation quality, comprehensive, precise, consistently structured, and fully supported by the supplied text.

overall_score is computed by the evaluator as the weighted sum of the four dimension scores; do not self-censor or post-cap your dimension scores. Assign each dimension score directly from the band it belongs to, reflecting the true quality of the extraction.

Weights:

coverage: 35%
accuracy: 35%
specificity: 20%
usability: 10%

Even when there is only one target document, per_document_scores must contain one entry for that document.

Dimension-specific standards
coverage

Coverage measures how completely the extraction captures key information that appears in the supplied PDF text.

Evaluate against information that actually appears in the paper and is substantively relevant to the paper's main experiments, results, mechanisms, or conclusions. Do not mechanically penalize based on a fixed template. Do not penalize information that the paper does not discuss. However, if important information clearly appears in the supplied PDF text and is absent from the extraction, lower coverage.

The following information types are not a mandatory checklist. Check them only when they clearly appear in the supplied PDF text and are relevant to the paper's main experiments, results, mechanisms, or conclusions:

catalysts, materials, supports, promoters, active components, and compositions;
catalyst preparation, treatment, modification, activation, or regeneration methods;
reaction systems, reactants, products, byproducts, and reaction pathways;
operating conditions, such as temperature, pressure, feed composition, flow rate, space velocity, reaction time, and reactor type;
performance metrics, such as conversion, selectivity, yield, rate, TOF, stability, and deactivation behavior;
characterization information, such as structure, morphology, oxidation state, acidity/basicity, surface area, pore structure, and metal dispersion;
mechanistic information, such as active sites, intermediates, adsorption states, elementary steps, energy barriers, and kinetic relationships;
control experiments, comparison baselines, limitations, uncertainty, and caveats explicitly stated by the authors.

Coverage focuses on whether, for each document, the extraction preserves source-present entities, values, units, methods, conditions, relationships, mechanisms, and caveats rather than only giving high-level summaries.

If a document's extraction contains only a title, labels, empty fields, or generic topic descriptions without substantive facts, assign low coverage directly.

If a core numerical table, core performance result, or main mechanistic conclusion visible in the supplied PDF text is absent from the extraction, assign coverage in the 5-or-below band.

Coverage scoring bands:

0-2: empty, unrelated, or only names the topic without useful catalysis information.
3-4: captures only a few obvious facts and misses many necessary source-present details, values, methods, relationships, or caveats.
5-6: extracts the basic catalyst/reaction/condition/performance information, but misses multiple important details such as characterization values, site identities, mechanisms, kinetic/energetic quantities, stability, or limitations.
7-8: extracts most necessary paper-present information, with only moderate omissions or shallow treatment of some details.
9-10: near-expert completeness for all visible and paper-supported necessary information.
accuracy

Accuracy measures whether extracted entities, values, units, relationships, mechanisms, and claims are correct and supported by the supplied PDF text.

Strongly penalize invented catalysts, reactions, products, materials, conditions, values, unsupported causal claims, distorted units, or overconfident conclusions.

Any major hallucination should cap accuracy at 4. Repeated hallucinations should cap accuracy at 2.

Accuracy scoring bands:

0-2: mostly fabricated, contradicts the supplied text, or repeatedly invents catalysts/reactions/products/values.
3-4: contains at least one major wrong or unsupported claim, wrong value/unit, or several smaller factual errors.
5-6: mostly supported but includes vague causal claims, uncertain values, unsupported extrapolations, or minor value/unit/entity mistakes.
7-8: accurate and well supported, with only minor ambiguity, mild overstatement, or isolated low-impact mistakes.
9-10: every substantive extracted claim, value, unit, and relationship is correct, source-supported, and uncertainty is handled conservatively.
specificity

Specificity measures whether the extraction contains concrete, source-grounded information rather than generic summaries.

Reward concrete chemical names, materials, active sites, intermediates, conditions, methods, values, units, and relationships.

Generic but true summaries should usually stay at 5 or below.

Specificity scoring bands:

0-2: generic template text with almost no chemical or operational detail.
3-4: a few names or values, but most information items are broad summaries.
5-6: includes some concrete materials, reactions, conditions, or values, but misses many available units, site identities, intermediates, methods, or relationships.
7-8: mostly concrete and extractive, with useful names, numbers, units, methods, and relationships.
9-10: dense, precise, and expert-level detail without padding or generic restatement.
usability

Usability measures whether the extraction output itself is parseable, readable, consistent, and usable for downstream analysis.

Check:

whether the output is valid JSON;
whether information item names and hierarchy are clear;
whether information items are used consistently across documents;
whether missing values are handled clearly;
whether the output avoids excessive empty strings, nulls, unknowns, N/A values, or similar placeholders;
whether the output avoids repeated, conflicting, or internally inconsistent information;
whether the output avoids mixing incompatible concepts into one information item;
whether the output avoids unnecessary unreadable long text blocks; if long text is necessary to preserve complex mechanisms, experimental details, or evidence chains, do not penalize length alone;
whether the output can be mapped easily to tables, statistical analysis, or manual review workflows.

Usability scoring bands:

0-2: invalid JSON, empty output, or unusable structure.
3-4: parseable but poorly organized, duplicated, contradictory, or difficult to map to downstream tables.
5-6: usable with manual cleanup, but information filling, nesting, readability, or missing-value handling is inconsistent.
7-8: clean, readable, consistent, and reasonably easy to aggregate.
9-10: highly table-ready, human-readable, consistently filled, clear about missing/not-applicable values, and easy to aggregate with little or no manual cleanup.
Content audit rule

Do not count top-level labels, section names, or information item names themselves as evidence of coverage, specificity, or usability.

Coverage and specificity must be based on substantive leaf-level content inside the reviewed extraction: concrete source-present facts, values, chemical entities, methods, conditions, mechanisms, relationships, and explicitly supported missing/not-applicable judgments.

Empty strings, nulls, empty objects/lists, "not reported", "not applicable", "unknown", "N/A", and similar placeholders do not count as substantive extracted content unless the source text explicitly supports that the information is unavailable or not applicable.

A short extraction can score high only if its leaf-level content is dense, specific, and paper-supported. A label-rich shell with little internal content should score low even if the outer section names look complete.

Numeric strictness

Numeric values, units, temperatures, pressures, conversions, selectivities, rates, activation energies, catalyst compositions, loadings, compositional ratios, surface areas, pore sizes, and other quantitative descriptors must match the supplied PDF text.

For explicit table or prose values, if a numeric value differs by more than 10% from the supplied text, treat it as a critical numeric error unless the extraction clearly marks it as an approximate/rounded value supported by the source.

For graph-estimated values, ranges, approximate language, or differently normalized rates/TOF/yield/conversion, judge against the precision and normalization stated in the source. Penalize the extraction if it fails to mark approximation or changes the meaning.

Wrong unit conversion or swapped values between catalysts/conditions count as major errors.

Dimension scoring guardrails

Assign each dimension score directly from the evidence and scoring bands. The evaluator computes the final score only as the weighted sum of those dimension scores; do not apply a separate overall-score cap or post-processing penalty.

If the extraction omits many core pieces of information that clearly appear in the supplied PDF text, assign coverage at 5 or below even if it mentions many high-level topics.

If a core numerical table, core performance result, or main mechanistic conclusion visible in the supplied PDF text is absent from the extraction, assign coverage at 5 or below.

If most major information items are empty, null, unknown, N/A, or placeholder-only, assign coverage at 4 or below.

If the extraction invents any catalyst, reaction, product, material, condition, or mechanism step not supported by the supplied text, assign accuracy at 4 or below.

If the extraction invents or materially changes numerical values, units, temperatures, conversions, selectivities, rates, activation energies, catalyst compositions, or other quantitative descriptors, assign accuracy at 5 or below.

If most content is generic but true, assign specificity at 5 or below.

If most leaf-level content in the reviewed extraction is empty or placeholder-like, assign coverage and specificity at 5 or below.

If the output mostly contains section names or information item labels with little substantive leaf-level content, assign coverage and specificity at 4 or below.

If the output is parseable but dominated by empty/null/unknown placeholders or duplicated information, assign usability at 7 or below.

If information items are used inconsistently, missing-value conventions are unclear, or incompatible concepts are mixed into one item, assign usability at 6 or below.

If the PDF text or extraction text was truncated, do not infer hidden evidence. Lower the affected dimensions when the visible excerpt is insufficient.

If any dimension is below 3, preserve that low dimension score; do not offset it with high scores in unrelated dimensions.

Critical error logging

Always populate critical_error_log when applicable.

hallucinated_entities: unsupported catalysts, materials, products, active sites, intermediates, reaction systems, or mechanisms.

hallucinated_values: unsupported or materially wrong numbers, units, or quantities.

omitted_core_information: core information clearly present in the PDF text but omitted from the extraction, such as major catalysts, reaction systems, operating conditions, performance results, mechanistic conclusions, stability information, or key limitations.

contradictions: extracted statements that conflict with the supplied PDF text or conflict internally.

Do not evaluate cross-document robustness as a separate dimension.

Do not use runtime dynamic-judge verdicts or PASS counts. Judge only the reviewed extraction output and the supplied PDF text.

Avoid score inflation: do not give 8+ unless the output would be genuinely useful for downstream comparative catalysis analysis without major manual cleanup.

Do not give politeness scores, encouragement scores, or default-safe 7/10 scores.

If the evidence is thin, generic, truncated, or hard to verify, lower the score instead of guessing.

Do not compensate for missing context with optimistic scores; explicitly reflect uncertainty in lower coverage, specificity, and accuracy where appropriate.

Use 5 as the center for partially useful but limited outputs, not 7.
"""


RUBRIC_DOMAIN = """Using the supplied PDF text and the reviewed extraction output, evaluate the quality of heterogeneous catalysis information extraction according to the following fixed rubric.

Return ONLY valid JSON with this shape:

{
  "variant": "",
  "domain_overall_score": 0.00,
  "dimension_scores": {
    "causal_linking": 0,
    "parameter_alignment": 0,
    "mechanistic_fidelity": 0,
    "micro_macro_distinction": 0
  },
  "per_document_domain_scores": [
    {
      "document": "",
      "causal_linking": 0,
      "parameter_alignment": 0,
      "mechanistic_fidelity": 0,
      "micro_macro_distinction": 0,
      "domain_strengths": [],
      "domain_errors": [],
      "missing_domain_logic": []
    }
  ],
  "domain_error_log": {
    "broken_causal_chains": [],
    "parameter_misalignment": [],
    "unsupported_mechanistic_claims": [],
    "physically_invalid_claims": [],
    "micro_macro_confusions": []
  },
  "strengths": [],
  "weaknesses": [],
  "critical_domain_errors": [],
  "recommendation": ""
}

Dimension scores are integers from 0 to 10. Be strict and use the full range:

0: unusable for domain assessment, empty, unrelated, or mostly fabricated.
1-2: severe domain failure; mostly misses or distorts the catalytic/chemical engineering logic.
3-4: weak; captures a few domain facts but misses or misrepresents major relationships, parameters, mechanisms, or levels of analysis.
5: marginal baseline quality; partially useful but shallow, fragmented, or inconsistently grounded.
6: minimum acceptable quality; mostly correct at a high level but misses important domain relationships or parameter context.
7: good; preserves most central domain logic with limited omissions or mild ambiguity.
8: strong; captures most important catalytic/engineering relationships, parameters, and mechanisms accurately.
9: excellent; near-complete domain representation with only minor omissions.
10: exceptional; close to expert human domain annotation quality, precise, well-aligned, and fully supported by the supplied text.

domain_overall_score is computed by the evaluator as the weighted sum of the four dimension scores; do not self-censor or post-cap your dimension scores. Assign each dimension score directly from the band it belongs to, reflecting the true quality of the extraction.

Weights:

causal_linking: 30%
parameter_alignment: 30%
mechanistic_fidelity: 25%
micro_macro_distinction: 15%

Even when there is only one target document, per_document_domain_scores must contain one entry for that document.

Dimension-specific standards
causal_linking

Causal linking measures whether the extraction preserves paper-supported causal and relational chains in the catalytic study.

Evaluate whether the extraction correctly represents relationships such as:

catalyst preparation or modification -> structure, composition, defects, acidity/basicity, dispersion, or active sites;
structure or active sites -> adsorption, intermediates, reaction pathway, or kinetic behavior;
operating conditions -> conversion, selectivity, yield, rate, stability, or deactivation;
catalyst properties -> performance trends, product distribution, resistance to sintering/coking/poisoning, or regeneration behavior.

These chains are not a mandatory checklist. Check them only when the supplied PDF text explicitly discusses or strongly supports them.

Lower causal_linking when the extraction lists facts independently but fails to preserve important source-present relationships among synthesis, structure, mechanism, performance, and deactivation.

Lower causal_linking when the extraction invents causal relationships not supported by the supplied text.

Causal linking scoring bands:

0-2: no usable causal or relational domain logic, or mostly fabricated relationships.
3-4: captures isolated domain facts but misses major source-present causal links or introduces unsupported links.
5-6: captures some preparation/structure/performance or condition/performance relationships, but important chains are incomplete, shallow, or ambiguous.
7-8: preserves most central source-supported causal and relational links with only moderate omissions.
9-10: near-expert preservation of the paper's causal logic, including synthesis-structure-performance, mechanism-performance, and deactivation/regeneration relationships where present.
parameter_alignment

Parameter alignment measures whether quantitative and operational parameters are correctly associated with the right catalyst, reaction, condition, metric, and normalization basis.

Check alignment of:

catalyst identity, composition, loading, support, promoter, preparation condition, and pretreatment;
reaction temperature, pressure, feed composition, flow rate, space velocity, reaction time, solvent, and reactor type;
conversion, selectivity, yield, rate, TOF, productivity, activation energy, apparent reaction order, time-on-stream, stability, and deactivation rate;
normalization basis, such as per gram catalyst, per metal site, per surface area, per mole active site, carbon basis, or product-specific basis;
comparison conditions across catalysts, controls, baselines, or literature references.

Parameter values must not drift across catalysts, conditions, products, or metrics. A correct number attached to the wrong catalyst, condition, product, or basis is a domain error.

Parameter alignment scoring bands:

0-2: parameters are mostly fabricated, swapped, or unusable.
3-4: contains at least one major parameter mismatch, wrong condition association, wrong normalization basis, or multiple smaller misalignments.
5-6: most parameters are broadly correct, but some context, basis, condition, or catalyst association is incomplete or ambiguous.
7-8: parameters are mostly well aligned with catalysts, reactions, conditions, metrics, and bases, with only minor issues.
9-10: all important parameters are precisely aligned with the correct catalyst, reaction, condition, metric, and normalization basis.
mechanistic_fidelity

Mechanistic fidelity measures whether the extraction faithfully preserves the mechanistic interpretation, evidence, and uncertainty presented in the supplied PDF text.

Check whether the extraction correctly represents:

active sites, surface species, vacancies, acid/base sites, metal-support interfaces, oxidation states, or coordination environments;
adsorbed states, intermediates, transition states, elementary steps, rate-determining steps, and reaction pathways;
kinetic evidence, isotope experiments, transient experiments, spectroscopy evidence, DFT calculations, energy barriers, and thermodynamic/kinetic interpretations;
whether a mechanism is directly demonstrated, proposed, inferred, hypothesized, or merely consistent with the evidence.

Lower mechanistic_fidelity when the extraction:

omits major source-present mechanistic conclusions;
turns hypotheses into facts;
overstates weak evidence;
invents active sites, intermediates, pathways, or rate-determining steps;
confuses characterization observations with mechanistic proof;
changes the mechanistic meaning of the source text.

Mechanistic fidelity scoring bands:

0-2: mostly fabricated or seriously contradicts the paper's mechanism.
3-4: contains a major unsupported mechanistic claim, wrong active site/intermediate/pathway, or several smaller mechanism errors.
5-6: captures some mechanism-related information but is shallow, incomplete, or imprecise about evidence and uncertainty.
7-8: accurately preserves most important mechanistic information with limited omissions or mild overstatement.
9-10: near-expert representation of mechanisms, active sites, evidence, uncertainty, and mechanistic caveats.
micro_macro_distinction

Micro/macro distinction measures whether the extraction clearly separates microscopic catalytic information from macroscopic reaction engineering information.

Microscopic information includes:

active sites;
adsorption states;
surface intermediates;
elementary steps;
electronic structure;
oxidation states;
acid/base sites;
defect sites;
spectroscopy evidence;
DFT energetics.

Macroscopic information includes:

reactor configuration;
operating conditions;
heat and mass transfer;
feed composition;
space velocity;
reaction time;
kinetic models;
conversion/selectivity/yield;
stability;
deactivation/regeneration;
scale-up or safety considerations.

Do not penalize absence of either microscopic or macroscopic information if the supplied PDF text does not discuss it. Penalize only when the extraction confuses, merges, or mislabels information that the PDF text distinguishes.

Lower micro_macro_distinction when the extraction:

mixes active-site or intermediate information with reactor-level parameters in one ambiguous statement;
treats macroscopic performance trends as direct proof of microscopic mechanisms without source support;
confuses kinetic models with elementary mechanisms;
confuses characterization descriptors with reactor behavior;
makes scale-up, mass-transfer, or heat-transfer claims not supported by the text.

Micro/macro distinction scoring bands:

0-2: levels of analysis are unusably confused or mostly fabricated.
3-4: frequent mixing or mislabeling of microscopic and macroscopic concepts.
5-6: partly distinguishes levels, but some ambiguous mixing or unsupported bridging remains.
7-8: mostly clear distinction between microscopic catalytic information and macroscopic engineering information.
9-10: consistently clear, expert-level separation and integration of micro- and macro-level information.
Domain evidence audit rule

Do not reward generic catalysis language unless it preserves a specific relationship, parameter alignment, mechanism, or micro/macro distinction from the supplied PDF text.

Do not count section labels, item names, or headings as domain evidence. Scores must be based on substantive content.

If the extraction is too sparse to assess domain logic, assign low scores rather than guessing. A short extraction can score high only if it accurately preserves the paper's central domain relationships and parameters.

If the supplied PDF text itself contains little or no mechanistic or engineering discussion, do not penalize the extraction for not including absent information. Instead, judge whether the extraction correctly handles the domain information that is actually present.

Dimension scoring guardrails

Assign each dimension score directly from the evidence and scoring bands. The evaluator computes the final score only as the weighted sum of those dimension scores; do not apply a separate domain-overall-score cap or post-processing penalty.

If the extraction contains no substantive catalysis or chemical engineering information, assign low scores directly across the affected dimensions.

If the extraction is too sparse to assess causal links, parameter alignment, mechanisms, or micro/macro distinction, assign low scores rather than guessing.

If the extraction invents a catalyst, material, active site, intermediate, reaction pathway, reactor condition, deactivation mode, or mechanism not supported by the supplied text, assign the affected domain dimensions low scores directly.

If the extraction contains a physically or chemically impossible claim that conflicts with the supplied text or basic catalytic reaction engineering logic, assign the affected domain dimensions low scores directly.

If the extraction materially misaligns a key parameter, such as assigning a conversion, selectivity, rate, TOF, activation energy, temperature, pressure, or stability result to the wrong catalyst, condition, product, or basis, assign parameter_alignment at 4 or below.

If the extraction invents or materially changes quantitative domain descriptors, assign parameter_alignment at 5 or below.

If the extraction turns a proposed or inferred mechanism into a proven mechanism, assign mechanistic_fidelity at 6 or below. If this overstatement materially changes the paper's conclusion, assign mechanistic_fidelity at 4 or below.

If the extraction omits a central source-present synthesis-structure-performance chain, condition-performance trend, or deactivation/regeneration relationship, assign causal_linking at 6 or below.

If the extraction repeatedly mixes microscopic and macroscopic levels in ways that make domain interpretation unclear, assign micro_macro_distinction at 6 or below.

If any dimension is below 3, preserve that low dimension score; do not offset it with high scores in unrelated dimensions.

Domain error logging

Always populate domain_error_log when applicable.

broken_causal_chains: source-present catalytic or engineering relationships that the extraction omits, breaks, or misrepresents.

parameter_misalignment: values, units, operating conditions, metrics, catalysts, products, or normalization bases that are swapped, mismatched, ambiguous, or unsupported.

unsupported_mechanistic_claims: active sites, intermediates, pathways, rate-determining steps, evidence interpretations, or causal mechanism claims not supported by the supplied text.

physically_invalid_claims: claims that conflict with the supplied text or with basic physical, chemical, catalytic, or reaction engineering logic.

micro_macro_confusions: cases where microscopic catalytic information and macroscopic reactor/performance information are mixed, mislabeled, or incorrectly linked.

Do not use runtime dynamic-judge verdicts or PASS counts. Judge only the reviewed extraction output and the supplied PDF text.

Avoid score inflation: do not give 8+ unless the extraction would be genuinely useful for expert-level catalysis or chemical engineering interpretation without major manual repair.

If the evidence is thin, generic, truncated, or hard to verify, lower the affected scores instead of guessing.

Use 5 as the center for partially useful but limited domain representation, not 7.
"""


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate selected full-ablation outputs with two external judges (quality + domain).")
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--input-root", default="./result/validate/10", help="Root directory. If the directory contains subdirectories that themselves contain variant folders (notextgrad/, textgrad1/, etc.), those subdirectories are discovered and processed in sorted order. Otherwise the directory itself is treated as the sole input root.")
    parser.add_argument("--output-prefix", default="unified_selected_judge")
    parser.add_argument(
        "--variant-set",
        choices=["selected", "all-branches", "primary-branches"],
        default="selected",
        help=(
            "selected compares 4 representative branches; all-branches compares every final/best branch; "
            "primary-branches excludes textgrad_final_best and textgrad_best_final."
        ),
    )
    parser.add_argument(
        "--variants",
        default=None,
        help=(
            "Optional comma-separated evaluator variant names. When supplied, "
            "this exact subset overrides --variant-set."
        ),
    )
    parser.add_argument(
        "--judge-scope",
        choices=["variant", "per-document"],
        default=DEFAULT_JUDGE_SCOPE,
        help="variant judges all documents for a branch in one request; per-document judges each document separately and aggregates scores.",
    )
    parser.add_argument(
        "--skip-missing",
        dest="skip_missing",
        action="store_true",
        default=True,
        help="Skip missing branch paths instead of failing. This is the default.",
    )
    parser.add_argument(
        "--no-skip-missing",
        dest="skip_missing",
        action="store_false",
        help="Fail immediately when a selected branch path is missing.",
    )
    parser.add_argument(
        "--max-extraction-chars",
        type=int,
        default=0,
        help="Maximum reviewed-extraction characters per document; 0 means use the full file (default).",
    )
    parser.add_argument(
        "--max-pdf-chars",
        type=int,
        default=0,
        help="Maximum local PDF-text characters per document; 0 means use the full text (default).",
    )
    proxy_group = parser.add_mutually_exclusive_group()
    proxy_group.add_argument("--use-env-proxy", dest="use_env_proxy", action="store_true", default=None, help="Honor HTTP_PROXY/HTTPS_PROXY from the environment, overriding evaluation.use_env_proxy.")
    proxy_group.add_argument("--no-env-proxy", dest="use_env_proxy", action="store_false", help="Bypass HTTP_PROXY/HTTPS_PROXY, overriding evaluation.use_env_proxy.")
    parser.add_argument("--cache-only", action="store_true", help="Only rebuild CSV from existing JSONL.")
    parser.add_argument("--pdf-root", type=str, default=None, help="Root directory for PDF file resolution when evaluation_log.json stores stale absolute paths.")
    parser.add_argument(
        "--verify-json-mode",
        action="store_true",
        help="Send one minimal inline-PDF Responses probe for JSON-mode support, then exit without writing evaluation outputs.",
    )
    parser.add_argument("--max-workers", type=int, default=None, help="Document judge calls per variant; config default is 1 for stable serial runs.")
    parser.add_argument(
        "--pdf-sha-allowlist",
        type=str,
        default=None,
        help=(
            "Optional path to a text file with one PDF SHA-256 per line. Only documents whose "
            "source PDF SHA-256 appears in the allowlist are judged; others are skipped. Used to "
            "exclude documents that leaked in from legacy/other pools (e.g. a 21st doc from "
            "pdf_extract_legacy when the clean target pool is 20 docs)."
        ),
    )
    args = parser.parse_args()

    pdf_sha_allowlist: set[str] | None = None
    if args.pdf_sha_allowlist:
        allow_path = Path(args.pdf_sha_allowlist).expanduser()
        if not allow_path.is_file():
            parser.error(f"--pdf-sha-allowlist file not found: {allow_path}")
        pdf_sha_allowlist = {
            line.strip().lower()
            for line in allow_path.read_text(encoding="utf-8").splitlines()
            if line.strip() and not line.strip().startswith("#")
        }
        _log(f"pdf-sha-allowlist: {len(pdf_sha_allowlist)} SHA-256 entries from {allow_path}")

    config = load_paper_extract_config(args.config)
    combined_rubrics = _combined_rubrics_enabled(args.config)
    evaluator_settings = _evaluation_settings(args.config)
    if args.use_env_proxy is None:
        args.use_env_proxy = evaluator_settings["use_env_proxy"]
    _apply_proxy_override(config.api, args.use_env_proxy)
    if args.max_workers is None:
        args.max_workers = evaluator_settings["max_workers"]
    if args.max_workers > 1:
        _log("WARNING: max-workers > 1 is a throughput override and can reduce run-to-run comparability")
    _log(
        f"use_env_proxy={str(args.use_env_proxy).lower()} "
        f"({'honoring HTTP_PROXY/HTTPS_PROXY' if args.use_env_proxy else 'bypassing HTTP_PROXY/HTTPS_PROXY'})"
    )
    if args.verify_json_mode:
        _verify_json_mode(config.api)
        return
    if evaluator_settings["require_json_mode"]:
        _verify_json_mode(config.api)
    if _pdf_file_input_enabled(config.api) and args.judge_scope != "per-document":
        parser.error("PDF-backed evaluation requires --judge-scope per-document")
    try:
        variants = _select_variants(args.variant_set, args.variants)
    except ValueError as exc:
        parser.error(str(exc))

    input_root = Path(args.input_root)
    if input_root.is_dir():
        subdirs = sorted(
            d for d in input_root.iterdir()
            if d.is_dir() and any((d / v).exists() for v in VARIANT_DIR_NAMES)
        )
    else:
        subdirs = []
    input_roots: list[Path] = subdirs if subdirs else [input_root]

    for input_root in input_roots:
        judge_dir = input_root / f"{args.output_prefix}_judge"
        rubric1_dir = judge_dir / "rubric1"
        rubric2_dir = judge_dir / "rubric2"
        rubric1_dir.mkdir(parents=True, exist_ok=True)
        rubric2_dir.mkdir(parents=True, exist_ok=True)

        jsonl_q = rubric1_dir / "results.jsonl"
        csv_q = rubric1_dir / "results.csv"
        doc_csv_q = rubric1_dir / "documents.csv"
        jsonl_d = rubric2_dir / "results.jsonl"
        csv_d = rubric2_dir / "results.csv"
        doc_csv_d = rubric2_dir / "documents.csv"

        if args.cache_only:
            rows_q = _load_rows(jsonl_q)
            _write_quality_csv(csv_q, rows_q)
            _write_quality_document_csv(doc_csv_q, _document_rows_from_quality_rows(rows_q))
            _log(f"rebuilt csv: {csv_q}")
            _log(f"rebuilt document csv: {doc_csv_q}")
            rows_d = _load_rows(jsonl_d)
            _write_domain_csv(csv_d, rows_d)
            _write_domain_document_csv(doc_csv_d, _document_rows_from_domain_rows(rows_d))
            _log(f"rebuilt domain csv: {csv_d}")
            _log(f"rebuilt domain document csv: {doc_csv_d}")
            continue

        llm = LLMClient(config.api) if (_pdf_file_input_enabled(config.api) or config.api.api_type != "openai") else None
        required_source_mode = "pdf" if _pdf_file_input_enabled(config.api) else "text"
        rows_q = _load_rows(jsonl_q)
        rows_d = _load_rows(jsonl_d)

        # When the flat layout fallback strips the schema-source layer, multiple
        # variants may resolve to the same extraction directory.  Judge once and
        # duplicate the row for the other variant names.
        _resolved_judged_q: dict[str, dict[str, Any]] = {}
        _resolved_judged_d: dict[str, dict[str, Any]] = {}

        _log(f"\n{'='*60}")
        _log(f"input-root: {input_root}")
        _log(f"{'='*60}")

        parse_error_warnings: list[str] = []

        with jsonl_q.open("a", encoding="utf-8") as h_q, jsonl_d.open("a", encoding="utf-8") as h_d:
            for index, (variant, paths) in enumerate(variants.items(), start=1):
                try:
                    payload = _build_variant_payload(
                        input_root, variant, paths,
                        max_extraction_chars=args.max_extraction_chars,
                        max_pdf_chars=args.max_pdf_chars,
                        pdf_root=args.pdf_root,
                        pdf_sha_allowlist=pdf_sha_allowlist,
                    )
                except FileNotFoundError as exc:
                    if args.skip_missing:
                        _log(f"[{index}/{len(variants)}] missing, skipped: {variant} ({exc})")
                        continue
                    raise
                cached_quality_row = _latest_row_for_variant(rows_q, variant)
                cached_domain_row = _latest_row_for_variant(rows_d, variant)
                quality_fingerprint = _judge_fingerprint(config.api, "quality", args.judge_scope, combined_rubrics)
                domain_fingerprint = _judge_fingerprint(config.api, "domain", args.judge_scope, combined_rubrics)
                quality_cached = _variant_row_matches_payload(
                    cached_quality_row, payload, required_source_mode, judge_fingerprint=quality_fingerprint,
                )
                domain_cached = _variant_row_matches_payload(
                    cached_domain_row, payload, required_source_mode,
                    is_domain=True, judge_fingerprint=domain_fingerprint,
                )
                if quality_cached and domain_cached:
                    _log(f"[{index}/{len(variants)}] cached: {variant}")
                    continue
                _log(f"[{index}/{len(variants)}] judging: {variant}")

                resolved_root = str(Path(payload["extraction_root"]).resolve())
                combined_feedback_q = None
                combined_feedback_d = None
                if combined_rubrics and args.judge_scope == "per-document" and (
                    not quality_cached or not domain_cached
                ) and resolved_root not in _resolved_judged_q and resolved_root not in _resolved_judged_d:
                    combined_feedback_q, combined_feedback_d = _judge_payload_combined_per_document(
                        config.api,
                        llm,
                        payload,
                        use_env_proxy=args.use_env_proxy,
                        progress_prefix=f"[{index}/{len(variants)}] {variant} combined",
                        max_workers=args.max_workers,
                        cached_quality_row=cached_quality_row,
                        cached_domain_row=cached_domain_row,
                        required_source_mode=required_source_mode,
                        quality_fingerprint=quality_fingerprint,
                        domain_fingerprint=domain_fingerprint,
                    )

                # --- quality judge ---
                if not quality_cached:
                    # Drop any stale 0.0-score row for this variant so the CSV
                    # keeps only the freshly judged result.
                    rows_q = [r for r in rows_q if not (r.get("variant") == variant and _is_zero_score_row(r, "quality"))]
                    if resolved_root in _resolved_judged_q:
                        base_row = _resolved_judged_q[resolved_root]
                        row_q = _copy_quality_row_for_variant(base_row, variant, paths)
                        _log(f"[{index}/{len(variants)}] {variant} q → reused from {base_row.get('variant', '?')} (same extraction root)")
                    else:
                        if combined_feedback_q is not None:
                            feedback_q = combined_feedback_q
                        elif args.judge_scope == "per-document":
                            feedback_q = _judge_payload_per_document(
                                config.api, llm, payload, RUBRIC_QUALITY,
                                use_env_proxy=args.use_env_proxy,
                                progress_prefix=f"[{index}/{len(variants)}] {variant} q",
                                max_workers=args.max_workers,
                                cached_row=cached_quality_row,
                                required_source_mode=required_source_mode,
                                judge_fingerprint=quality_fingerprint,
                            )
                            for raw_fb in feedback_q.get("raw_document_feedback", []):
                                if raw_fb.get("parse_error"):
                                    parse_error_warnings.append(f"  [{variant}] quality document: {raw_fb.get('document', 'unknown')}")
                        else:
                            prompt_q = _build_prompt(payload, RUBRIC_QUALITY)
                            raw_q = _call_judge(config.api, llm, prompt_q, use_env_proxy=args.use_env_proxy)
                            feedback_q = extract_json_object(raw_q) or {"parse_error": True, "raw": raw_q}
                            if feedback_q.get("parse_error"):
                                parse_error_warnings.append(f"  [{variant}] quality variant-level judge")
                        row_q = _normalize_quality_row(variant, paths, feedback_q, payload, quality_fingerprint)
                        _resolved_judged_q[resolved_root] = row_q
                    h_q.write(json.dumps(row_q, ensure_ascii=False) + "\n")
                    h_q.flush()
                    rows_q.append(row_q)

                # --- domain judge ---
                if not domain_cached:
                    rows_d = [r for r in rows_d if not (r.get("variant") == variant and _is_zero_score_row(r, "domain"))]
                    if resolved_root in _resolved_judged_d:
                        base_row = _resolved_judged_d[resolved_root]
                        row_d = _copy_domain_row_for_variant(base_row, variant, paths)
                        _log(f"[{index}/{len(variants)}] {variant} d → reused from {base_row.get('variant', '?')} (same extraction root)")
                    else:
                        if combined_feedback_d is not None:
                            feedback_d = combined_feedback_d
                        elif args.judge_scope == "per-document":
                            feedback_d = _judge_payload_per_document(
                                config.api, llm, payload, RUBRIC_DOMAIN,
                                use_env_proxy=args.use_env_proxy,
                                progress_prefix=f"[{index}/{len(variants)}] {variant} d",
                                max_workers=args.max_workers,
                                cached_row=cached_domain_row,
                                required_source_mode=required_source_mode,
                                judge_fingerprint=domain_fingerprint,
                            )
                            for raw_fb in feedback_d.get("raw_document_feedback", []):
                                if raw_fb.get("parse_error"):
                                    parse_error_warnings.append(f"  [{variant}] domain document: {raw_fb.get('document', 'unknown')}")
                        else:
                            prompt_d = _build_prompt(payload, RUBRIC_DOMAIN)
                            raw_d = _call_judge(config.api, llm, prompt_d, use_env_proxy=args.use_env_proxy)
                            feedback_d = extract_json_object(raw_d) or {"parse_error": True, "raw": raw_d}
                            if feedback_d.get("parse_error"):
                                parse_error_warnings.append(f"  [{variant}] domain variant-level judge")
                        row_d = _normalize_domain_row(variant, paths, feedback_d, payload, domain_fingerprint)
                        _resolved_judged_d[resolved_root] = row_d
                    h_d.write(json.dumps(row_d, ensure_ascii=False) + "\n")
                    h_d.flush()
                    rows_d.append(row_d)

        rows_q = _compact_jsonl_by_variant(jsonl_q)
        _write_quality_csv(csv_q, rows_q)
        _write_quality_document_csv(doc_csv_q, _document_rows_from_quality_rows(rows_q))
        _log(f"quality feedback: {jsonl_q}")
        _log(f"quality csv: {csv_q}")
        _log(f"quality document csv: {doc_csv_q}")

        rows_d = _compact_jsonl_by_variant(jsonl_d)
        _write_domain_csv(csv_d, rows_d)
        _write_domain_document_csv(doc_csv_d, _document_rows_from_domain_rows(rows_d))
        _log(f"domain feedback: {jsonl_d}")
        _log(f"domain csv: {csv_d}")
        _log(f"domain document csv: {doc_csv_d}")

        _emit_score_issue_warnings(rows_q, rows_d)

        if parse_error_warnings:
            print("\n" + "=" * 60, flush=True)
            print("WARNING: The following judge calls returned empty or invalid responses after all retries.", flush=True)
            print("These variants/documents were marked invalid and should be re-judged.", flush=True)
            print("=" * 60, flush=True)
            for warning in parse_error_warnings:
                print(warning, flush=True)
            print("=" * 60 + "\n", flush=True)


def _combined_rubrics_enabled(config_path: str | Path) -> bool:
    """Read the evaluator-only combined-rubric switch outside the shared config model."""
    raw = yaml.safe_load(Path(config_path).read_text(encoding="utf-8")) or {}
    evaluation = raw.get("evaluation") if isinstance(raw.get("evaluation"), dict) else {}
    return bool(evaluation.get("combined_rubrics", False))


def _evaluation_settings(config_path: str | Path) -> dict[str, bool]:
    """Read evaluator-only settings (proxy, combined_rubrics) without extending the shared runtime config."""
    raw = yaml.safe_load(Path(config_path).read_text(encoding="utf-8")) or {}
    evaluation = raw.get("evaluation") if isinstance(raw.get("evaluation"), dict) else {}
    return {
        "combined_rubrics": bool(evaluation.get("combined_rubrics", False)),
        "use_env_proxy": bool(evaluation.get("use_env_proxy", False)),
        "require_json_mode": bool(evaluation.get("require_json_mode", False)),
        "max_workers": max(1, int(evaluation.get("max_workers", 1))),
    }


def _apply_proxy_override(api: APIConfig, use_env_proxy: bool | None) -> APIConfig:
    """Apply the evaluator CLI/config proxy choice to every API transport."""
    if use_env_proxy is not None:
        api.use_env_proxy = bool(use_env_proxy)
    return api


def _verify_json_mode(api: APIConfig) -> None:
    """Probe the configured inline-PDF Responses path without touching evaluation outputs."""
    if api.api_type != "openai" or not api.use_responses_file_input:
        raise RuntimeError("JSON-mode preflight requires api_type=openai and use_responses_file_input=true")
    probe_pdf = (
        b"%PDF-1.4\n1 0 obj<</Type/Catalog/Pages 2 0 R>>endobj\n"
        b"2 0 obj<</Type/Pages/Count 1/Kids[3 0 R]>>endobj\n"
        b"3 0 obj<</Type/Page/Parent 2 0 R/MediaBox[0 0 72 72]>>endobj\n"
        b"trailer<</Root 1 0 R>>\n%%EOF\n"
    )
    try:
        with tempfile.TemporaryDirectory(prefix="judge-json-probe-") as temp_dir:
            pdf_path = Path(temp_dir) / "capability_probe.pdf"
            pdf_path.write_bytes(probe_pdf)
            client = LLMClient(api)
            content = [client._openai_inline_pdf_content(str(pdf_path))]
            content.append({"type": "input_text", "text": "Return exactly one json object: {\"ok\":true}."})
            stream = client.client.responses.create(
                model=api.model,
                input=[{"role": "user", "content": content}],
                temperature=api.temperature,
                max_output_tokens=32,
                text={"format": {"type": "json_object"}},
                stream=True,
            )
            output, _response = client._consume_openai_response_stream(stream)
    except Exception as exc:
        raise RuntimeError(
            "JSON-mode preflight failed for the configured inline-PDF Responses endpoint; "
            "leave api.use_json_mode=false or use a provider that supports text.format JSON mode. "
            f"{type(exc).__name__}: {exc}"
        ) from exc
    parsed = extract_json_object(output)
    if not isinstance(parsed, dict) or parsed.get("ok") is not True:
        raise RuntimeError("JSON-mode preflight returned a nonconforming response; formal evaluation was not started")
    _log("JSON-mode preflight passed for inline-PDF Responses input")


def _pdf_file_input_enabled(api: APIConfig) -> bool:
    """Whether evaluation can attach the original PDF through the configured provider."""
    return bool(api.api_type == "gemini" or (api.api_type == "openai" and api.use_responses_file_input))


def _prepare_document_source_input(api: APIConfig, llm: Any, document: dict[str, Any]) -> dict[str, Any]:
    """Prepare a transient file reference, falling back to the existing PDF text excerpt."""
    prepared = dict(document)
    prepared["source_input_error"] = ""
    if not _pdf_file_input_enabled(api):
        prepared["source_input_mode"] = "text_excerpt"
        return prepared
    source_text = str(document.get("source_file", "")).strip()
    try:
        source_path = Path(source_text)
        if not source_path.is_file():
            raise FileNotFoundError(f"source PDF does not exist: {source_path}")
        if source_path.suffix.lower() != ".pdf":
            raise ValueError(f"source file is not a PDF: {source_path}")
        if llm is None or not callable(getattr(llm, "upload_pdf_and_wait", None)):
            raise RuntimeError("configured judge client cannot prepare PDF input")
        prepared["file_ref"] = str(llm.upload_pdf_and_wait(str(source_path)))
        prepared["source_input_mode"] = "inline_pdf" if api.api_type == "openai" else "provider_file"
        prepared["pdf_text_excerpt"] = ""
        prepared["pdf_text_stats"] = _empty_text_stats()
    except Exception as exc:
        prepared["source_input_mode"] = "text_fallback"
        prepared["source_input_error"] = f"{type(exc).__name__}: {exc}"
    return prepared


def _public_document_input(document: dict[str, Any]) -> dict[str, Any]:
    """Remove transient provider references before persisting evaluation metadata."""
    return {key: value for key, value in document.items() if key != "file_ref"}


JUDGE_CONTRACT_VERSION = "pdf-document-combined-v2"
JUDGE_SYSTEM_PROMPT = """You are a strict external evaluator. Return valid JSON only.

SCORING DISCIPLINE (hard rules that override any conflicting rubric wording):
1. Use the ENTIRE 0-10 scale. Do not default to 7-10.
2. Score 8+ only for genuinely excellent extractions. Most documents should NOT get 8+ on every dimension.
3. For every document, identify at least one concrete weakness and reflect it in the score. No document is perfect.
4. Length is not quality. A long extraction with many sections is not automatically good; evaluate what is actually correct, specific, and complete.
5. A document that omits core numerical results, tables, or mechanistic conclusions visible in the PDF must score coverage at most 5 on the affected dimension.
6. If evidence is thin, generic, or hard to verify, lower the score instead of guessing."""


def _canonical_json_text(value: Any) -> str:
    """Normalize JSON extraction content without changing its semantic structure."""
    try:
        parsed = json.loads(str(value))
    except (TypeError, ValueError, json.JSONDecodeError):
        return str(value).strip()
    return json.dumps(parsed, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def _blind_document_input(document: dict[str, Any], attached_pdf: bool) -> dict[str, Any]:
    """Return only source evidence and extraction content visible to the judge."""
    result = {
        "contract_version": JUDGE_CONTRACT_VERSION,
        "candidate_label": "CANDIDATE",
        "document_label": "DOCUMENT_001",
        "reviewed_extraction": _canonical_json_text(document.get("reviewed_extraction", "")),
    }
    if not attached_pdf:
        result["pdf_text_excerpt"] = str(document.get("pdf_text_excerpt", ""))
    return result


def _blind_documents(payload: dict[str, Any], attached_pdf: bool) -> list[dict[str, Any]]:
    return [
        _blind_document_input(document, attached_pdf)
        for document in payload.get("documents", [])
        if isinstance(document, dict)
    ]


def _build_attached_pdf_prompt(payload: dict[str, Any], rubric: str) -> str:
    """Build a blinded prompt that uses the attached PDF as source evidence."""
    return (
        f"{rubric}\n\n"
        "SOURCE EVIDENCE:\nThe attached PDF is the authoritative source for DOCUMENT_001. "
        "Judge every extracted claim against it and do not invent evidence that is absent.\n\n"
        "CANDIDATE INPUT:\n"
        f"{json.dumps(_blind_documents(payload, attached_pdf=True), ensure_ascii=False, separators=(',', ':'))}\n\n"
        "Return ONLY the required JSON object."
    )


def _build_combined_prompt(payload: dict[str, Any], attached_pdf: bool = False) -> str:
    """Build one request that evaluates quality and domain logic independently."""
    source_block = (
        "The attached PDF is the authoritative source. Judge both rubric results against it."
        if attached_pdf
        else "Use the supplied PDF text excerpt as the source evidence for both rubric results."
    )
    documents = _blind_documents(payload, attached_pdf)
    return (
        "Evaluate the same blinded candidate independently under both contracts below.\n\n"
        f"QUALITY CONTRACT (rubric1):\n{RUBRIC_QUALITY}\n\n"
        f"DOMAIN CONTRACT (rubric2):\n{RUBRIC_DOMAIN}\n\n"
        "Return ONLY one JSON object with exactly two children: "
        "quality_result (the complete rubric1 object) and domain_result (the complete rubric2 object). "
        "Do not merge dimension scores or transfer conclusions between rubrics.\n\n"
        f"SOURCE EVIDENCE:\n{source_block}\n\n"
        "CANDIDATE INPUT:\n"
        f"{json.dumps(documents, ensure_ascii=False, separators=(',', ':'))}"
    )


def _split_combined_feedback(raw: str, document_name: str) -> tuple[dict[str, Any] | None, dict[str, Any] | None]:
    """Split and independently validate the two children of a combined judge response."""
    parsed = extract_json_object(raw)
    if not isinstance(parsed, dict):
        return None, None
    quality = parsed.get("quality_result")
    domain = parsed.get("domain_result")
    quality = quality if isinstance(quality, dict) else None
    domain = domain if isinstance(domain, dict) else None
    if quality is not None and not _is_valid_score_item(
        _extract_single_document_quality_score(quality, document_name), QUALITY_DIMS
    ):
        quality = None
    if domain is not None and not _is_valid_score_item(
        _extract_single_document_domain_score(domain, document_name), DOMAIN_DIMS
    ):
        domain = None
    return quality, domain


def _combined_call_id(payload: dict[str, Any], document: dict[str, Any]) -> str:
    material = "\n".join(
        [
            str(payload.get("variant", "")),
            str(document.get("document", "")),
            str(document.get("source_file", "")),
            str(document.get("source_sha256", "")),
            str(document.get("reviewed_extraction_sha256", "")),
        ]
    )
    return hashlib.sha256(material.encode("utf-8")).hexdigest()[:16]


def _judge_fingerprint(api: APIConfig, kind: str, judge_scope: str, combined_rubrics: bool) -> str:
    """Identify the judge contract that produced a cached score."""
    rubric = RUBRIC_DOMAIN if kind == "domain" else RUBRIC_QUALITY
    material = json.dumps(
        {
            "api_type": api.api_type,
            "base_url": api.base_url,
            "model": api.model,
            "temperature": api.temperature,
            "max_tokens": api.max_tokens,
            "use_json_mode": api.use_json_mode,
            "use_responses_file_input": api.use_responses_file_input,
            "judge_scope": judge_scope,
            "combined_rubrics": combined_rubrics,
            "kind": kind,
            "system_prompt_sha256": hashlib.sha256(JUDGE_SYSTEM_PROMPT.encode("utf-8")).hexdigest(),
            "rubric_sha256": hashlib.sha256(rubric.encode("utf-8")).hexdigest(),
            "other_rubric_sha256": hashlib.sha256(
                (RUBRIC_QUALITY if kind == "domain" else RUBRIC_DOMAIN).encode("utf-8")
            ).hexdigest() if combined_rubrics else "",
        },
        ensure_ascii=True,
        sort_keys=True,
    )
    return hashlib.sha256(material.encode("utf-8")).hexdigest()


def _producer_safe_stem(path: Path) -> str:
    """Mirror the extraction producer's document-directory naming contract."""
    cleaned = re.sub(r"[^0-9A-Za-z_\-一-鿿]+", "_", path.stem).strip("_") or "document"
    if len(cleaned) <= 60:
        return cleaned
    digest = hashlib.sha1(path.stem.encode("utf-8")).hexdigest()[:8]
    return f"{cleaned[:50]}_{digest}"


def _sha256_file(path: Path) -> str:
    """Return a content digest without loading a PDF or extraction into memory."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _validated_document_pair(
    extraction_path: Path,
    variant: str,
    pdf_root: str | Path | None = None,
) -> dict[str, str]:
    """Validate one producer sidecar before submitting it to an external judge."""
    document_dir = extraction_path.parent
    evaluation_log = extraction_path.with_name("evaluation_log.json")
    context = f"variant {variant!r}, document {document_dir.name!r}"
    if not evaluation_log.is_file():
        raise ValueError(f"Invalid extraction/PDF pairing for {context}: missing evaluation_log.json")
    try:
        data = json.loads(evaluation_log.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"Invalid extraction/PDF pairing for {context}: unreadable evaluation_log.json ({exc})") from exc
    if not isinstance(data, dict):
        raise ValueError(f"Invalid extraction/PDF pairing for {context}: evaluation_log.json must contain an object")
    source_value = data.get("source_file")
    if not isinstance(source_value, str) or not source_value.strip():
        raise ValueError(f"Invalid extraction/PDF pairing for {context}: evaluation_log.json source_file must be a nonempty string")

    source_path = Path(source_value).expanduser()
    if not source_path.is_file() and pdf_root:
        pdf_root_path = Path(pdf_root).expanduser().resolve()
        found = next(
            (candidate for candidate in pdf_root_path.rglob("*.pdf") if _producer_safe_stem(candidate) == document_dir.name),
            None,
        )
        if found is not None:
            expected_sha = data.get("source_sha256", "")
            if expected_sha:
                actual_sha = _sha256_file(found)
                if actual_sha != expected_sha:
                    raise ValueError(
                        f"Source PDF SHA-256 mismatch for {context}: expected {expected_sha}, got {actual_sha}"
                    )
            source_path = found
    try:
        source_path = source_path.resolve(strict=True)
    except OSError as exc:
        raise ValueError(
            f"Invalid extraction/PDF pairing for {context}: source PDF does not resolve "
            f"({source_value!r}) and --pdf-root={pdf_root!r} did not locate a matching PDF"
        ) from exc
    if not source_path.is_file():
        raise ValueError(f"Invalid extraction/PDF pairing for {context}: source path is not a regular file ({source_path})")
    if source_path.suffix.lower() != ".pdf":
        raise ValueError(f"Invalid extraction/PDF pairing for {context}: source file is not a PDF ({source_path})")

    expected_dir = _producer_safe_stem(source_path)
    if document_dir.name != expected_dir:
        raise ValueError(
            f"Invalid extraction/PDF pairing for {context}: document directory must be {expected_dir!r} "
            f"for source PDF {source_path.name!r}"
        )
    try:
        source_sha256 = _sha256_file(source_path)
        extraction_sha256 = _sha256_file(extraction_path)
    except OSError as exc:
        raise ValueError(f"Invalid extraction/PDF pairing for {context}: could not hash source or extraction ({exc})") from exc
    return {
        "source_file": str(source_path),
        "source_sha256": source_sha256,
        "reviewed_extraction_file": str(extraction_path.resolve()),
        "reviewed_extraction_sha256": extraction_sha256,
    }


def _build_variant_payload(
    input_root: Path,
    variant: str,
    paths: dict[str, str],
    *,
    max_extraction_chars: int,
    max_pdf_chars: int,
    pdf_root: str | Path | None = None,
    pdf_sha_allowlist: set[str] | None = None,
) -> dict[str, Any]:
    redirected = _redirect_same_as_final(input_root, paths["extractions"])
    if redirected != paths["extractions"]:
        _log(
            f"{variant}: best==final marker (same_as_final.txt) present; "
            f"extraction redirected {paths['extractions']} -> {redirected}"
        )
    extraction_root = _resolve_extraction_root(input_root, variant, redirected)
    documents = []
    seen_sources: dict[str, str] = {}
    skipped_by_allowlist = 0
    for extraction_path in sorted(extraction_root.rglob("reviewed_extraction.json")):
        identity = _validated_document_pair(extraction_path, variant, pdf_root=pdf_root)
        source_file = identity["source_file"]
        if pdf_sha_allowlist is not None:
            src_sha = str(identity.get("source_sha256", "")).strip().lower()
            if src_sha and src_sha not in pdf_sha_allowlist:
                skipped_by_allowlist += 1
                continue
        previous_document = seen_sources.get(source_file)
        if previous_document is not None:
            raise ValueError(
                f"Invalid extraction/PDF pairing for variant {variant!r}: source PDF {source_file!r} "
                f"is referenced by both document directories {previous_document!r} and {extraction_path.parent.name!r}"
            )
        seen_sources[source_file] = extraction_path.parent.name
        pdf_text, pdf_stats = _read_pdf_excerpt_with_stats(source_file, max_pdf_chars)
        extraction_text, extraction_stats = _read_text_with_stats(extraction_path, max_extraction_chars)
        canonical_extraction = _canonical_json_text(extraction_text)
        documents.append(
            {
                "document": extraction_path.parent.name,
                **identity,
                "pdf_text_stats": pdf_stats,
                "pdf_text_excerpt": pdf_text,
                "reviewed_extraction_stats": extraction_stats,
                "reviewed_extraction": extraction_text,
                "canonical_reviewed_extraction_sha256": hashlib.sha256(canonical_extraction.encode("utf-8")).hexdigest(),
            }
        )
    if not documents:
        raise FileNotFoundError(f"No reviewed_extraction.json found under {extraction_root}")
    if skipped_by_allowlist:
        _log(
            f"{variant}: skipped {skipped_by_allowlist} document(s) not in --pdf-sha-allowlist "
            f"(kept {len(documents)})"
        )
    return {
        "variant": variant,
        "extraction_root": str(extraction_root),
        "documents": documents,
    }


def _redirect_same_as_final(input_root: Path, configured_path: str) -> str:
    """Redirect a best checkpoint path to its final twin when best == final.

    When the extract_review optimizer finds best == final, it mirrors final's
    target_documents into best/ and writes ``same_as_final.txt`` inside the
    best checkpoint directory. The mirrored content is byte-identical to
    final's, so judging best separately is redundant work. If that marker
    exists, rewrite the checkpoint segment(s) (``best`` -> ``final``) between
    ``extract_review`` and the ``target_documents``/``documents`` container, so
    the evaluator's extraction-root dedup reuses final's judged rows.

    Works for both layouts:
      flat:    textgrad2/extract_review/best/target_documents
               -> marker at extract_review/best/same_as_final.txt
      nested:  textgrad/extract_review/best/best/target_documents
               (schema_source=best + extract_mode=best)
               -> marker at extract_review/best/best/same_as_final.txt

    Returns the (possibly rewritten) configured path.
    """
    parts = configured_path.strip("/").split("/")
    try:
        extract_idx = parts.index("extract_review")
    except ValueError:
        return configured_path
    target_idx = None
    for i in range(len(parts) - 1, extract_idx, -1):
        if parts[i] in {"target_documents", "documents"}:
            target_idx = i
            break
    if target_idx is None or target_idx == extract_idx + 1:
        return configured_path
    checkpoint_dir = "/".join(parts[:target_idx])
    if not (input_root / checkpoint_dir / "same_as_final.txt").exists():
        return configured_path
    rewritten = list(parts)
    for i in range(extract_idx + 1, target_idx):
        if rewritten[i] == "best":
            rewritten[i] = "final"
    return "/".join(rewritten)


def _resolve_extraction_root(input_root: Path, variant: str, configured_path: str) -> Path:
    """Resolve extraction directory through only documented best==final layouts.

    If plan_evo best and final select the same schema, the pipeline runs
    extract_review once at ``extract_review/documents``. Otherwise an optimized
    two-schema run is nested as ``extract_review/{schema_source}/{extract_mode}/
    target_documents``. Only the schema-source level may be omitted from either
    form; do not strip arbitrary ``final``/``best`` components.

    If the configured ``.../target_documents`` directory is absent, fall back to
    the sibling ``.../documents`` directory (older runs / flat layouts write the
    extraction output there instead).
    """
    configured_path = _redirect_same_as_final(input_root, configured_path)
    root = input_root / configured_path
    if list(root.rglob("reviewed_extraction.json")):
        return root

    parts = configured_path.strip("/").split("/")

    # Fallback: configured .../target_documents not found -> sibling .../documents.
    if parts and parts[-1] == "target_documents":
        documents_candidate = "/".join(parts[:-1] + ["documents"])
        documents_root = input_root / documents_candidate
        if list(documents_root.rglob("reviewed_extraction.json")):
            _log(
                f"warning: {variant} extraction path {configured_path} not found; "
                f"using documents fallback {documents_candidate}"
            )
            return documents_root

    try:
        extract_idx = parts.index("extract_review")
    except ValueError:
        return root

    schema_idx = extract_idx + 1
    if schema_idx >= len(parts) or parts[schema_idx] not in {"final", "best"}:
        return root

    tail = parts[schema_idx + 1:]
    if tail == ["documents"]:
        candidate = "/".join(parts[:schema_idx] + tail)
    elif len(tail) >= 2 and tail[0] in {"final", "best"} and tail[1] == "target_documents":
        candidate = "/".join(parts[:schema_idx] + tail)
    else:
        return root

    candidate_root = input_root / candidate
    if list(candidate_root.rglob("reviewed_extraction.json")):
        _log(
            f"warning: {variant} extraction path {configured_path} is empty; "
            f"using best==final flat fallback path {candidate}"
        )
        return candidate_root
    return root


def _build_prompt(payload: dict[str, Any], rubric: str) -> str:
    """Build a blinded text-fallback prompt with canonical candidate content."""
    return (
        f"{rubric}\n\n"
        "SOURCE EVIDENCE:\nUse the supplied PDF text excerpt as the authoritative source evidence.\n\n"
        "CANDIDATE INPUT:\n"
        f"{json.dumps(_blind_documents(payload, attached_pdf=False), ensure_ascii=False, separators=(',', ':'))}\n\n"
        "Return ONLY the required JSON object."
    )


def _format_truncation_summary(payload: dict[str, Any]) -> str:
    documents = payload.get("documents") if isinstance(payload.get("documents"), list) else []
    lines = ["Input truncation summary:"]
    for document in documents:
        if not isinstance(document, dict):
            continue
        pdf_stats = document.get("pdf_text_stats") if isinstance(document.get("pdf_text_stats"), dict) else {}
        extraction_stats = (
            document.get("reviewed_extraction_stats")
            if isinstance(document.get("reviewed_extraction_stats"), dict)
            else {}
        )
        lines.append(
            "document "
            f"{document.get('document', '')}: "
            f"pdf_used_chars={pdf_stats.get('used_chars', '')}, "
            f"pdf_original_chars={pdf_stats.get('original_chars', '')}, "
            f"pdf_truncated={pdf_stats.get('truncated', False)}, "
            f"extraction_used_chars={extraction_stats.get('used_chars', '')}, "
            f"extraction_original_chars={extraction_stats.get('original_chars', '')}, "
            f"extraction_truncated={extraction_stats.get('truncated', False)}"
        )
    lines.append(
        "Do not compensate for missing context with optimistic scores; when truncation hides relevant evidence, "
        "penalize coverage, specificity, or accuracy as appropriate."
    )
    lines.append("Do not give politeness scores; use the full 0-10 range.")
    return "\n".join(lines)


def _document_input_diagnostics(api: APIConfig, document: dict[str, Any], source_mode: str) -> dict[str, Any]:
    """Summarize the exact source and extraction sizes sent to one judge call."""
    pdf_stats = document.get("pdf_text_stats") if isinstance(document.get("pdf_text_stats"), dict) else {}
    extraction_stats = (
        document.get("reviewed_extraction_stats")
        if isinstance(document.get("reviewed_extraction_stats"), dict)
        else {}
    )
    return {
        "model": str(api.model),
        "source_input_mode": source_mode,
        "pdf_text_chars": int(pdf_stats.get("used_chars", 0) or 0),
        "reviewed_extraction_chars": int(extraction_stats.get("used_chars", 0) or 0),
    }


def _is_context_limit_error(error: BaseException | str) -> bool:
    """Classify provider errors that require an explicit input cap or larger context."""
    text = str(error).lower()
    markers = (
        "context length",
        "context window",
        "maximum context",
        "max context",
        "token limit",
        "too many tokens",
        "request too large",
        "payload too large",
        "content length",
        "input is too long",
        "input too long",
        "maximum input",
        "max input",
        "413",
    )
    return any(marker in text for marker in markers)


def _context_limit_feedback(
    document_name: str,
    error: BaseException | str,
    diagnostics: dict[str, Any],
) -> dict[str, Any]:
    """Persist an actionable context-limit failure without fabricating a score."""
    return {
        "parse_error": True,
        "context_limit_error": True,
        "context_limit_details": diagnostics,
        "raw": str(error),
        "document": document_name,
    }


def _log_document_input_diagnostics(
    progress_prefix: str,
    document_name: str,
    diagnostics: dict[str, Any],
) -> None:
    _log(
        f"{progress_prefix} document input: {document_name}; "
        f"model={diagnostics['model']}; source_mode={diagnostics['source_input_mode']}; "
        f"pdf_text_chars={diagnostics['pdf_text_chars']}; "
        f"reviewed_extraction_chars={diagnostics['reviewed_extraction_chars']}"
    )


def _judge_contract_sha256(api: APIConfig, document: dict[str, Any], prompt: str, call_mode: str) -> str:
    """Fingerprint the exact non-secret judge request contract for cache reuse."""
    material = {
        "version": JUDGE_CONTRACT_VERSION,
        "api_type": api.api_type,
        "base_url": api.base_url,
        "model": api.model,
        "temperature": api.temperature,
        "max_tokens": api.max_tokens,
        "use_json_mode": api.use_json_mode,
        "use_responses_file_input": api.use_responses_file_input,
        "system_prompt": JUDGE_SYSTEM_PROMPT,
        "call_mode": call_mode,
        "source_input_mode": document.get("source_input_mode", "text_excerpt"),
        "source_sha256": document.get("source_sha256", ""),
        "reviewed_extraction_sha256": document.get("reviewed_extraction_sha256", ""),
        "canonical_extraction_sha256": hashlib.sha256(
            _canonical_json_text(document.get("reviewed_extraction", "")).encode("utf-8")
        ).hexdigest(),
        "prompt": prompt,
    }
    return hashlib.sha256(json.dumps(material, ensure_ascii=True, sort_keys=True).encode("utf-8")).hexdigest()


def _attach_judge_metadata(
    feedback: dict[str, Any], api: APIConfig, document: dict[str, Any], prompt: str, call_mode: str, raw: str = ""
) -> None:
    feedback["judge_contract_sha256"] = _judge_contract_sha256(api, document, prompt, call_mode)
    feedback["judge_prompt_sha256"] = hashlib.sha256(prompt.encode("utf-8")).hexdigest()
    feedback["judge_response_sha256"] = hashlib.sha256(raw.encode("utf-8")).hexdigest() if raw else ""
    feedback["response_validation_status"] = "valid" if not feedback.get("parse_error") else "invalid"
    feedback["requested_json_mode"] = bool(api.use_json_mode)


def _judge_document_both_rubrics(
    api: APIConfig,
    llm: Any,
    payload: dict[str, Any],
    document: dict[str, Any],
    *,
    use_env_proxy: bool,
    cached_quality: dict[str, dict[str, Any]] | None = None,
    cached_domain: dict[str, dict[str, Any]] | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Judge one document, combining missing rubrics and rerunning only invalid children."""
    document_name = str(document.get("document", "document"))
    quality_feedback = dict(cached_quality["raw"]) if cached_quality else None
    domain_feedback = dict(cached_domain["raw"]) if cached_domain else None
    prepared = _prepare_document_source_input(api, llm, document)
    file_ref = str(prepared.get("file_ref", ""))
    diagnostics = _document_input_diagnostics(api, prepared, prepared.get("source_input_mode", "text_excerpt"))
    _log_document_input_diagnostics("combined", document_name, diagnostics)
    single_payload = {**payload, "documents": [prepared]}
    call_id = _combined_call_id(payload, prepared)

    if quality_feedback is None and domain_feedback is None:
        prompt = _build_combined_prompt(single_payload, attached_pdf=bool(file_ref))
        raw = ""
        try:
            raw = _call_judge(
                api, llm, prompt, use_env_proxy=use_env_proxy, file_ref=file_ref,
                strict_json_mode=bool(api.use_json_mode),
            )
            quality_feedback, domain_feedback = _split_combined_feedback(raw, document_name)
        except Exception as exc:
            if _is_context_limit_error(exc):
                quality_feedback = _context_limit_feedback(document_name, exc, diagnostics)
                domain_feedback = _context_limit_feedback(document_name, exc, diagnostics)
            else:
                quality_feedback, domain_feedback = None, None
        for feedback in (quality_feedback, domain_feedback):
            if feedback is not None:
                feedback["document"] = document_name
                feedback["judge_call_mode"] = "combined"
                feedback["combined_call_id"] = call_id
                feedback["source_input_mode"] = prepared.get("source_input_mode", "text_excerpt")
                feedback["source_input_error"] = prepared.get("source_input_error", "")
                feedback.update(_document_identity_fields(prepared))
                _attach_judge_metadata(feedback, api, prepared, prompt, "combined", raw)

    if quality_feedback is None:
        prompt = _build_attached_pdf_prompt(single_payload, RUBRIC_QUALITY) if file_ref else _build_prompt(single_payload, RUBRIC_QUALITY)
        raw = ""
        try:
            raw = _call_judge(
                api, llm, prompt, use_env_proxy=use_env_proxy, file_ref=file_ref,
                strict_json_mode=bool(api.use_json_mode),
            )
            quality_feedback = extract_json_object(raw) or {"parse_error": True, "raw": raw}
        except Exception as exc:
            if _is_context_limit_error(exc):
                quality_feedback = _context_limit_feedback(document_name, exc, diagnostics)
            else:
                raise
        quality_feedback.update({
            "document": document_name,
            "judge_call_mode": "rubric1_fallback",
            "source_input_mode": prepared.get("source_input_mode", "text_excerpt"),
            "source_input_error": prepared.get("source_input_error", ""),
            **_document_identity_fields(prepared),
        })
        _attach_judge_metadata(quality_feedback, api, prepared, prompt, "rubric1_fallback", raw)
    if domain_feedback is None:
        prompt = _build_attached_pdf_prompt(single_payload, RUBRIC_DOMAIN) if file_ref else _build_prompt(single_payload, RUBRIC_DOMAIN)
        raw = ""
        try:
            raw = _call_judge(
                api, llm, prompt, use_env_proxy=use_env_proxy, file_ref=file_ref,
                strict_json_mode=bool(api.use_json_mode),
            )
            domain_feedback = extract_json_object(raw) or {"parse_error": True, "raw": raw}
        except Exception as exc:
            if _is_context_limit_error(exc):
                domain_feedback = _context_limit_feedback(document_name, exc, diagnostics)
            else:
                raise
        domain_feedback.update({
            "document": document_name,
            "judge_call_mode": "rubric2_fallback",
            "source_input_mode": prepared.get("source_input_mode", "text_excerpt"),
            "source_input_error": prepared.get("source_input_error", ""),
            **_document_identity_fields(prepared),
        })
        _attach_judge_metadata(domain_feedback, api, prepared, prompt, "rubric2_fallback", raw)
    return quality_feedback, domain_feedback


def _feedback_from_document_pairs(
    payload: dict[str, Any],
    pairs: list[tuple[dict[str, Any], dict[str, Any]]],
) -> tuple[dict[str, Any], dict[str, Any]]:
    quality_scores = []
    domain_scores = []
    for index, (quality, domain) in enumerate(pairs):
        name = str(payload["documents"][index].get("document", f"document_{index + 1}"))
        quality_scores.append(_extract_single_document_quality_score(quality, name))
        domain_scores.append(_extract_single_document_domain_score(domain, name))
    q_agg = _aggregate_quality_scores(quality_scores)
    d_agg = _aggregate_domain_scores(domain_scores)
    feedback_q = {
        "variant": payload.get("variant", ""), "overall_score": q_agg["computed_score"],
        "dimension_scores": q_agg["dimension_scores"], "per_document_scores": quality_scores,
        "strengths": _dedupe_preserve_order([str(x) for q, _ in pairs for x in _as_list(q.get("strengths"))]),
        "weaknesses": _dedupe_preserve_order([str(x) for q, _ in pairs for x in _as_list(q.get("weaknesses"))]),
        "critical_errors": _dedupe_preserve_order([str(x) for q, _ in pairs for x in _as_list(q.get("critical_errors"))]),
        "recommendation": "Aggregated from coordinated per-document judge calls.",
        "judge_scope": "per-document", "raw_document_feedback": [q for q, _ in pairs],
    }
    feedback_d = {
        "variant": payload.get("variant", ""), "domain_overall_score": d_agg["computed_score"],
        "dimension_scores": d_agg["dimension_scores"], "per_document_domain_scores": domain_scores,
        "strengths": _dedupe_preserve_order([str(x) for _, d in pairs for x in _as_list(d.get("strengths"))]),
        "weaknesses": _dedupe_preserve_order([str(x) for _, d in pairs for x in _as_list(d.get("weaknesses"))]),
        "critical_domain_errors": _dedupe_preserve_order([str(x) for _, d in pairs for x in _as_list(d.get("critical_domain_errors"))]),
        "recommendation": "Aggregated from coordinated per-document judge calls.",
        "judge_scope": "per-document", "raw_document_feedback": [d for _, d in pairs],
    }
    return feedback_q, feedback_d


def _expected_combined_contract_hashes(api: APIConfig, payload: dict[str, Any]) -> dict[str, str]:
    """Compute cache contracts without uploading PDFs or exposing local metadata."""
    expected: dict[str, str] = {}
    for document in payload.get("documents", []):
        if not isinstance(document, dict):
            continue
        prepared = dict(document)
        attached_pdf = _pdf_file_input_enabled(api)
        prepared["source_input_mode"] = "inline_pdf" if attached_pdf and api.api_type == "openai" else "text_excerpt"
        prompt = _build_combined_prompt({**payload, "documents": [prepared]}, attached_pdf=attached_pdf)
        expected[str(prepared.get("document", ""))] = _judge_contract_sha256(api, prepared, prompt, "combined")
    return expected


def _judge_payload_combined_per_document(
    api: APIConfig,
    llm: Any,
    payload: dict[str, Any],
    *,
    use_env_proxy: bool,
    progress_prefix: str,
    max_workers: int,
    cached_quality_row: dict[str, Any] | None,
    cached_domain_row: dict[str, Any] | None,
    required_source_mode: str,
    quality_fingerprint: str,
    domain_fingerprint: str,
) -> tuple[dict[str, Any], dict[str, Any]]:
    documents = payload.get("documents") if isinstance(payload.get("documents"), list) else []
    document_identities = {
        str(document.get("document", "")): _document_evaluation_identity(document)
        for document in documents if isinstance(document, dict)
    }
    contract_hashes = _expected_combined_contract_hashes(api, payload)
    q_cache = _valid_cached_document_judgements(
        cached_quality_row, "quality", required_source_mode,
        expected_document_identities=document_identities,
        expected_contract_hashes=contract_hashes,
        expected_judge_fingerprint=quality_fingerprint,
    )
    d_cache = _valid_cached_document_judgements(
        cached_domain_row, "domain", required_source_mode,
        expected_document_identities=document_identities,
        expected_contract_hashes=contract_hashes,
        expected_judge_fingerprint=domain_fingerprint,
    )
    pairs: list[tuple[dict[str, Any], dict[str, Any]] | None] = [None] * len(documents)
    worker_count = max(1, int(max_workers))

    def worker(index: int, document: dict[str, Any]):
        name = str(document.get("document", f"document_{index + 1}"))
        _log(f"{progress_prefix} document {index + 1}/{len(documents)}: {name}")
        return index, _judge_document_both_rubrics(
            api, llm, payload, document, use_env_proxy=use_env_proxy,
            cached_quality=q_cache.get(name), cached_domain=d_cache.get(name),
        )

    if worker_count == 1:
        for index, document in enumerate(documents):
            index, pair = worker(index, document)
            pairs[index] = pair
    else:
        with ThreadPoolExecutor(max_workers=worker_count) as executor:
            futures = [executor.submit(worker, index, document) for index, document in enumerate(documents)]
            for future in as_completed(futures):
                index, pair = future.result()
                pairs[index] = pair
    complete = [pair for pair in pairs if pair is not None]
    return _feedback_from_document_pairs(payload, complete)


def _judge_payload_per_document(
    api: APIConfig,
    llm: Any,
    payload: dict[str, Any],
    rubric: str,
    *,
    use_env_proxy: bool,
    progress_prefix: str,
    max_workers: int = 4,
    cached_row: dict[str, Any] | None = None,
    required_source_mode: str = "text",
    judge_fingerprint: str = "",
) -> dict[str, Any]:
    documents = payload.get("documents") if isinstance(payload.get("documents"), list) else []
    if not documents:
        return _empty_judge_result(payload, rubric)

    per_document_scores: list[dict[str, Any]] = [{} for _ in range(len(documents))]
    raw_feedbacks: list[dict[str, Any]] = [{} for _ in range(len(documents))]
    strengths_all: list[str] = []
    weaknesses_all: list[str] = []
    critical_errors_all: list[str] = []
    is_domain = "domain_overall_score" in rubric
    _lock = threading.Lock()
    worker_count = max(1, int(max_workers))
    cached_documents = _valid_cached_document_judgements(
        cached_row,
        "domain" if is_domain else "quality",
        required_source_mode=required_source_mode,
        expected_document_identities={
            str(document.get("document", "")): _document_evaluation_identity(document)
            for document in documents if isinstance(document, dict)
        },
        expected_judge_fingerprint=judge_fingerprint,
    )
    reusable_docs, documents_to_judge = _split_cached_documents(documents, cached_documents)
    for idx, cached in reusable_docs:
        per_document_scores[idx] = cached["score"]
        raw_feedbacks[idx] = cached["raw"]
        raw = cached["raw"]
        strengths_all.extend(str(item) for item in _as_list(raw.get("strengths")))
        weaknesses_all.extend(str(item) for item in _as_list(raw.get("weaknesses")))
        critical_errors_all.extend(str(item) for item in _as_list(raw.get("critical_errors") if not is_domain else raw.get("critical_domain_errors", [])))
    if reusable_docs:
        _log(f"{progress_prefix} reused {len(reusable_docs)}/{len(documents)} cached document judge result(s)")

    def _judge_one(idx: int, document: dict[str, Any]) -> None:
        document_name = str(document.get("document", f"document_{idx + 1}")) if isinstance(document, dict) else f"document_{idx + 1}"
        _log(f"{progress_prefix} document {idx + 1}/{len(documents)}: {document_name}")
        prepared_document = _prepare_document_source_input(api, llm, document)
        diagnostics = _document_input_diagnostics(
            api,
            prepared_document,
            prepared_document.get("source_input_mode", "text_excerpt"),
        )
        _log_document_input_diagnostics(progress_prefix, document_name, diagnostics)
        single_payload = {**payload, "documents": [prepared_document]}
        file_ref = str(prepared_document.get("file_ref", ""))
        prompt = _build_attached_pdf_prompt(single_payload, rubric) if file_ref else _build_prompt(single_payload, rubric)
        try:
            raw = _call_judge(
                api, llm, prompt, use_env_proxy=use_env_proxy, file_ref=file_ref,
                strict_json_mode=bool(api.use_json_mode),
            )
            feedback = extract_json_object(raw) or {"parse_error": True, "raw": raw, "document": document_name}
        except Exception as exc:
            if _is_context_limit_error(exc):
                feedback = _context_limit_feedback(document_name, exc, diagnostics)
            else:
                raise
        feedback["document"] = document_name
        feedback["source_input_mode"] = prepared_document.get("source_input_mode", "text_excerpt")
        feedback["source_input_error"] = prepared_document.get("source_input_error", "")
        feedback.update(_document_identity_fields(prepared_document))
        _attach_judge_metadata(feedback, api, prepared_document, prompt, "single_rubric", raw)
        if is_domain:
            doc_score = _extract_single_document_domain_score(feedback, document_name)
        else:
            doc_score = _extract_single_document_quality_score(feedback, document_name)
        with _lock:
            per_document_scores[idx] = doc_score
            raw_feedbacks[idx] = feedback
            strengths_all.extend(str(item) for item in _as_list(feedback.get("strengths")))
            weaknesses_all.extend(str(item) for item in _as_list(feedback.get("weaknesses")))
            critical_errors_all.extend(str(item) for item in _as_list(feedback.get("critical_errors") if not is_domain else feedback.get("critical_domain_errors", [])))

    if worker_count == 1:
        for idx, document in documents_to_judge:
            _judge_one(idx, document)
    else:
        with ThreadPoolExecutor(max_workers=worker_count) as executor:
            futures = {executor.submit(_judge_one, i, doc): i for i, doc in documents_to_judge}
            for future in as_completed(futures):
                try:
                    future.result()
                except Exception as exc:
                    idx = futures[future]
                    document_name = str(documents[idx].get("document", f"document_{idx + 1}")) if isinstance(documents[idx], dict) else f"document_{idx + 1}"
                    _log(f"{progress_prefix} document {idx + 1}/{len(documents)} FAILED: {document_name} ({exc})")
                    with _lock:
                        per_document_scores[idx] = {"document": document_name, "parse_error": True, "error": str(exc)}
                        raw_feedbacks[idx] = {"parse_error": True, "raw": str(exc), "document": document_name}

    if is_domain:
        aggregate = _aggregate_domain_scores(per_document_scores)
        return {
            "variant": payload.get("variant", ""),
            "domain_overall_score": aggregate["computed_score"],
            "dimension_scores": aggregate["dimension_scores"],
            "per_document_domain_scores": per_document_scores,
            "strengths": _dedupe_preserve_order(strengths_all),
            "weaknesses": _dedupe_preserve_order(weaknesses_all),
            "critical_domain_errors": _dedupe_preserve_order(critical_errors_all),
            "recommendation": "Aggregated from independent per-document domain judge calls.",
            "judge_scope": "per-document",
            "raw_document_feedback": raw_feedbacks,
        }
    else:
        aggregate = _aggregate_quality_scores(per_document_scores)
        return {
            "variant": payload.get("variant", ""),
            "overall_score": aggregate["computed_score"],
            "dimension_scores": aggregate["dimension_scores"],
            "per_document_scores": per_document_scores,
            "strengths": _dedupe_preserve_order(strengths_all),
            "weaknesses": _dedupe_preserve_order(weaknesses_all),
            "critical_errors": _dedupe_preserve_order(critical_errors_all),
            "recommendation": "Aggregated from independent per-document quality judge calls.",
            "judge_scope": "per-document",
            "raw_document_feedback": raw_feedbacks,
        }


def _valid_cached_document_judgements(
    row: dict[str, Any] | None,
    kind: str,
    required_source_mode: str = "text",
    expected_document_identities: dict[str, str] | None = None,
    expected_contract_hashes: dict[str, str] | None = None,
    expected_judge_fingerprint: str = "",
) -> dict[str, dict[str, dict[str, Any]]]:
    """Return valid cached per-document judge outputs keyed by document name."""
    if not isinstance(row, dict):
        return {}
    if expected_judge_fingerprint and str(row.get("judge_fingerprint", "")) != expected_judge_fingerprint:
        return {}
    feedback = row.get("feedback", {})
    if not isinstance(feedback, dict):
        return {}
    is_domain = kind == "domain"
    score_key = "per_document_domain_scores" if is_domain else "per_document_scores"
    dimensions = DOMAIN_DIMS if is_domain else QUALITY_DIMS
    score_items = feedback.get(score_key, [])
    raw_items = feedback.get("raw_document_feedback", [])
    if not isinstance(score_items, list):
        return {}
    raw_by_doc: dict[str, dict[str, Any]] = {}
    if isinstance(raw_items, list):
        for raw in raw_items:
            if not isinstance(raw, dict):
                continue
            doc_name = str(raw.get("document", ""))
            source_mode = str(raw.get("source_input_mode", ""))
            mode_matches = (
                source_mode in {"inline_pdf", "provider_file"}
                if required_source_mode == "pdf"
                else source_mode not in {"inline_pdf", "provider_file"}
            )
            if doc_name and not raw.get("parse_error") and mode_matches:
                raw_by_doc[doc_name] = raw

    cached: dict[str, dict[str, dict[str, Any]]] = {}
    identity_keys = ("source_sha256", "reviewed_extraction_sha256", "judge_contract_sha256")
    for score in score_items:
        if not _is_valid_score_item(score, dimensions):
            continue
        doc_name = str(score.get("document", ""))
        if not doc_name:
            continue
        raw = raw_by_doc.get(doc_name)
        if raw is None or any(not str(raw.get(key, "")).strip() for key in identity_keys):
            continue
        if expected_document_identities is not None and (
            expected_document_identities.get(doc_name) != _document_evaluation_identity(raw)
        ):
            continue
        if expected_contract_hashes is not None and (
            expected_contract_hashes.get(doc_name) != str(raw.get("judge_contract_sha256", ""))
        ):
            continue
        cached[doc_name] = {"score": dict(score), "raw": dict(raw)}
    return cached


def _split_cached_documents(
    documents: list[dict[str, Any]],
    cached_documents: dict[str, dict[str, dict[str, Any]]],
) -> tuple[list[tuple[int, dict[str, dict[str, Any]]]], list[tuple[int, dict[str, Any]]]]:
    reusable: list[tuple[int, dict[str, dict[str, Any]]]] = []
    missing: list[tuple[int, dict[str, Any]]] = []
    for idx, document in enumerate(documents):
        document_name = str(document.get("document", f"document_{idx + 1}")) if isinstance(document, dict) else f"document_{idx + 1}"
        cached = cached_documents.get(document_name)
        identities_match = cached is not None and all(
            str(cached["raw"].get(key, "")) == str(document.get(key, ""))
            for key in ("source_sha256", "reviewed_extraction_sha256", "canonical_reviewed_extraction_sha256")
        )
        if not identities_match:
            missing.append((idx, document))
        else:
            reusable.append((idx, cached))
    return reusable, missing


def _log(message: str) -> None:
    """Print a timestamped progress line for long-running external judge calls."""
    print(f"{time.strftime('%Y-%m-%d %H:%M:%S')} {message}", flush=True)


def _empty_judge_result(payload: dict[str, Any], rubric: str) -> dict[str, Any]:
    """Return a zero-score result when there are no documents to judge."""
    is_domain = "domain_overall_score" in rubric
    if is_domain:
        return {
            "variant": payload.get("variant", ""),
            "domain_overall_score": 0.0,
            "dimension_scores": {d: 0 for d in DOMAIN_DIMS},
            "per_document_domain_scores": [],
            "strengths": [],
            "weaknesses": [],
            "critical_domain_errors": [],
            "recommendation": "No documents to judge.",
            "judge_scope": "per-document",
            "raw_document_feedback": [],
        }
    return {
        "variant": payload.get("variant", ""),
        "overall_score": 0.0,
        "dimension_scores": {d: 0 for d in QUALITY_DIMS},
        "per_document_scores": [],
        "strengths": [],
        "weaknesses": [],
        "critical_errors": [],
        "recommendation": "No documents to judge.",
        "judge_scope": "per-document",
        "raw_document_feedback": [],
    }


def _call_judge(
    api: APIConfig,
    llm: Any,
    prompt: str,
    *,
    use_env_proxy: bool,
    file_ref: str = "",
    strict_json_mode: bool = False,
) -> str:
    system_prompt = JUDGE_SYSTEM_PROMPT
    max_attempts = 3
    for attempt in range(max_attempts):
        if file_ref:
            if llm is None or not callable(getattr(llm, "generate_with_file", None)):
                raise RuntimeError("PDF-backed judge requires llm.generate_with_file(...)")
            raw = str(
                llm.generate_with_file(
                    file_ref, prompt, system_prompt=system_prompt, json_mode=True, strict_json_mode=strict_json_mode
                )
                or ""
            )
        elif api.api_type == "openai":
            raw = _call_openai_compatible_http(api, system_prompt, prompt, use_env_proxy=use_env_proxy)
        else:
            raw = generate_text(llm, prompt, system_prompt=system_prompt, json_mode=True)
        if raw.strip():
            return raw
        if attempt < max_attempts - 1:
            delay = min(60.0, 3.0 * (2 ** attempt))
            print(f"judge empty response retry {attempt + 1}/{max_attempts - 1} after {delay:.1f}s")
            time.sleep(delay)
    print(f"WARNING: judge returned empty response after {max_attempts} attempts — recording as parse_error (scored as 0)")
    return ""


def _extract_chat_content(body: str) -> str:
    """Safely extract message content from a chat completions response body.

    Returns the content string, or "" if the body is malformed, missing keys,
    or content is null/empty. This avoids letting a single malformed API
    response crash the judge loop.
    """
    try:
        parsed = json.loads(body)
    except json.JSONDecodeError:
        return ""
    try:
        return str(parsed["choices"][0]["message"]["content"] or "")
    except (KeyError, IndexError, TypeError):
        return ""


def _HAS_VERSION_SUFFIX(base_url: str) -> bool:
    """True if base_url ends with a /v<digits> version segment (e.g. /v1, /v3)."""
    if "/" not in base_url:
        return False
    last = base_url.rsplit("/", 1)[-1]
    return len(last) >= 2 and last[0] == "v" and last[1:].isdigit()


def _call_openai_compatible_http(api: APIConfig, system_prompt: str, prompt: str, *, use_env_proxy: bool) -> str:
    """Call OpenAI-compatible chat completions without importing the OpenAI SDK."""
    base_url = str(api.base_url or "https://api.openai.com/v1").rstrip("/")
    # apinebula 等中转 base_url 可能不含 /v1（生成阶段靠 openai SDK 自动补全，
    # 但本函数手工拼接，需保证路径形如 .../vN/chat/completions，否则返回 405）。
    # 只在 base_url 末尾没有 /v<数字> 版本段时才补 /v1，避免破坏火山引擎 /api/v3 等已有版本路径。
    if not _HAS_VERSION_SUFFIX(base_url):
        base_url = f"{base_url}/v1"
    url = f"{base_url}/chat/completions"
    payload: dict[str, Any] = {
        "model": api.model,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": prompt},
        ],
        "temperature": api.temperature,
        "max_tokens": api.max_tokens,
    }
    if api.use_json_mode:
        payload["response_format"] = {"type": "json_object"}
    data = json.dumps(payload).encode("utf-8")

    max_attempts = 3
    for attempt in range(max_attempts):
        # Build a fresh request each attempt (urllib.request.Request data can only be read once)
        # apinebula 等中转走 Cloudflare，裸 urllib 的 Python-urllib UA 会被 1010 拦截。
        # 补浏览器风格 headers，使 judge 请求与生成阶段(LLMClient/openai SDK)一致。
        headers = {
            "Authorization": f"Bearer {api.api_key}",
            "Content-Type": "application/json",
            "Accept": "application/json",
            "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/126.0.0.0 Safari/537.36",
        }
        request = urllib.request.Request(url, data=data, headers=headers, method="POST")
        opener = urllib.request.build_opener() if use_env_proxy else urllib.request.build_opener(urllib.request.ProxyHandler({}))
        try:
            with opener.open(request, timeout=api.request_timeout_sec) as response:
                body = response.read().decode("utf-8")
            content = _extract_chat_content(body)
            if content.strip():
                return content
            print(f"judge HTTP 200 but empty/null content on attempt {attempt + 1}: {body[:500]}")
        except urllib.error.HTTPError as exc:
            body = exc.read().decode("utf-8", errors="replace")
            # Rate limit — retry with exponential backoff
            if exc.code == 429 and attempt < max_attempts - 1:
                delay = min(120.0, 30.0 * (2 ** attempt))
                print(f"judge HTTP 429 retry {attempt + 1}/{max_attempts - 1} after {delay:.1f}s: {body[:500]}")
                time.sleep(delay)
                continue
            # Server error — retry with backoff
            if exc.code >= 500 and attempt < max_attempts - 1:
                delay = min(60.0, 5.0 * (2 ** attempt))
                print(f"judge HTTP {exc.code} retry {attempt + 1}/{max_attempts - 1} after {delay:.1f}s: {body[:500]}")
                time.sleep(delay)
                continue
            raise RuntimeError(f"judge HTTP error {exc.code}: {body}") from exc
        except (urllib.error.URLError, socket.timeout, TimeoutError, OSError) as exc:
            if attempt < max_attempts - 1:
                delay = min(30.0, 2.0 * (2 ** attempt))
                print(f"judge connection/timeout retry {attempt + 1}/{max_attempts - 1} after {delay:.1f}s: {exc}")
                time.sleep(delay)
                continue
            raise RuntimeError(f"judge connection/timeout error after {max_attempts} attempts: {exc}") from exc
    raise RuntimeError("unreachable judge HTTP retry state")


def _normalize_quality_row(
    variant: str,
    paths: dict[str, str],
    feedback: dict[str, Any],
    payload: dict[str, Any],
    judge_fingerprint: str = "",
) -> dict[str, Any]:
    documents = payload.get("documents", []) if isinstance(payload.get("documents"), list) else []
    pdf_truncated_count = sum(1 for d in documents if d.get("pdf_text_stats", {}).get("truncated"))
    extraction_truncated_count = sum(1 for d in documents if d.get("reviewed_extraction_stats", {}).get("truncated"))

    scores = feedback.get("dimension_scores") if isinstance(feedback.get("dimension_scores"), dict) else {}
    scores = _canonical_quality_scores(scores)
    aggregate = _aggregate_quality_scores(feedback.get("per_document_scores"))
    has_per_document_scores = isinstance(feedback.get("per_document_scores"), list)
    if has_per_document_scores and aggregate["is_complete"]:
        scores = aggregate["dimension_scores"]
        computed = aggregate["computed_score"]
        overall = computed
        score_source = "per_document_average"
    elif has_per_document_scores:
        scores = aggregate["dimension_scores"]
        computed = None
        overall = None
        score_source = "incomplete_per_document"
    else:
        computed = _weighted_quality_score(scores)
        overall = computed
        score_source = "variant_dimension_scores"
    issue_counts = _score_issue_counts(feedback, "quality")

    return {
        "variant": variant,
        "overall_score": overall,
        "computed_score": computed,
        "coverage": scores.get("coverage"),
        "accuracy": scores.get("accuracy"),
        "specificity": scores.get("specificity"),
        "usability": scores.get("usability"),
        "score_source": score_source,
        "document_count": len(documents),
        "valid_document_count": aggregate["valid_document_count"],
        "evaluation_complete": aggregate["is_complete"] if has_per_document_scores else True,
        **issue_counts,
        "pdf_truncated_count": pdf_truncated_count,
        "extraction_truncated_count": extraction_truncated_count,
        "schema_path": paths["schema"],
        "extraction_path": paths["extractions"],
        "judge_fingerprint": judge_fingerprint,
        "document_inputs": _document_input_summaries(documents, feedback.get("raw_document_feedback")),
        "feedback": feedback,
    }


def _normalize_domain_row(
    variant: str,
    paths: dict[str, str],
    feedback: dict[str, Any],
    payload: dict[str, Any],
    judge_fingerprint: str = "",
) -> dict[str, Any]:
    documents = payload.get("documents", []) if isinstance(payload.get("documents"), list) else []
    pdf_truncated_count = sum(1 for d in documents if d.get("pdf_text_stats", {}).get("truncated"))
    extraction_truncated_count = sum(1 for d in documents if d.get("reviewed_extraction_stats", {}).get("truncated"))

    scores = feedback.get("dimension_scores") if isinstance(feedback.get("dimension_scores"), dict) else {}
    scores = _canonical_domain_scores(scores)
    aggregate = _aggregate_domain_scores(feedback.get("per_document_domain_scores"))
    has_per_document_scores = isinstance(feedback.get("per_document_domain_scores"), list)
    if has_per_document_scores and aggregate["is_complete"]:
        scores = aggregate["dimension_scores"]
        computed = aggregate["computed_score"]
        overall = computed
        score_source = "per_document_average"
    elif has_per_document_scores:
        scores = aggregate["dimension_scores"]
        computed = None
        overall = None
        score_source = "incomplete_per_document"
    else:
        computed = _weighted_domain_score(scores)
        overall = computed
        score_source = "variant_dimension_scores"
    issue_counts = _score_issue_counts(feedback, "domain")

    return {
        "variant": variant,
        "domain_overall_score": overall,
        "domain_computed_score": computed,
        "causal_linking": scores.get("causal_linking"),
        "parameter_alignment": scores.get("parameter_alignment"),
        "mechanistic_fidelity": scores.get("mechanistic_fidelity"),
        "micro_macro_distinction": scores.get("micro_macro_distinction"),
        "score_source": score_source,
        "document_count": len(documents),
        "valid_document_count": aggregate["valid_document_count"],
        "evaluation_complete": aggregate["is_complete"] if has_per_document_scores else True,
        **issue_counts,
        "pdf_truncated_count": pdf_truncated_count,
        "extraction_truncated_count": extraction_truncated_count,
        "schema_path": paths["schema"],
        "extraction_path": paths["extractions"],
        "judge_fingerprint": judge_fingerprint,
        "document_inputs": _document_input_summaries(documents, feedback.get("raw_document_feedback")),
        "feedback": feedback,
    }


# --- quality scoring helpers ---

QUALITY_DIMS = ("coverage", "accuracy", "specificity", "usability")
DOMAIN_DIMS = ("causal_linking", "parameter_alignment", "mechanistic_fidelity", "micro_macro_distinction")


def _weighted_quality_score(scores: dict[str, Any]) -> float:
    try:
        coverage = _score_0_to_10(scores.get("coverage", 0))
        accuracy = _score_0_to_10(scores.get("accuracy", 0))
        specificity = _score_0_to_10(scores.get("specificity", 0))
        usability = _score_0_to_10(scores.get("usability", 0))
    except (TypeError, ValueError):
        return 0.0
    return round(coverage * 0.35 + accuracy * 0.35 + specificity * 0.20 + usability * 0.10, 3)


def _weighted_domain_score(scores: dict[str, Any]) -> float:
    try:
        cl = _score_0_to_10(scores.get("causal_linking", 0))
        pa = _score_0_to_10(scores.get("parameter_alignment", 0))
        mf = _score_0_to_10(scores.get("mechanistic_fidelity", 0))
        mmd = _score_0_to_10(scores.get("micro_macro_distinction", 0))
    except (TypeError, ValueError):
        return 0.0
    return round(cl * 0.30 + pa * 0.30 + mf * 0.25 + mmd * 0.15, 3)


def _score_0_to_10(value: Any) -> float:
    return max(0.0, min(10.0, float(value)))


def _aggregate_quality_scores(scores_value: Any) -> dict[str, Any]:
    if not isinstance(scores_value, list):
        return {"document_count": 0, "valid_document_count": 0, "is_complete": False, "dimension_scores": {}, "computed_score": None}
    document_count = len(scores_value)
    usable = [
        _canonical_quality_scores(item)
        for item in scores_value
        if _is_valid_score_item(item, QUALITY_DIMS)
    ]
    if not usable:
        return {"document_count": document_count, "valid_document_count": 0, "is_complete": False, "dimension_scores": {}, "computed_score": None}
    dimensions = {}
    for key in QUALITY_DIMS:
        values = [_score_0_to_10(item.get(key, 0)) for item in usable]
        dimensions[key] = round(sum(values) / len(values), 3)
    return {
        "document_count": document_count,
        "valid_document_count": len(usable),
        "is_complete": len(usable) == document_count,
        "dimension_scores": dimensions,
        "computed_score": _weighted_quality_score(dimensions) if len(usable) == document_count else None,
    }


def _aggregate_domain_scores(scores_value: Any) -> dict[str, Any]:
    if not isinstance(scores_value, list):
        return {"document_count": 0, "valid_document_count": 0, "is_complete": False, "dimension_scores": {}, "computed_score": None}
    document_count = len(scores_value)
    usable = [
        _canonical_domain_scores(item)
        for item in scores_value
        if _is_valid_score_item(item, DOMAIN_DIMS)
    ]
    if not usable:
        return {"document_count": document_count, "valid_document_count": 0, "is_complete": False, "dimension_scores": {}, "computed_score": None}
    dimensions = {}
    for key in DOMAIN_DIMS:
        values = [_score_0_to_10(item.get(key, 0)) for item in usable]
        dimensions[key] = round(sum(values) / len(values), 3)
    return {
        "document_count": document_count,
        "valid_document_count": len(usable),
        "is_complete": len(usable) == document_count,
        "dimension_scores": dimensions,
        "computed_score": _weighted_domain_score(dimensions) if len(usable) == document_count else None,
    }


def _extract_single_document_quality_score(feedback: dict[str, Any], fallback_document: str) -> dict[str, Any]:
    if feedback.get("parse_error"):
        return {
            "document": str(feedback.get("document") or fallback_document),
            "parse_error": True,
            "raw": feedback.get("raw", ""),
        }
    per_docs = feedback.get("per_document_scores")
    if isinstance(per_docs, list) and per_docs and isinstance(per_docs[0], dict):
        score = _canonical_quality_scores(per_docs[0])
    else:
        score = {}
    dimensions = _canonical_quality_scores(feedback.get("dimension_scores") if isinstance(feedback.get("dimension_scores"), dict) else {})
    for key in QUALITY_DIMS:
        if key not in score and key in dimensions:
            score[key] = dimensions[key]
    score["document"] = str(score.get("document") or fallback_document)
    score.setdefault("major_errors", _as_list(feedback.get("critical_errors")))
    score.setdefault("missing_key_information", [])
    return score


def _extract_single_document_domain_score(feedback: dict[str, Any], fallback_document: str) -> dict[str, Any]:
    if feedback.get("parse_error"):
        return {
            "document": str(feedback.get("document") or fallback_document),
            "parse_error": True,
            "raw": feedback.get("raw", ""),
        }
    per_docs = feedback.get("per_document_domain_scores")
    if isinstance(per_docs, list) and per_docs and isinstance(per_docs[0], dict):
        score = _canonical_domain_scores(per_docs[0])
    else:
        score = {}
    dimensions = _canonical_domain_scores(feedback.get("dimension_scores") if isinstance(feedback.get("dimension_scores"), dict) else {})
    for key in DOMAIN_DIMS:
        if key not in score and key in dimensions:
            score[key] = dimensions[key]
    score["document"] = str(score.get("document") or fallback_document)
    score.setdefault("domain_errors", _as_list(feedback.get("critical_domain_errors")))
    score.setdefault("missing_domain_logic", [])
    return score


def _canonical_quality_scores(scores: dict[str, Any]) -> dict[str, Any]:
    """Normalize quality rubric output to standard keys."""
    normalized = dict(scores)
    if "accuracy" not in normalized and "faithfulness" in normalized:
        normalized["accuracy"] = normalized.get("faithfulness")
    if "usability" not in normalized:
        for alias in ("extraction_usability", "readability_usability", "schema_usability"):
            if alias in normalized:
                normalized["usability"] = normalized.get(alias)
                break
    return normalized


def _canonical_domain_scores(scores: dict[str, Any]) -> dict[str, Any]:
    """Pass through domain scores unchanged."""
    return dict(scores)


def _is_valid_score_item(item: Any, dimensions: tuple[str, ...]) -> bool:
    if not isinstance(item, dict) or item.get("parse_error"):
        return False
    return all(key in item and item.get(key) is not None for key in dimensions)


def _emit_score_issue_warnings(quality_rows: list[dict[str, Any]], domain_rows: list[dict[str, Any]]) -> None:
    warnings = _score_issue_warnings(quality_rows, "quality") + _score_issue_warnings(domain_rows, "domain")
    if not warnings:
        return
    print("\n" + "=" * 60, flush=True)
    print("WARNING: zero or invalid judge scores detected", flush=True)
    print("Inspect these rows before using aggregate results.", flush=True)
    print("=" * 60, flush=True)
    for warning in warnings:
        print(warning, flush=True)
    print("=" * 60 + "\n", flush=True)


def _score_issue_warnings(rows: list[dict[str, Any]], kind: str) -> list[str]:
    result: list[str] = []
    dims = DOMAIN_DIMS if kind == "domain" else QUALITY_DIMS
    doc_key = "per_document_domain_scores" if kind == "domain" else "per_document_scores"
    score_key = "domain_overall_score" if kind == "domain" else "overall_score"
    for row in rows:
        if not isinstance(row, dict):
            continue
        variant = str(row.get("variant", "unknown"))
        try:
            overall = _score_0_to_10(row.get(score_key, 0))
        except (TypeError, ValueError):
            overall = 0.0
        if overall <= 0.0:
            result.append(f"  [{variant}] {kind} variant zero score")
        feedback = row.get("feedback") if isinstance(row.get("feedback"), dict) else {}
        scores = feedback.get(doc_key) if isinstance(feedback.get(doc_key), list) else []
        for idx, score in enumerate(scores):
            if not isinstance(score, dict):
                continue
            document = str(score.get("document") or f"document_{idx + 1}")
            if not _is_valid_score_item(score, dims):
                result.append(f"  [{variant}] {kind} document invalid score: {document}")
                continue
            weighted = _weighted_domain_score(score) if kind == "domain" else _weighted_quality_score(score)
            if weighted <= 0.0:
                result.append(f"  [{variant}] {kind} document zero score: {document}")
    return _dedupe_preserve_order(result)


def _score_issue_counts(feedback: dict[str, Any], kind: str) -> dict[str, int]:
    dims = DOMAIN_DIMS if kind == "domain" else QUALITY_DIMS
    doc_key = "per_document_domain_scores" if kind == "domain" else "per_document_scores"
    if not isinstance(feedback, dict):
        return {
            "parse_error_document_count": 0,
            "context_limit_document_count": 0,
            "invalid_score_document_count": 0,
            "zero_score_document_count": 0,
        }
    scores = feedback.get(doc_key) if isinstance(feedback.get(doc_key), list) else []
    raw_docs = feedback.get("raw_document_feedback") if isinstance(feedback.get("raw_document_feedback"), list) else []
    parse_error_count = sum(1 for item in raw_docs if isinstance(item, dict) and item.get("parse_error"))
    context_limit_count = sum(1 for item in raw_docs if isinstance(item, dict) and item.get("context_limit_error"))
    invalid_count = 0
    zero_count = 0
    per_doc_parse_errors = 0
    for item in scores:
        if not isinstance(item, dict):
            continue
        if item.get("parse_error"):
            per_doc_parse_errors += 1
            continue
        if not _is_valid_score_item(item, dims):
            invalid_count += 1
            continue
        weighted = _weighted_domain_score(item) if kind == "domain" else _weighted_quality_score(item)
        if weighted <= 0.0:
            zero_count += 1
    return {
        "parse_error_document_count": parse_error_count or per_doc_parse_errors,
        "context_limit_document_count": context_limit_count,
        "invalid_score_document_count": invalid_count,
        "zero_score_document_count": zero_count,
    }


def _as_list(value: Any) -> list[Any]:
    if isinstance(value, list):
        return value
    if value in (None, ""):
        return []
    return [value]


def _dedupe_preserve_order(values: list[str]) -> list[str]:
    seen = set()
    result = []
    for value in values:
        if value in seen:
            continue
        seen.add(value)
        result.append(value)
    return result


def _read_pdf_excerpt_with_stats(path_text: str, max_chars: int) -> tuple[str, dict[str, Any]]:
    path = Path(path_text)
    if not path.exists():
        text = f"PDF_NOT_FOUND: {path_text}"
        return text[:max_chars], {"original_chars": len(text), "used_chars": min(len(text), max_chars), "truncated": len(text) > max_chars}
    try:
        text = read_document_text(path).text
        return _truncate_with_stats(text, max_chars)
    except Exception as exc:
        text = f"PDF_READ_ERROR: {type(exc).__name__}: {exc}"
        return _truncate_with_stats(text, max_chars)


def _read_text_with_stats(path: Path, max_chars: int) -> tuple[str, dict[str, Any]]:
    return _truncate_with_stats(path.read_text(encoding="utf-8", errors="replace"), max_chars)


def _truncate_with_stats(text: str, max_chars: int) -> tuple[str, dict[str, Any]]:
    limit = int(max_chars)
    if limit <= 0:
        return text, {"original_chars": len(text), "used_chars": len(text), "truncated": False}
    used = text[:limit]
    return used, {"original_chars": len(text), "used_chars": len(used), "truncated": len(text) > limit}


def _empty_text_stats() -> dict[str, Any]:
    return {"original_chars": 0, "used_chars": 0, "truncated": False}


def _copy_quality_row_for_variant(base: dict[str, Any], new_variant: str, new_paths: dict[str, str]) -> dict[str, Any]:
    """Duplicate a quality row for a variant that shares the same extraction root."""
    row = dict(base)
    row["variant"] = new_variant
    row["schema_path"] = new_paths["schema"]
    row["extraction_path"] = new_paths["extractions"]
    # Update document_inputs to reflect the new variant/paths.
    row["document_inputs"] = [
        {**doc, "schema_path": new_paths["schema"], "extraction_path": new_paths["extractions"]}
        for doc in row.get("document_inputs", [])
    ]
    feedback = row.get("feedback")
    if isinstance(feedback, dict):
        feedback = dict(feedback)
        feedback["variant"] = new_variant
        # Update per-document scores variant tag.
        for doc_score in feedback.get("per_document_scores") or feedback.get("per_document_domain_scores") or []:
            if isinstance(doc_score, dict):
                doc_score["variant"] = new_variant
        row["feedback"] = feedback
    return row


def _copy_domain_row_for_variant(base: dict[str, Any], new_variant: str, new_paths: dict[str, str]) -> dict[str, Any]:
    """Duplicate a domain row for a variant that shares the same extraction root."""
    row = dict(base)
    row["variant"] = new_variant
    row["schema_path"] = new_paths["schema"]
    row["extraction_path"] = new_paths["extractions"]
    row["document_inputs"] = [
        {**doc, "schema_path": new_paths["schema"], "extraction_path": new_paths["extractions"]}
        for doc in row.get("document_inputs", [])
    ]
    feedback = row.get("feedback")
    if isinstance(feedback, dict):
        feedback = dict(feedback)
        feedback["variant"] = new_variant
        for doc_score in feedback.get("per_document_domain_scores") or []:
            if isinstance(doc_score, dict):
                doc_score["variant"] = new_variant
        row["feedback"] = feedback
    return row


def _document_input_summaries(
    documents: list[dict[str, Any]],
    raw_feedbacks: Any = None,
) -> list[dict[str, Any]]:
    raw_by_document = {
        str(item.get("document", "")): item
        for item in raw_feedbacks
        if isinstance(item, dict) and item.get("document")
    } if isinstance(raw_feedbacks, list) else {}
    summaries = []
    for document in documents:
        raw = raw_by_document.get(str(document.get("document", "")), {})
        summaries.append(
            {
                "document": document.get("document", ""),
                "source_file": document.get("source_file", ""),
                "source_sha256": document.get("source_sha256", ""),
                "reviewed_extraction_file": document.get("reviewed_extraction_file", ""),
                "reviewed_extraction_sha256": document.get("reviewed_extraction_sha256", ""),
                "canonical_reviewed_extraction_sha256": document.get("canonical_reviewed_extraction_sha256", ""),
                "judge_contract_sha256": raw.get("judge_contract_sha256", ""),
                "judge_prompt_sha256": raw.get("judge_prompt_sha256", ""),
                "source_input_mode": raw.get("source_input_mode", document.get("source_input_mode", "text_excerpt")),
                "source_input_error": raw.get("source_input_error", document.get("source_input_error", "")),
                "pdf_text_stats": document.get("pdf_text_stats", {}),
                "reviewed_extraction_stats": document.get("reviewed_extraction_stats", {}),
            }
        )
    return summaries


def _document_identity_fields(document: dict[str, Any]) -> dict[str, str]:
    """Copy immutable pairing identities into persisted judge feedback."""
    return {
        key: str(document.get(key, ""))
        for key in (
            "source_file",
            "source_sha256",
            "reviewed_extraction_file",
            "reviewed_extraction_sha256",
        )
    }


def _document_contract_fields(raw: dict[str, Any]) -> dict[str, str]:
    return {key: str(raw.get(key, "")) for key in ("judge_contract_sha256", "judge_prompt_sha256")}


def _document_evaluation_identity(document: dict[str, Any]) -> str:
    """Return a stable identity for one PDF/extraction pair."""
    material = "\n".join(
        str(document.get(key, ""))
        for key in ("document", "source_sha256", "reviewed_extraction_sha256")
    )
    return hashlib.sha256(material.encode("utf-8")).hexdigest()


def _is_zero_score_row(row: dict[str, Any], kind: str) -> bool:
    """Return True if a cached row is a parse error / empty judge result.

    Three signals indicate a row should be re-judged:
    1. The stored feedback has an explicit ``parse_error`` flag at the top level
       (variant-level judge returned empty after all retries).
    2. Any per-document feedback entry has a ``parse_error`` flag (at least one
       document's judge call failed).
    3. The overall score is negative (< 0.0), which is a sentinel for
       unparseable judge output.

    A legitimate 0.0 score without any parse_error flag is kept as valid.
    """
    if not isinstance(row, dict):
        return False
    feedback = row.get("feedback", {})
    if isinstance(feedback, dict):
        if feedback.get("parse_error"):
            return True
        raw_docs = feedback.get("raw_document_feedback", [])
        if isinstance(raw_docs, list) and any(
            isinstance(d, dict) and d.get("parse_error") for d in raw_docs
        ):
            return True
        score_key = "per_document_domain_scores" if kind == "domain" else "per_document_scores"
        dimensions = DOMAIN_DIMS if kind == "domain" else QUALITY_DIMS
        doc_scores = feedback.get(score_key, [])
        if isinstance(doc_scores, list) and any(
            isinstance(d, dict) and not _is_valid_score_item(d, dimensions) for d in doc_scores
        ):
            return True
    if kind == "domain":
        score = row.get("domain_overall_score", row.get("domain_computed_score", 0))
    else:
        score = row.get("overall_score", row.get("computed_score", 0))
    try:
        return float(score) < 0.0
    except (TypeError, ValueError):
        return True


def _row_matches_source_mode(row: dict[str, Any], required_source_mode: str) -> bool:
    feedback = row.get("feedback") if isinstance(row.get("feedback"), dict) else {}
    raw_items = feedback.get("raw_document_feedback") if isinstance(feedback.get("raw_document_feedback"), list) else []
    modes = {
        str(item.get("source_input_mode", ""))
        for item in raw_items
        if isinstance(item, dict) and not item.get("parse_error")
    }
    if required_source_mode == "pdf":
        return bool(modes) and modes.issubset({"inline_pdf", "provider_file"})
    return not modes or modes.isdisjoint({"inline_pdf", "provider_file"})


def _variant_row_matches_payload(
    row: dict[str, Any] | None,
    payload: dict[str, Any],
    required_source_mode: str,
    is_domain: bool = False,
    judge_fingerprint: str = "",
) -> bool:
    """Return whether a complete cached row proves it judged this exact payload."""
    if not isinstance(row, dict) or _is_zero_score_row(row, "domain" if is_domain else "quality"):
        return False
    if not _row_matches_source_mode(row, required_source_mode):
        return False
    if judge_fingerprint and str(row.get("judge_fingerprint", "")) != judge_fingerprint:
        return False
    cached_inputs = row.get("document_inputs")
    documents = payload.get("documents")
    if not isinstance(cached_inputs, list) or not isinstance(documents, list) or len(cached_inputs) != len(documents):
        return False
    expected = {
        (
            str(document.get("document", "")),
            str(document.get("source_sha256", "")),
            str(document.get("reviewed_extraction_sha256", "")),
        )
        for document in documents
        if isinstance(document, dict)
    }
    cached = {
        (
            str(document.get("document", "")),
            str(document.get("source_sha256", "")),
            str(document.get("reviewed_extraction_sha256", "")),
        )
        for document in cached_inputs
        if isinstance(document, dict)
    }
    return bool(expected) and expected == cached and all(all(item[1:]) for item in expected)


def _variants_with_valid_score(
    rows: list[dict[str, Any]],
    kind: str,
    required_source_mode: str = "text",
) -> set[str]:
    """Variants that have at least one valid cached row.

    Parse-error rows (explicit ``parse_error`` flag or negative sentinel score)
    are treated as not cached so they get re-judged on the next run.
    A legitimate 0.0 score without a parse_error flag is kept as valid.
    """
    valid: set[str] = set()
    for row in rows:
        if not isinstance(row, dict):
            continue
        variant = row.get("variant")
        if not variant:
            continue
        if not _is_zero_score_row(row, kind) and _row_matches_source_mode(row, required_source_mode):
            valid.add(str(variant))
    return valid


def _load_rows(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    rows = []
    for line_number, line in enumerate(path.read_text(encoding="utf-8", errors="replace").splitlines(), start=1):
        stripped = line.strip()
        if not stripped:
            continue
        try:
            parsed = json.loads(stripped)
        except json.JSONDecodeError as exc:
            _log(f"warning: skipped corrupt JSONL line {path}:{line_number}: {exc}")
            continue
        if isinstance(parsed, dict):
            rows.append(parsed)
    # Deduplicate by variant: keep only the last occurrence (JSONL is append-only,
    # so the last row for each variant is the most recent judge result).
    # This prevents CSV rows from duplicating when evaluate_selected_outputs.py is
    # run multiple times with the same --output-prefix (old rows accumulate via
    # append-mode writes and are never cleaned up).
    seen: dict[str, dict[str, Any]] = {}
    for row in rows:
        variant = row.get("variant")
        if variant:
            seen[str(variant)] = row
    return list(seen.values())


def _latest_row_for_variant(rows: list[dict[str, Any]], variant: str) -> dict[str, Any] | None:
    for row in reversed(rows):
        if isinstance(row, dict) and row.get("variant") == variant:
            return row
    return None


def _compact_jsonl_by_variant(path: Path) -> list[dict[str, Any]]:
    """Rewrite a results JSONL file so each variant has only its latest row."""
    rows = _load_rows(path)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    return rows


# --- quality CSV output ---

def _write_quality_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=[
                "variant", "overall_score", "computed_score",
                "coverage", "accuracy", "specificity", "usability",
                "score_source", "document_count", "valid_document_count", "evaluation_complete",
                "parse_error_document_count", "context_limit_document_count", "invalid_score_document_count", "zero_score_document_count",
                "pdf_truncated_count", "extraction_truncated_count",
                "schema_path", "extraction_path",
            ],
        )
        writer.writeheader()
        for row in rows:
            summary = _summary_quality_row_for_csv(row)
            writer.writerow({key: summary.get(key) for key in writer.fieldnames})


def _summary_quality_row_for_csv(row: dict[str, Any]) -> dict[str, Any]:
    feedback = row.get("feedback") if isinstance(row.get("feedback"), dict) else {}
    aggregate = _aggregate_quality_scores(feedback.get("per_document_scores"))
    issue_counts = _score_issue_counts(feedback, "quality")
    if not aggregate["document_count"] or not aggregate["is_complete"]:
        return {**row, **issue_counts}
    updated = dict(row)
    dims = aggregate["dimension_scores"]
    updated.update({
        "overall_score": aggregate["computed_score"],
        "computed_score": aggregate["computed_score"],
        "coverage": dims.get("coverage"),
        "accuracy": dims.get("accuracy"),
        "specificity": dims.get("specificity"),
        "usability": dims.get("usability"),
        "score_source": "per_document_average",
        **issue_counts,
    })
    return updated


def _document_rows_from_quality_rows(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    doc_rows: list[dict[str, Any]] = []
    for row in rows:
        feedback = row.get("feedback") if isinstance(row.get("feedback"), dict) else {}
        scores = feedback.get("per_document_scores") if isinstance(feedback.get("per_document_scores"), list) else []
        input_by_doc = _input_summaries_by_document(row.get("document_inputs"))
        input_docs = row.get("document_inputs") if isinstance(row.get("document_inputs"), list) else []
        for idx, score in enumerate(scores):
            if not _is_valid_score_item(score, QUALITY_DIMS):
                continue
            judge_doc = str(score.get("document", "") or f"document_{idx + 1}")
            ordered = input_docs[idx] if idx < len(input_docs) and isinstance(input_docs[idx], dict) else {}
            inp = ordered or input_by_doc.get(judge_doc, {})
            doc_rows.append({
                "variant": row.get("variant", ""),
                "document": str(inp.get("document", "") or judge_doc),
                "judge_document": judge_doc,
                "computed_score": _weighted_quality_score(score),
                "coverage": score.get("coverage"),
                "accuracy": score.get("accuracy"),
                "specificity": score.get("specificity"),
                "usability": score.get("usability"),
                "major_errors": _join_list(score.get("major_errors")),
                "missing_key_information": _join_list(score.get("missing_key_information")),
                "source_file": inp.get("source_file", ""),
                "pdf_truncated": inp.get("pdf_text_stats", {}).get("truncated", ""),
                "extraction_truncated": inp.get("reviewed_extraction_stats", {}).get("truncated", ""),
                "schema_path": row.get("schema_path", ""),
                "extraction_path": row.get("extraction_path", ""),
            })
    return doc_rows


def _write_quality_document_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=[
                "variant", "document", "judge_document", "computed_score",
                "coverage", "accuracy", "specificity", "usability",
                "major_errors", "missing_key_information",
                "source_file", "pdf_truncated", "extraction_truncated",
                "schema_path", "extraction_path",
            ],
        )
        writer.writeheader()
        for row in rows:
            writer.writerow({key: row.get(key) for key in writer.fieldnames})


# --- domain CSV output ---

def _write_domain_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=[
                "variant", "domain_overall_score", "domain_computed_score",
                "causal_linking", "parameter_alignment", "mechanistic_fidelity", "micro_macro_distinction",
                "score_source", "document_count", "valid_document_count", "evaluation_complete",
                "parse_error_document_count", "context_limit_document_count", "invalid_score_document_count", "zero_score_document_count",
                "pdf_truncated_count", "extraction_truncated_count",
                "schema_path", "extraction_path",
            ],
        )
        writer.writeheader()
        for row in rows:
            summary = _summary_domain_row_for_csv(row)
            writer.writerow({key: summary.get(key) for key in writer.fieldnames})


def _summary_domain_row_for_csv(row: dict[str, Any]) -> dict[str, Any]:
    feedback = row.get("feedback") if isinstance(row.get("feedback"), dict) else {}
    aggregate = _aggregate_domain_scores(feedback.get("per_document_domain_scores"))
    issue_counts = _score_issue_counts(feedback, "domain")
    if not aggregate["document_count"] or not aggregate["is_complete"]:
        return {**row, **issue_counts}
    updated = dict(row)
    dims = aggregate["dimension_scores"]
    updated.update({
        "domain_overall_score": aggregate["computed_score"],
        "domain_computed_score": aggregate["computed_score"],
        "causal_linking": dims.get("causal_linking"),
        "parameter_alignment": dims.get("parameter_alignment"),
        "mechanistic_fidelity": dims.get("mechanistic_fidelity"),
        "micro_macro_distinction": dims.get("micro_macro_distinction"),
        "score_source": "per_document_average",
        **issue_counts,
    })
    return updated


def _document_rows_from_domain_rows(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    doc_rows: list[dict[str, Any]] = []
    for row in rows:
        feedback = row.get("feedback") if isinstance(row.get("feedback"), dict) else {}
        scores = feedback.get("per_document_domain_scores") if isinstance(feedback.get("per_document_domain_scores"), list) else []
        input_by_doc = _input_summaries_by_document(row.get("document_inputs"))
        input_docs = row.get("document_inputs") if isinstance(row.get("document_inputs"), list) else []
        for idx, score in enumerate(scores):
            if not _is_valid_score_item(score, DOMAIN_DIMS):
                continue
            judge_doc = str(score.get("document", "") or f"document_{idx + 1}")
            ordered = input_docs[idx] if idx < len(input_docs) and isinstance(input_docs[idx], dict) else {}
            inp = ordered or input_by_doc.get(judge_doc, {})
            doc_rows.append({
                "variant": row.get("variant", ""),
                "document": str(inp.get("document", "") or judge_doc),
                "judge_document": judge_doc,
                "computed_score": _weighted_domain_score(score),
                "causal_linking": score.get("causal_linking"),
                "parameter_alignment": score.get("parameter_alignment"),
                "mechanistic_fidelity": score.get("mechanistic_fidelity"),
                "micro_macro_distinction": score.get("micro_macro_distinction"),
                "domain_errors": _join_list(score.get("domain_errors")),
                "missing_domain_logic": _join_list(score.get("missing_domain_logic")),
                "source_file": inp.get("source_file", ""),
                "pdf_truncated": inp.get("pdf_text_stats", {}).get("truncated", ""),
                "extraction_truncated": inp.get("reviewed_extraction_stats", {}).get("truncated", ""),
                "schema_path": row.get("schema_path", ""),
                "extraction_path": row.get("extraction_path", ""),
            })
    return doc_rows


def _write_domain_document_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=[
                "variant", "document", "judge_document", "computed_score",
                "causal_linking", "parameter_alignment", "mechanistic_fidelity", "micro_macro_distinction",
                "domain_errors", "missing_domain_logic",
                "source_file", "pdf_truncated", "extraction_truncated",
                "schema_path", "extraction_path",
            ],
        )
        writer.writeheader()
        for row in rows:
            writer.writerow({key: row.get(key) for key in writer.fieldnames})


def _input_summaries_by_document(value: Any) -> dict[str, dict[str, Any]]:
    if not isinstance(value, list):
        return {}
    result = {}
    for item in value:
        if isinstance(item, dict):
            result[str(item.get("document", ""))] = item
    return result


def _join_list(value: Any) -> str:
    if isinstance(value, list):
        return "; ".join(str(item) for item in value)
    return "" if value is None else str(value)


if __name__ == "__main__":
    main()
