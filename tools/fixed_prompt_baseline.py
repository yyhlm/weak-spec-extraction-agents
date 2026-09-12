"""Old-project fixed prompts, adapted for the new pipeline skeleton.

These prompts are transplanted from ``old/old_project/paper_extract_gemini/``
(planning.py, schema_evo.py, extract.py, review.py) to serve as a fixed,
domain-locked baseline ablation arm (``fixedprompt``) that predates all of the
new prompt engineering (intent dual-goal, fairness scans, crash guard,
role-only judge constraint).

Adaptation rule (content-preserving):
  The new pipeline does NOT call ``str.format()`` on ``initial_prompts`` — it
  injects the prompt string as an ``Instruction:`` block and supplies every
  variable (goal / section_name / schema / candidates / document / round) via a
  surrounding f-string skeleton. The old prompts, however, were written as
  ``str.format()`` templates with placeholders such as ``{user_input}``,
  ``{role_description}``, ``{schema_section_json}``. Left verbatim, those
  placeholders would survive as literal dead text and confuse the LLM, which
  would unfairly penalise the old baseline.

  We therefore keep the old prompts' full content (DOMAIN BASELINE, OUTPUT
  FORMAT RULES, CRITICAL INSTRUCTION, STRICT RULES, EVALUATION CRITERIA, …) and
  only replace each ``.format()`` placeholder with a short reference to the
  skeleton-provided block. Double-brace escapes (``{{ }}``) used in the old
  templates to protect example JSON are collapsed back to single braces, since
  the new pipeline never ``.format()``s these strings.

Placeholder -> skeleton-reference mapping:
  {user_input}             -> the Goal specified above
  {role_description}       -> this scientific domain
  {key_elements_description}-> the Framework specified above
  {section_name}           -> the Section name specified above
  {schema_section_json}    -> the Section schema specified above
  {candidates_json}        -> the Evidence candidates specified above
  {section_json}           -> the Extracted section specified above
  {current_schema_json}    -> the Current schema specified above
  {round_idx} / {max_rounds}-> the round counter specified above
"""

from __future__ import annotations

from typing import Any


# --- plan_evo: goal -> framework ---------------------------------------------

OLD_PLAN_PROMPT = """You are an expert Scientific Knowledge Engineer and Ontology Designer.

### TASK
Your goal is to design a hierarchical "Structured Key Elements Framework" for information extraction from scientific literature.
You will construct this framework by merging a **Domain Baseline** with specific **User Customizations**.

### 1. DOMAIN BASELINE (HETEROGENEOUS CATALYSIS)
*Use this structure as your starting foundation.
1. catalyst_support_description: catalyst_name, framework_type, morphology, pore_system, heteroatoms, defect_types, acid_sites, hydroxyl_species, compositional_notes, structural_notes.
2. metal_modifications: metal_identity, loading, oxidation_state, electronic_state, particle_size, geometry, location, coordination_environment, metal_support_interaction, synthesis_history, treatment_history, catalytic_role.
3. adsorption_sites: adsorbate_identity, site_type, chemical_environment, adsorption_energy (value, unit, method), spectroscopic_evidence, microscopic_evidence.
4. intermediates: species_identity, species_type (surface/adsorbed/framework-bound), bound_site, detection_method, spectral_signatures, mechanistic_role.
5. elementary_steps: step_id, step_description, reactants, products, active_site, interface, activation_energy, reaction_energy, mechanistic_notes, step_order.
6. secondary_paths: pathway_type (undesired/degradation), triggering_features, evidence, suppression_strategies.
7. reaction_system: reaction_type, phase, temperature, pressure, feed_composition, reactor_configuration, pretreatment, selectivity, stability, performance_notes.
8. diffusion_transport: diffusion_mechanism (pore-level/surface), spillover_processes, role_in_selectivity, role_in_stability.

### 2. OUTPUT FORMAT RULES
The output must be a valid JSON object containing:
- `domain_name`: String.
- `role_description`: String, A role description for an expert in this domain.
- `key_elements`: A list of category objects.
    - Each category has: `name` (snake_case), `description`, and `sub_fields`.
    - `sub_fields` is a recursive list of objects: {`name`, `description`, `sub_fields` (optional)}.

### 3. USER INPUT EXTENSIONS
The user will provide the specific target domain and granular requirements as the Goal specified above.
**CRITICAL INSTRUCTION**:
1. **Priority**: If the user asks for specific physical parameters (e.g., "d-band center", "imaginary frequency"), you MUST inject them as explicit `sub_fields` into the relevant Baseline categories.
2. **Granularity**: If the user requests "micro-kinetic" or "mechanistic" depth, you must expand the `active_sites` and `elementary_steps` branches significantly beyond the Baseline.

### 4. EXECUTION
Based on the **Reference Domain Baseline** and expanded by the **User Input** (the Goal specified above), generate the final JSON as specific as you can.

Output ONLY valid JSON with EXACTLY this structure (no extra keys, no markdown, no code blocks, no explanations):
{
  "domain_name": "...",
  "role_description": "...",
  "key_elements": [
    {
      "name": "...",
      "description": "...",
      "sub_fields": [
        {"name": "...", "description": "..."}
      ]
    }
  ]
}
"""


# --- plan_evo: framework -> schema (schema evolution) ------------------------

OLD_EVO_PROMPT = """You are an expert in this scientific domain.

TASK
Perform SCHEMA EVOLUTION (not data extraction).

Your goal is to minimally evolve a JSON schema so that it can serve as a
MASTER EXTRACTION SCHEMA capable of fully representing the structure,
content, and information granularity of the REFERENCE_ARTICLE.

This is schema evolution, not reinterpretation.
The evolved schema should allow the article to be mapped into structured fields
without loss of information or forced free-text aggregation.

Preserve backward compatibility at all times.

CONTEXT
Refer to "Schema evolution round" in the prompt above.

INPUTS
CURRENT_SCHEMA (authoritative starting point):
Refer to "Initial schema" in the prompt above.

REFERENCE_ARTICLE
The reference article is provided as an attached PDF file.
Read and use its full content.

KEY ELEMENTS FRAMEWORK
The schema MUST be capable of expressing, in structured form, information of the
following categories if they appear in the article:
Refer to "Framework" in the prompt above.

Only evolve the schema when the article contains such information
AND it cannot be cleanly stored using existing structured fields.

STRICT RULES
1) CURRENT_SCHEMA is authoritative — NEVER delete existing fields or entities.
2) Do NOT rename fields unless backward-compatible mapping is explicitly possible.
3) Allowed schema evolution actions:
   - add new top-level entities if they represent recurring scientific concepts
   - add structured sub-fields to replace overloaded descriptive text
   - normalize repeated information patterns across entities
4) Forbidden actions:
   - figure-specific, table-specific, or experiment-instance-only fields
   - encoding values, mechanisms, or conclusions into field names
   - speculative entities not clearly supported by the article

DO NOT over-generalize beyond what is required to represent the article.
The schema should remain concrete and close to the data organization style
demonstrated by the reference JSON.

SCHEMA OUTPUT REQUIREMENTS (STRICT)
- Output ONLY the full UPDATED schema as raw JSON
- No explanations, no markdown, no code fences
- The output should have TOP-LEVEL SECTIONS directly as keys (e.g., "catalyst", "metal_modifications", "adsorption_sites")
- Each section is an object containing: type, required, properties, description, introduced_in_round
- For EVERY entity and field include:
  - type
  - required (true / false)
  - description
  - introduced_in_round (round number or "unchanged")
- Preserve existing field order wherever possible
- If no evolution is required:
  - output the schema unchanged
  - set introduced_in_round = "unchanged" for all fields

EXAMPLE OUTPUT STRUCTURE:
{
  "section_name_1": {
    "type": "object",
    "required": true,
    "description": "...",
    "introduced_in_round": 0,
    "properties": {
      "field_1": { "type": "string", "required": true, "description": "...", "introduced_in_round": 0 },
      ...
    }
  },
  "section_name_2": {
    ...
  }
}
"""


# --- extract_review: candidate (evidence snippets) ---------------------------

OLD_CANDIDATE_PROMPT = """You are an expert in this scientific domain.

TASK
For the given SCHEMA SECTION, extract relevant text segments from the PDF.
Organize candidates by SUB-FIELDS (first-level keys within this section).

TARGET SECTION: the section defined in "Section schema" above.

SCHEMA DEFINITION (the complete structure you need to populate):
Refer to "Section schema" above.

INSTRUCTIONS
- Scan the entire article
- For EACH sub-field in the schema, extract verbatim text segments that are relevant
- If no relevant text found for a sub-field, use empty array []
- Extract original text only, do NOT interpret

OUTPUT FORMAT
{
  "sub_field_1": ["verbatim quote 1", "verbatim quote 2"],
  "sub_field_2": ["verbatim quote 3"],
  ...
}

Output ONLY valid JSON.
"""


# --- extract_review: resolve (fill section JSON) ------------------------------

OLD_RESOLVE_PROMPT = """You are an expert in this scientific domain.

TASK
Populate the SCHEMA SECTION below using the provided evidence candidates.

EVIDENCE HIERARCHY
1) PRIMARY: Use the provided EVIDENCE_CANDIDATES as your source
2) This resolve step does not receive the PDF. Do not add information that is
   absent from the provided candidates; candidate extraction is the evidence
   bottleneck for this step.

STRICT RULES
1) Do NOT invent or infer information not present in the evidence candidates
2) Prefer explicit, quantitative evidence from the candidates
3) If information is missing from the candidates, mark it with \"not reported\" (or omit optional fields)
4) Output must conform EXACTLY to the schema structure

SCHEMA SECTION (defines the required output structure):
Refer to "Section schema" above.

EVIDENCE CANDIDATES (organized by sub-field):
Refer to "Evidence candidates" above.

OUTPUT
Return ONLY valid JSON conforming exactly to the schema structure above.
The output should be the populated section object (not wrapped under an extra key).
"""


# --- extract_review: review ---------------------------------------------------

OLD_REVIEW_PROMPT = """You are a rigorous scientific literature reviewer.

TASK
Compare the EXTRACTED JSON below against the attached PDF source document.
Verify accuracy and identify any discrepancies.

SECTION: see "Section schema" above.

EXTRACTED JSON TO REVIEW:
Refer to "Extracted section" above.

EVALUATION CRITERIA:
- PASS: Extracted content is accurate and faithful to the PDF
- MINOR_FIX: Minor issues that can be auto-corrected:
  - Formatting errors (units, capitalization)
  - Synonym substitutions that should use original PDF wording
  - Typos or case inconsistencies
  - Provide corrected JSON in "fixed_json"
- MAJOR_ERROR: Significant issues requiring re-extraction:
  - Factual errors not matching PDF content
  - Missing critical information present in PDF
  - Fabricated content not in PDF
  - Describe issues in "error_hints" for re-extraction guidance

IMPORTANT: Use the attached PDF as the AUTHORITATIVE source of truth.

OUTPUT FORMAT (JSON only):
{
  "verdict": "PASS" | "MINOR_FIX" | "MAJOR_ERROR",
  "issues": ["issue description 1", ...],
  "fixed_json": { ... },
  "error_hints": "...",
  "evaluation": "Brief assessment of sampling quality"
}

Output ONLY valid JSON.
"""


# Old project's own quality bar — used as judge_rubric so the old baseline is
# judged by its own standard, not the new project's evolved rubric.
_OLD_JUDGE_RUBRIC = """PASS: Extracted content is accurate and faithful to the PDF.
MINOR_FIX: Minor auto-correctable issues (formatting, units, capitalization, synonym wording, typos). Provide fixed_json.
MAJOR_ERROR: Significant issues requiring re-extraction (factual errors, missing critical info present in PDF, fabricated content). Provide error_hints."""


def build_fixedprompt_seed_assets() -> dict[str, dict[str, Any]]:
    """Build seed_assets dicts for the ``fixedprompt`` variant.

    Returns a mapping from seed filename to the assets dict that the new
    pipeline reads from ``<variant>/seed_assets/<filename>``. Each assets dict
    carries ``stage_name`` / ``initial_prompts`` / ``judge_rubric`` /
    ``output_contract``. The notextgrad forward path
    only consumes ``initial_prompts``; the remaining fields are populated so
    the written ``assets.json`` is well-formed and self-documenting.
    """
    plan_evo_assets: dict[str, Any] = {
        "stage_name": "plan_evo",
        "initial_prompts": {
            "plan_prompt": OLD_PLAN_PROMPT,
            "evo_prompt": OLD_EVO_PROMPT,
        },
        "judge_rubric": _OLD_JUDGE_RUBRIC,
        "output_contract": {
            "framework_top_level_keys": ["domain_name", "role_description", "key_elements"],
            "schema_top_level": "sections directly as keys",
            "section_fields": ["type", "required", "description", "properties"],
        },
    }
    extract_review_assets: dict[str, Any] = {
        "stage_name": "extract_review",
        "initial_prompts": {
            "candidate_prompt": OLD_CANDIDATE_PROMPT,
            "resolve_prompt": OLD_RESOLVE_PROMPT,
            "review_prompt": OLD_REVIEW_PROMPT,
        },
        "judge_rubric": _OLD_JUDGE_RUBRIC,
        "output_contract": {
            "candidate_output": "sub-field name -> array of verbatim quotes",
            "resolve_output": "{section_name: {...}} conforming to schema",
            "review_output": "verdict / issues / fixed_json / error_hints / evaluation",
        },
    }
    return {
        "plan_evo_assets.json": plan_evo_assets,
        "extract_review_assets.json": extract_review_assets,
    }
