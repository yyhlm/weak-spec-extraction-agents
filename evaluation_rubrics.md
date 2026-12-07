# External evaluation rubrics (v1)

The following are the default fixed rubrics used by the evaluator. Scores are computed from dimension scores using the weights in each rubric; optional hard-cap appendices are not included.

## R1: Extraction quality

```text
Using the supplied PDF text and the reviewed extraction output, evaluate the quality of heterogeneous catalysis information extraction according to the following fixed rubric.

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
```

## R2: Scientific-context fidelity

```text
Using the supplied PDF text and the reviewed extraction output, evaluate the quality of heterogeneous catalysis information extraction according to the following fixed rubric.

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
```
