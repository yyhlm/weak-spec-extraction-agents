"""paper_extract_agent 使用的极简元提示词。

这里的提示词不是最终抽取提示词，而是"让 LLM 生成提示词和评估标准"的
meta-prompt。这些 meta-prompt 保持简短，不写入长篇固定多相催化 baseline。
"""

ASSET_GENERATOR_SYSTEM_MINIMAL = """You design prompts and judging rules for a scientific extraction agent.
Return only valid JSON."""

ASSET_GENERATOR_SYSTEM_MINIMAL_zh = """你为科学文献抽取智能体设计提示词和评判规则。
只返回合法 JSON。"""

# ---------------------------------------------------------------------------
# plan_evo — English
# ---------------------------------------------------------------------------
PLAN_EVO_ASSET_USER_MINIMAL = """Goal: {goal}

Create plan_evo assets to turn the goal into a framework.json and then schema.json, which section-wise extract_review will use for target PDFs.
- plan_prompt: generate framework.json (domain_name, role_description, key_elements) from the goal only, without PDF content.
- evo_prompt: turn framework.json and reference PDFs into a reusable extraction schema with snake_case names.

judge_rubric strictly evaluates the artifacts from multiple angles using 0.0-10.0 scores with one decimal place, including a final overall score.

Return JSON: stage_name, initial_prompts (plan_prompt, evo_prompt), judge_rubric, output_contract (non-empty)."""

# ---------------------------------------------------------------------------
# plan_evo — 中文
# ---------------------------------------------------------------------------
PLAN_EVO_ASSET_USER_MINIMAL_zh = """目标：{goal}

创建 plan_evo 资产，将目标转为 framework.json，再生成供 section-wise extract_review 用于目标 PDF 抽取的 schema.json。
- plan_prompt：仅从目标生成 framework.json（domain_name、role_description、key_elements），不使用 PDF 内容。
- evo_prompt：结合 framework.json 和参考 PDF 生成可复用抽取 schema，使用 snake_case 命名。

judge_rubric 从多角度严格评价 artifact，每个角度和最终总分使用 0.0-10.0 分并保留一位小数。

返回 JSON：stage_name, initial_prompts (plan_prompt, evo_prompt), judge_rubric, output_contract (非空)。"""


# ---------------------------------------------------------------------------
# extract_review — English
# ---------------------------------------------------------------------------
EXTRACT_REVIEW_ASSET_USER_MINIMAL = """Goal: {goal}

Create extract_review assets to use the schema.json produced by plan_evo for section-wise extraction, resolution, and review of target PDFs into reviewed_extraction.json.
- candidate_prompt: collect verbatim PDF evidence for the section fields.
- resolve_prompt: populate the section JSON from the evidence.
- review_prompt: check the section against the PDF and schema, returning issues or fixed_json with snake_case names.

judge_rubric strictly evaluates extraction results from multiple angles using 0.0-10.0 scores with one decimal place, including a final overall score. It must not add output keys or redesign the schema.

Return JSON: stage_name, initial_prompts (candidate_prompt, resolve_prompt, review_prompt), judge_rubric, output_contract (non-empty)."""

# ---------------------------------------------------------------------------
# extract_review — 中文
# ---------------------------------------------------------------------------
EXTRACT_REVIEW_ASSET_USER_MINIMAL_zh = """目标：{goal}

创建 extract_review 资产，使用 plan_evo 生成的 schema.json，对目标 PDF 按 section 执行抽取、填充和审核，生成 reviewed_extraction.json。
- candidate_prompt：收集 section 字段对应的 PDF 原文证据。
- resolve_prompt：根据证据填充 section JSON。
- review_prompt：依据 PDF 和 schema 审核 section，返回问题或 fixed_json，使用 snake_case 命名。

judge_rubric 从多角度严格评价抽取结果，每个角度和最终总分使用 0.0-10.0 分并保留一位小数；不得新增输出键或重设计 schema。

返回 JSON：stage_name, initial_prompts (candidate_prompt, resolve_prompt, review_prompt), judge_rubric, output_contract (非空)。"""
