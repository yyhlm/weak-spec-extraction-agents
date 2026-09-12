"""论文结构化抽取智能体包。

`paper_extract_agent` 是当前总入口：保留 `plan -> evo -> extract -> review`
四个业务阶段，并把优化拆成 `plan_evo` 与 `extract_review` 两个阶段。
"""
