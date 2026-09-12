"""TextGrad 原生提示词优化适配器。"""

from __future__ import annotations

import json
import logging
import queue
import threading
from pathlib import Path
from typing import Any

from .assets import generate_text
from .json_utils import extract_json_object
from .logging_utils import print_event


_TEXTGRAD_ENGINE_LOCK = threading.RLock()
_TEXTGRAD_STATS_LOCK = threading.Lock()
_TEXTGRAD_STATS = {
    "official_step_retries": 0,
    "optimizer_step_failures": 0,
    "non_retryable_step_failures": 0,
    "backward_failures": 0,
    "timeout_failures": 0,
    "timeout_orphan_threads": 0,
    "direct_rewrite_attempts": 0,
    "direct_rewrite_failures": 0,
    "context_budget_skips": 0,
    "gradient_compactions": 0,
    "gradient_fed_to_fallback": 0,
    "optimization_card_chars": [],
}

# Backward-path artifact budget guard. In batch loss mode each per-document
# loss term backpropagates through its own ``combined_i`` (which embeds the
# optimization card), so N documents send N copies to the backward engine.
# When ``textgrad_context_max_chars`` is 0 (default, no truncation) the card's
# full-artifact dump (see ``_build_optimization_card``) becomes unbounded and
# N×~280K chars can exceed the model's context window *during backward*, which
# the post-backward guards (gradient compacting / preflight budget) cannot
# catch. This constant caps per-item text in the *batch backward card* only —
# the judge path and the single-loss path keep their original behaviour.
_BACKWARD_ARTIFACT_ITEM_MAX_CHARS = 3000


def reset_textgrad_stats() -> None:
    """重置本次运行的 TextGrad warning / fallback 统计。"""
    with _TEXTGRAD_STATS_LOCK:
        for key in _TEXTGRAD_STATS:
            if key == "optimization_card_chars":
                _TEXTGRAD_STATS[key] = []
            else:
                _TEXTGRAD_STATS[key] = 0


def get_textgrad_stats() -> dict[str, int]:
    """返回本次运行的 TextGrad warning / fallback 统计快照。"""
    with _TEXTGRAD_STATS_LOCK:
        return {k: list(v) if isinstance(v, list) else v for k, v in _TEXTGRAD_STATS.items()}


def _increment_textgrad_stat(key: str) -> None:
    """累加某一类 TextGrad 事件计数。"""
    with _TEXTGRAD_STATS_LOCK:
        _TEXTGRAD_STATS[key] = _TEXTGRAD_STATS.get(key, 0) + 1


class LLMClientTextGradEngine:
    """把当前 LLMClient 包装成 TextGrad 可调用的 EngineLM。"""

    DEFAULT_SYSTEM_PROMPT = "You are a helpful, careful prompt optimization assistant."

    # TextGrad's BACKWARD_SYSTEM_PROMPT from autograd/llm_backward_prompts.py
    # contains "gradient (feedback) engine". We detect this to inject our own
    # non-negotiable constraints into the backward LLM's system prompt.
    _BACKWARD_ENGINE_MARKER = "gradient (feedback) engine"

    # Keep gradients generic even when TextGrad's backward engine sees concrete
    # pipeline artifacts.
    _BACKWARD_STRUCTURE_CONSTRAINT = (
        "\n\nCRITICAL CONSTRAINT (non-negotiable): "
        "Do not leak concrete extracted values into the gradient."
    )

    def __init__(self, llm: Any):
        """保存普通 LLM 客户端，供 TextGrad 的 forward/backward 调用复用。"""
        self.llm = llm
        self.model_string = getattr(getattr(llm, "config", None), "model", "paper_extract_agent_llm")

    def generate(self, content: str, system_prompt: str | None = None, **_: Any) -> str:
        """适配 TextGrad EngineLM.generate 接口。"""
        system = system_prompt or self.DEFAULT_SYSTEM_PROMPT
        if system_prompt and self._BACKWARD_ENGINE_MARKER in system_prompt:
            system += self._BACKWARD_STRUCTURE_CONSTRAINT
        return generate_text(self.llm, content, system_prompt=system)

    def __call__(self, prompt: str, **kwargs: Any) -> str:
        """适配 TextGrad 把 engine 当函数调用的场景。"""
        return self.generate(prompt, **kwargs)


def optimize_prompt_bundle_with_textgrad(
    llm: Any,
    stage_name: str,
    current_prompts: dict[str, Any],
    judge_feedback: str,
    required_keys: list[str],
    artifact_context: dict[str, Any] | None = None,
    artifact_forward_prompt: str = "",
    judge_rubric: str = "",
    output_contract: dict[str, Any] | None = None,
    constraints: list[str] | None = None,
    goal: str = "",
    enable_forward_artifact_variable: bool = False,
    max_forward_artifact_chars: int = 4000,
    optimization_card_max_chars: int = 10000,
    max_textgrad_step_tokens: int = 800000,
    max_gradient_chars: int = 3000,
    textgrad_context_max_chars: int | None = None,
    enable_prompt_asset_selector: bool = True,
    batch_feedbacks: list[str] | None = None,
    batch_artifacts: list[dict[str, Any]] | None = None,
) -> dict[str, str]:
    """用 TextGrad 的 Variable/backward/optimizer.step 基于产物图更新提示词。

    核心防膨胀策略：
    1. 用 optimization_card 替代完整 artifact，TextLoss/backward 只看到压缩信号。
    2. 默认禁用 forward_artifact_variable。
    3. 所有 required_keys 每轮都优化（官方 TextGrad：共享 loss 梯度反向传播到每个 prompt variable，step() 更新全部）。
    4. gradient compacting 防止超长梯度进入 optimizer.step()。
    5. preflight budget check 在调用前拦截超大请求，直接走 fallback。
    """
    stage_constraints = constraints or _default_constraints(stage_name, required_keys)
    context_limit = _normalize_context_limit(textgrad_context_max_chars)
    forward_artifact_limit = context_limit if context_limit is not None else max_forward_artifact_chars
    optimization_card_limit = context_limit if context_limit is not None else optimization_card_max_chars
    gradient_limit = context_limit if context_limit is not None and context_limit > 0 else max_gradient_chars

    # ---- 0. proactive prompt canonicalization --------------------------------
    # The prompt variables can grow past 400K+ chars over multiple TextGrad
    # rounds.  Compact them BEFORE the backward+step cycle so that the first
    # step after deployment uses small prompts.  The post-step canonicalization
    # (step 8) keeps them compact for subsequent iterations.
    current_prompts = _canonicalize_prompt_bundle(
        llm=llm,
        stage_name=stage_name,
        prompts=current_prompts,
        max_prompt_chars=25000,
    )
    # Debug: log prompt sizes after proactive canonicalization
    _prompt_sizes = {k: len(v) for k, v in current_prompts.items()}
    _total_prompt_chars = sum(_prompt_sizes.values())
    if _total_prompt_chars > 10000:
        print_event(
            f"Proactive canonicalization: prompt sizes (chars)={_prompt_sizes} "
            f"total={_total_prompt_chars}",
            level="DEBUG",
            module="paper_extract_agent.textgrad_adapter",
        )

    # ---- 1. build optimization card -------------------------------------------
    optimization_card = _build_optimization_card(
        stage_name=stage_name,
        goal=goal,
        judge_feedback=judge_feedback,
        judge_rubric=judge_rubric,
        artifact_context=artifact_context or {},
        output_contract=output_contract or {},
        max_chars=optimization_card_limit,
        item_max_chars=context_limit,
    )
    # Populated inside the TextGrad try-block after backward() succeeds. Kept
    # as None here so the self-wrapped JSON guard (section 7b) can pass it to
    # the targeted rewrite even when backward failed and step went through a
    # different path.
    gradient_texts: dict[str, str] | None = None

    # ---- 2. select prompt asset(s) --------------------------------------------
    if enable_prompt_asset_selector:
        selected_keys = _select_prompt_assets(
            stage_name=stage_name,
            required_keys=required_keys,
            optimization_card=optimization_card,
            judge_feedback=judge_feedback,
        )
    else:
        selected_keys = list(required_keys)

    # ---- 3. import textgrad ---------------------------------------------------
    try:
        import textgrad as tg

        # Suppress TextGrad library's internal logger.info (gradient text,
        # step details) that propagate to the root logger and leak to console.
        import logging as _tg_logging
        _tg_logging.getLogger("textgrad").propagate = False

        TEXTGRAD_PROMPT_UPDATE_CONSTRAINTS = [
            "Return only the rewritten prompt text for each optimized prompt variable.",
            "Do not include markdown fences, explanations, analysis, scores, JSON wrappers, or change logs.",
            "Preserve all required input placeholders and output-format requirements from the original prompt.",
            "The rewritten prompt must be directly usable as the next-round prompt.",
        ]

        _TGD = getattr(tg, "TextualGradientDescent", None)
        if _TGD is None:
            from textgrad.optimizer import TextualGradientDescent as _TGD  # type: ignore
        _ORIGINAL_TEXTUAL_GRADIENT_DESCENT = _TGD

        def _constrained_textual_gradient_descent(*args, **kwargs):
            kwargs.setdefault("constraints", TEXTGRAD_PROMPT_UPDATE_CONSTRAINTS)
            try:
                return _ORIGINAL_TEXTUAL_GRADIENT_DESCENT(*args, **kwargs)
            except TypeError as exc:
                if "constraints" not in str(exc):
                    raise
                kwargs.pop("constraints", None)
                return _ORIGINAL_TEXTUAL_GRADIENT_DESCENT(*args, **kwargs)

        _CONSTRAINED_TEXTUAL_GRADIENT_DESCENT = _constrained_textual_gradient_descent

        def _retrying_textual_gradient_descent(*args, **kwargs):
            optimizer = _CONSTRAINED_TEXTUAL_GRADIENT_DESCENT(*args, **kwargs)
            original_step = optimizer.step

            def _step_with_retry(*step_args, **step_kwargs):
                try:
                    return original_step(*step_args, **step_kwargs)
                except Exception as exc:
                    if _is_non_retryable_error(exc):
                        _increment_textgrad_stat("non_retryable_step_failures")
                        raise
                    _increment_textgrad_stat("official_step_retries")
                    return original_step(*step_args, **step_kwargs)

            optimizer.step = _step_with_retry
            return optimizer

        tg.TextualGradientDescent = _retrying_textual_gradient_descent
        TextLoss = tg.TextLoss
        Variable = tg.Variable
        TextualGradientDescent = tg.TextualGradientDescent

    except ImportError as exc:
        raise RuntimeError(
            "TextGrad is required for optimization. Install dependency `textgrad`."
        ) from exc

    # ---- 4. build computation graph -------------------------------------------
    engine = LLMClientTextGradEngine(llm)
    prompt_variables = {
        key: Variable(
            value=str(current_prompts.get(key, "")).strip(),
            requires_grad=True,
            role_description=f"{stage_name} stage prompt named {key}; optimize it without changing its role.",
        )
        for key in selected_keys
    }

    fixed_prefix = Variable(
        value=(
            f"STAGE: {stage_name}\n\n"
            "CURRENT PROMPTS TO IMPROVE:\n"
        ),
        requires_grad=False,
        role_description="Fixed context before prompt variables.",
    )

    textloss_eval_system_prompt = (
        "You are evaluating a prompt bundle for an agent pipeline. "
        "Use only the optimization card and judge feedback to identify concrete weaknesses in the prompts. "
        "Return concise critical feedback that can be backpropagated to improve the prompt variables.\n\n"
        "SEMANTIC PRESERVATION RULE (non-negotiable): "
        "Feedback must refine, extend, or correct the existing prompts WITHOUT reversing their "
        "structural semantics. Specifically: "
        "(1) Do not recommend flattening a schema that the current prompts structure into nested "
        "sections (e.g. do NOT suggest 'keep schema flat / avoid nested objects' when the current "
        "evo_prompt organizes fields into structured sections like catalyst/performance/characterization). "
        "(2) Do not recommend banning a JSON-schema keyword (e.g. 'type', 'properties', 'required') "
        "if the same keyword is required by the prompt's own example or output contract. "
        "(3) Feedback that would contradict a NON-NEGOTIABLE CONTRACT line already in the prompt is forbidden. "
        "(4) LOCAL DEDUPLICATION: You MAY merge or remove only redundant or semantically "
        "overlapping sub-fields. Preserve every major domain information category, and never "
        "remove a field solely because the current reference document does not report it. "
        "(5) Do not change the type of key_elements (it must remain an array of objects with "
        "name/description/sub_fields; never an array of strings, never an object mapping). "
        "When feedback calls for structural changes, keep the schema reusable across the domain "
        "rather than narrowing it to the current reference document."
    )

    def _build_loss(card_text: str, feedback_text: str, doc_artifact_context: dict[str, Any]) -> Any:
        """Build one TextLoss term for a single (card, feedback, artifact) triple.

        All prompt_variables are shared across terms in batch mode, so each
        loss term backpropagates gradients onto the *same* prompt variables;
        ``optimizer.step`` then sees all accumulated gradients concatenated.
        """
        card_variable = Variable(
            value=card_text,
            requires_grad=False,
            role_description=(
                f"{stage_name} optimization card: compact failure patterns, missing fields, "
                "unsupported cases, and required prompt edits extracted from the pipeline artifact. "
                "This card is the authoritative optimization signal; do not look for additional context."
            ),
        )
        revision_context = _extract_prompt_revision_context(feedback_text)
        feedback_suffix_var = Variable(
            value=(
                "\n\nJUDGE FEEDBACK:\n"
                f"{_limit_text(revision_context, context_limit if context_limit is not None else 4000)}\n\n"
                "Improve only the prompt variables. Keep each prompt general, reusable, and aligned with its original key."
            ),
            requires_grad=False,
            role_description="Fixed judge feedback and optimization instruction.",
        )

        combined_i = fixed_prefix
        for key in selected_keys:
            label = Variable(value=f"\n[{key}]\n", requires_grad=False, role_description=f"Prompt key label {key}.")
            combined_i = combined_i + label + prompt_variables[key]

        combined_i = combined_i + Variable(
            value="\n\nOPTIMIZATION CARD:\n",
            requires_grad=False,
            role_description="Label before optimization card.",
        ) + card_variable

        if enable_forward_artifact_variable and artifact_forward_prompt.strip():
            forward_artifact_variable = _build_forward_artifact_variable(
                tg=tg,
                engine=engine,
                stage_name=stage_name,
                prompt_variables=prompt_variables,
                required_keys=selected_keys,
                artifact_forward_prompt=artifact_forward_prompt,
            )
            if forward_artifact_variable is not None:
                raw_value = str(getattr(forward_artifact_variable, "value", forward_artifact_variable))
                if _should_limit_text(raw_value, forward_artifact_limit):
                    forward_artifact_variable = Variable(
                        value=_limit_text(raw_value, forward_artifact_limit),
                        requires_grad=False,
                        role_description="TextGrad forward artifact.",
                    )
                combined_i = combined_i + Variable(
                    value="\n[TextGrad forward artifact]\n",
                    requires_grad=False,
                    role_description="Label before TextGrad forward artifact.",
                ) + forward_artifact_variable

        combined_i = combined_i + feedback_suffix_var
        return TextLoss(eval_system_prompt=textloss_eval_system_prompt, engine=engine)(combined_i)

    # Determine batch mode: per-document losses summed via tg.sum (original
    # TextGrad paper batch optimization). Falls back to single loss otherwise.
    use_batch = (
        batch_feedbacks
        and batch_artifacts
        and len(batch_feedbacks) == len(batch_artifacts)
        and len(batch_feedbacks) > 1
    )
    if use_batch:
        losses: list[Any] = []
        # Batch backward guard: each per-doc card is backpropagated through its
        # own combined_i, so N docs send N cards to the backward engine. When
        # the user left textgrad_context_max_chars=0 (no truncation), fall back
        # to a fixed per-item cap so the card's full-artifact dump stays
        # bounded and backward cannot blow the context window. The judge path
        # and the single-loss card above are untouched.
        backward_item_max_chars = (
            context_limit if context_limit else _BACKWARD_ARTIFACT_ITEM_MAX_CHARS
        )
        losses_card_texts: list[str] = []
        for fb_text, art_ctx in zip(batch_feedbacks, batch_artifacts):
            card_i = _build_optimization_card(
                stage_name=stage_name,
                goal=goal,
                judge_feedback=fb_text,
                judge_rubric=judge_rubric,
                artifact_context=art_ctx,
                        output_contract=output_contract or {},
                max_chars=optimization_card_limit,
                item_max_chars=backward_item_max_chars,
            )
            losses_card_texts.append(card_i)
            losses.append(_build_loss(card_i, fb_text, art_ctx))
        tg_sum = getattr(tg, "sum", None)
        if tg_sum is None:
            # Defensive: older textgrad without tg.sum -> fall back to single loss.
            loss = losses[0]
        else:
            loss = tg_sum(losses)
            print_event(
                f"TextGrad batch loss mode: summed {len(losses)} per-document losses via tg.sum",
                module="paper_extract_agent.textgrad_adapter",
            )
    else:
        loss = _build_loss(optimization_card, judge_feedback, artifact_context or {})



    # ---- 5. optimizer constraints ---------------------------------------------
    # All required_keys are optimized every round (official TextGrad: a shared
    # loss gradient is backpropagated to every prompt variable, and step()
    # updates all of them). No single-key narrowing constraint is needed.
    opt_constraints = list(stage_constraints)

    optimizer = TextualGradientDescent(
        parameters=[prompt_variables[key] for key in selected_keys],
        engine=engine,
        constraints=opt_constraints,
    )
    textgrad_timeout_sec = _get_textgrad_timeout_sec(llm, "backward")
    # If batch mode, compute per-document backward timeout so the total limit
    # scales with batch size.
    if use_batch:
        textgrad_timeout_sec = int(textgrad_timeout_sec * len(batch_feedbacks))

    # ---- 6. backward + gradient compacting + preflight ------------------------
    with _TEXTGRAD_ENGINE_LOCK:
        get_backward_engine = getattr(tg, "get_backward_engine", None)
        previous_engine = get_backward_engine() if callable(get_backward_engine) else None
        tg.set_backward_engine(engine, override=True)
        try:
            _run_textgrad_operation_with_timeout(
                "optimizer.zero_grad",
                textgrad_timeout_sec,
                optimizer.zero_grad,
            )
            try:
                _run_textgrad_operation_with_timeout(
                    "loss.backward",
                    textgrad_timeout_sec,
                    loss.backward,
                )
            except TimeoutError:
                # First timeout: retry once with 2x timeout before giving up.
                retry_timeout = int(textgrad_timeout_sec * 1.5)
                print_event(
                    f"TextGrad loss.backward timed out after {textgrad_timeout_sec}s; "
                    f"retrying once with {retry_timeout}s timeout",
                    level="WARNING",
                    module="paper_extract_agent.textgrad_adapter",
                )
                _run_textgrad_operation_with_timeout(
                    "loss.backward(retry)",
                    retry_timeout,
                    loss.backward,
                )

            # ---- 6a. compact gradients for optimizer.step() ------------------
            gradient_texts = _read_gradient_texts(prompt_variables)
            # Debug: log actual gradient sizes before compaction
            _raw_gradient_sizes = {k: len(v) for k, v in gradient_texts.items()}
            print_event(
                f"TextGrad raw gradient sizes (chars): {_raw_gradient_sizes} "
                f"total={sum(_raw_gradient_sizes.values())}",
                level="INFO",
                module="paper_extract_agent.textgrad_adapter",
            )

            # Compact the real TextGrad backward payload before optimizer.step().
            # Batch mode repeats combined_i for every document, so it keeps a
            # strict per-entry budget. plan_evo single-loss updates are smaller
            # and more semantically dense, so the default budget is wider unless
            # the user explicitly set textgrad_context_max_chars.
            _gradient_value_limit, _gradient_context_limit = _gradient_compaction_limits(
                stage_name=stage_name,
                use_batch=use_batch,
                gradient_limit=gradient_limit,
                explicit_context_limit=context_limit is not None and context_limit > 0,
            )
            _compact_textgrad_variable_gradients(
                prompt_variables,
                max_gradient_chars=_gradient_value_limit,
                max_context_chars=_gradient_context_limit,
            )
            gradient_texts = _read_gradient_texts(prompt_variables)
            _compacted_gradient_sizes = {k: len(v) for k, v in gradient_texts.items()}
            print_event(
                f"TextGrad compacted gradient sizes (chars): {_compacted_gradient_sizes} "
                f"total={sum(_compacted_gradient_sizes.values())}",
                level="INFO",
                module="paper_extract_agent.textgrad_adapter",
            )

            # ---- 6b. preflight budget check ------------------------------------
            # Include batch card and feedback chars so the estimator catches
            # combined_i accumulation from N per-doc losses, not just the raw
            # gradient/prompt/constraint text.
            _batch_card_chars = sum(len(card_i) for card_i in losses_card_texts) if use_batch and losses_card_texts else 0
            _feedback_chars = sum(len(str(fb)) for fb in (batch_feedbacks or [])) if use_batch else 0
            budget = _estimate_textgrad_step_tokens(
                prompt_variables, gradient_texts, opt_constraints,
                batch_card_chars=_batch_card_chars,
                feedback_chars=_feedback_chars,
            )
            if budget["textgrad_step_estimated_tokens"] > max_textgrad_step_tokens:
                _increment_textgrad_stat("context_budget_skips")
                print_event(
                    "TextGrad optimizer.step() skipped: context budget exceeded. "
                    f"estimated_tokens={budget['textgrad_step_estimated_tokens']} "
                    f"limit={max_textgrad_step_tokens} "
                    f"prompt_var_chars={budget['prompt_var_chars']} "
                    f"gradient_chars={budget['gradient_chars']} "
                    f"constraint_chars={budget['constraint_chars']} "
                    f"skipped_reason=context_budget_exceeded",
                    level="WARNING",
                    module="paper_extract_agent.textgrad_adapter",
                )
                try:
                    return _direct_rewrite_prompt_bundle(
                        llm=llm,
                        stage_name=stage_name,
                        current_prompts=current_prompts,
                        judge_feedback=judge_feedback,
                        required_keys=required_keys,
                        artifact_context=artifact_context or {},
                        judge_rubric=judge_rubric,
                                        output_contract=output_contract or {},
                        constraints=stage_constraints,
                        optimization_card=optimization_card,
                        textgrad_context_max_chars=context_limit,
                        gradient_texts=gradient_texts,
                    )
                except RuntimeError:
                    pass  # fallback also failed; use original prompts
                return current_prompts

            # ---- 6c. call optimizer.step ---------------------------------------
            # step 内部对每 key 串行调一次 LLM；超时给足时间 = 单次 × key_count。
            step_timeout = _get_textgrad_timeout_sec(llm, "optimizer.step", required_keys=len(selected_keys))
            try:
                try:
                    _run_textgrad_operation_with_timeout(
                        "optimizer.step",
                        step_timeout,
                        optimizer.step,
                    )
                except TimeoutError:
                    retry_timeout = int(step_timeout * 1.5)
                    print_event(
                        f"TextGrad optimizer.step timed out after {step_timeout}s; "
                        f"retrying once with {retry_timeout}s timeout",
                        level="WARNING",
                        module="paper_extract_agent.textgrad_adapter",
                    )
                    _run_textgrad_operation_with_timeout(
                        "optimizer.step(retry)",
                        retry_timeout,
                        optimizer.step,
                    )
            except Exception as exc:
                _increment_textgrad_stat("optimizer_step_failures")
                error_kind = type(exc).__name__
                print_event(
                    "TextGrad optimizer.step() failed; "
                    f"using direct prompt rewrite fallback. {error_kind}: {exc}",
                    level="WARNING",
                    module="paper_extract_agent.textgrad_adapter",
                )
                try:
                    return _direct_rewrite_prompt_bundle(
                        llm=llm,
                        stage_name=stage_name,
                        current_prompts=current_prompts,
                        judge_feedback=judge_feedback,
                        required_keys=required_keys,
                        artifact_context=artifact_context or {},
                        judge_rubric=judge_rubric,
                                        output_contract=output_contract or {},
                        constraints=stage_constraints,
                        optimization_card=optimization_card,
                        textgrad_context_max_chars=context_limit,
                        gradient_texts=gradient_texts,
                    )
                except RuntimeError:
                    pass  # fallback also failed; use original prompts
                return current_prompts
        except Exception as exc:
            _increment_textgrad_stat("backward_failures")
            error_kind = type(exc).__name__
            print_event(
                "TextGrad loss.backward() or optimizer.zero_grad() failed; "
                f"using direct prompt rewrite fallback. {error_kind}: {exc}",
                level="WARNING",
                module="paper_extract_agent.textgrad_adapter",
            )
            try:
                return _direct_rewrite_prompt_bundle(
                    llm=llm,
                    stage_name=stage_name,
                    current_prompts=current_prompts,
                    judge_feedback=judge_feedback,
                    required_keys=required_keys,
                    artifact_context=artifact_context or {},
                    judge_rubric=judge_rubric,
                                output_contract=output_contract or {},
                    constraints=stage_constraints,
                    optimization_card=optimization_card,
                    textgrad_context_max_chars=context_limit,
                )
            except RuntimeError:
                pass  # fallback also failed; use original prompts
            return current_prompts
        finally:
            if previous_engine is not None:
                tg.set_backward_engine(previous_engine, override=True)

    # ---- 7. read back + merge -------------------------------------------------
    optimized_selected = {
        key: str(prompt_variables[key].value).strip()
        for key in selected_keys
    }
    # Non-selected prompts keep their current values
    merged: dict[str, str] = {}
    for key in required_keys:
        if key in optimized_selected:
            merged[key] = optimized_selected[key]
        else:
            merged[key] = str(current_prompts.get(key, "")).strip()

    if not all(merged.values()):
        raise RuntimeError(
            "TextGrad produced an empty prompt. "
            f"Updated bundle: {json.dumps(merged, ensure_ascii=False)}"
        )

    # ---- 7b. self-wrapped JSON guard ---------------------------------------
    # TextGrad's optimizer.step() may return a JSON object wrapping multiple
    # prompt keys (e.g. '{"plan_prompt": "...", "evo_prompt": "..."}') instead
    # of a plain prompt string, when the LLM ignores the rewrite constraints.
    # Such a value is structurally damaged and would corrupt the next forward
    # pass. For each damaged key: (1) try to unwrap the inner prompt string,
    # (2) if unwrap fails, do a targeted direct rewrite of just that key,
    # (3) if rewrite also fails, roll back to the current (previous-round) value.
    all_keys = list(required_keys)
    for key in all_keys:
        val = merged.get(key, "")
        if not _is_self_wrapped_json(val, all_keys):
            continue
        _increment_textgrad_stat("self_wrapped_json_detected")
        # (1) try to unwrap
        unwrapped = _unwrap_self_json_prompt(val, key)
        if unwrapped:
            merged[key] = unwrapped
            print_event(
                f"TextGrad self-wrapped JSON guard: unwrapped {key} from JSON wrapper "
                f"({len(val)} -> {len(unwrapped)} chars)",
                level="WARNING",
                module="paper_extract_agent.textgrad_adapter",
            )
            continue
        # (2) targeted direct rewrite of just this key
        print_event(
            f"TextGrad self-wrapped JSON guard: {key} damaged and not unwrappable; "
            f"attempting targeted rewrite",
            level="WARNING",
            module="paper_extract_agent.textgrad_adapter",
        )
        try:
            rewritten = _direct_rewrite_prompt_bundle(
                llm=llm,
                stage_name=stage_name,
                current_prompts=current_prompts,
                judge_feedback=judge_feedback,
                required_keys=[key],
                artifact_context=artifact_context or {},
                judge_rubric=judge_rubric,
                        output_contract=output_contract or {},
                constraints=stage_constraints,
                optimization_card=optimization_card,
                textgrad_context_max_chars=context_limit,
                gradient_texts=gradient_texts,
            )
            new_val = str(rewritten.get(key, "")).strip()
            if new_val and not _is_self_wrapped_json(new_val, all_keys):
                merged[key] = new_val
                _increment_textgrad_stat("self_wrapped_json_rewritten")
                print_event(
                    f"TextGrad self-wrapped JSON guard: {key} recovered via targeted rewrite "
                    f"({len(new_val)} chars)",
                    module="paper_extract_agent.textgrad_adapter",
                )
                continue
        except Exception as exc:
            print_event(
                f"TextGrad self-wrapped JSON guard: targeted rewrite failed for {key}: "
                f"{type(exc).__name__}: {exc}",
                level="WARNING",
                module="paper_extract_agent.textgrad_adapter",
            )
        # (3) roll back to current (previous-round) value
        _increment_textgrad_stat("self_wrapped_json_rolled_back")
        prev_val = str(current_prompts.get(key, "")).strip()
        merged[key] = prev_val
        print_event(
            f"TextGrad self-wrapped JSON guard: {key} rolled back to previous-round value "
            f"({len(prev_val)} chars); TextGrad update discarded for this key",
            level="WARNING",
            module="paper_extract_agent.textgrad_adapter",
        )

    # ---- 8. canonicalize prompts to prevent unbounded growth -----------------
    # Each TextGrad round appends optimization instructions to the prompt
    # variables.  Without compaction, even with compacted gradients the prompt
    # values themselves grow past the model context window after a few rounds.
    # Re-write each prompt to a compact canonical form.
    merged = _canonicalize_prompt_bundle(
        llm=llm,
        stage_name=stage_name,
        prompts=merged,
        max_prompt_chars=25000,
    )
    return merged



def _is_self_wrapped_json(prompt_text: str, all_keys: list[str]) -> bool:
    """Detect a TextGrad step artifact where the LLM returned a JSON object
    wrapping multiple prompt keys instead of a plain prompt string.

    Example damage: plan_prompt's value becomes
    '{"plan_prompt": "...", "evo_prompt": "..."}' (a JSON string, not a prompt).
    """
    s = prompt_text.strip()
    if not s.startswith("{"):
        return False
    try:
        parsed = json.loads(s)
    except Exception:
        # Starts with '{' but isn't valid JSON — could still be a damaged
        # wrapper (e.g. trailing text after the JSON). Treat as suspect only
        # if it visibly contains another prompt key as a JSON-ish key.
        for k in all_keys:
            if f'"{k}"' in s[:400]:
                return True
        return False
    if not isinstance(parsed, dict):
        return False
    # A valid prompt is plain text, never a dict containing prompt keys.
    return any(k in parsed for k in all_keys)


def _unwrap_self_json_prompt(prompt_text: str, key: str) -> str | None:
    """Try to recover the inner prompt string from a self-wrapped JSON value.

    Given a damaged value like '{"plan_prompt": "real prompt...", "evo_prompt": "..."}'
    for ``key='plan_prompt'``, return ``'real prompt...'``. Returns None if the
    value cannot be unwrapped.
    """
    s = prompt_text.strip()
    try:
        parsed = json.loads(s)
    except Exception:
        return None
    if not isinstance(parsed, dict):
        return None
    inner = parsed.get(key)
    if isinstance(inner, str) and inner.strip():
        return inner.strip()
    return None


def _canonicalize_prompt_bundle(
    llm: Any,
    stage_name: str,
    prompts: dict[str, str],
    max_prompt_chars: int = 25000,
) -> dict[str, str]:
    """Rewrite each prompt to a compact canonical form after TextGrad step."""
    oversized = {k: v for k, v in prompts.items() if len(v) > max_prompt_chars}
    if not oversized:
        return prompts

    from .assets import generate_text
    from .json_utils import extract_json_object

    prompt_text = (
        "Rewrite these agent prompts into a compact canonical form." + NL
        + NL
        + "Stage: " + stage_name + NL + NL
        + "Rules:" + NL
        + "- Preserve all important behavioral instructions and output format rules." + NL
        + "- Remove duplicate, redundant, or obsolete instructions." + NL
        + "- Do not add new task requirements or change the prompt role." + NL
        + "- Do not reverse structural semantics: keep nested/sectioned structure as-is (do not flatten), "
        + "and do not ban JSON-schema keywords ('type', 'properties', 'required') that the prompt's own example still uses." + NL
        + "- Keep each prompt under " + str(max_prompt_chars) + " characters." + NL
        + "- Return a JSON object with the same keys as the input." + NL + NL
        + "Current prompts to compact:" + NL
        + json.dumps(oversized, ensure_ascii=False, indent=2)
        + NL + NL + "Return ONLY valid JSON with the same keys."
    )
    raw = generate_text(llm, prompt_text, system_prompt="You are a precise prompt rewrite assistant. Return valid JSON only.", json_mode=True)
    parsed = extract_json_object(raw)
    if not isinstance(parsed, dict):
        # Fallback: truncate oversized prompts rather than keeping them unlimited
        merged = dict(prompts)
        for key in oversized:
            merged[key] = str(prompts[key])[:max_prompt_chars] + "[TRUNCATED after canonicalization failed]"
        return merged

    merged = dict(prompts)
    for key in oversized:
        compacted = str(parsed.get(key, "") or "").strip()
        if compacted and len(compacted) <= max_prompt_chars * 1.2:
            merged[key] = compacted
    return merged


def _get_textgrad_timeout_sec(llm: Any, operation_name: str = "", required_keys: int = 1) -> int:
    """读取 TextGrad 的超时基数，并根据操作类型与 prompt key 数放大。

    单次 LLM 调用由 llm 自身的 request_timeout 保护（默认 600s）。

    * backward（batch loss 模式）：一次 _build_loss 调一次 LLM。但 batch 多个 doc
      各调一次，总时间 = 单次 × batch_count。用 batch_feedbacks 的 caller 侧算好再传。
    * optimizer.step：一次 step 内部对每个 required_key 各调一次 LLM（同步串行）。
      所以外层 timeout = 单次超时 × required_keys × 安全系数。
    * 单 loss 路径（plan_evo 或非 batch extract_review）：step 内也只调 1-2 次 LLM，
      直接用基数。
    """
    config = getattr(llm, "config", None)
    base = getattr(config, "request_timeout_sec", 600)
    try:
        base = max(1, int(base))
    except (TypeError, ValueError):
        base = 600

    op = operation_name.lower()
    if "step" in op and required_keys > 1:
        # optimizer.step 内部对每 key 串行调一次 LLM；单次由 request_timeout 保护，
        # 外层 timeout 给足总时间。
        return int(base * required_keys * 1.2)
    return base


def _run_textgrad_operation_with_timeout(operation_name: str, timeout_sec: int, operation: Any) -> Any:
    """给 TextGrad 官方 blocking 调用加外层超时。

    TextGrad optimizer/backward 内部可能通过自己的协议或依赖栈调用模型。
    某些 OpenAI-compatible 服务会长时间不返回，也不会及时抛给我们的
    LLMClient retry 逻辑。这里用 worker thread + cancel event 给主流程一个
    可恢复出口：超时后主流程进入 direct rewrite fallback，worker 结果被丢弃。
    """

    result_queue: queue.Queue[tuple[str, Any]] = queue.Queue(maxsize=1)
    cancel: threading.Event = threading.Event()

    def target() -> None:
        try:
            result = operation()
        except BaseException as exc:  # noqa: BLE001 - transfer exact worker failure to caller.
            # Always pass the error back so we don't swallow failures.
            if not cancel.is_set():
                result_queue.put(("error", exc))
            return
        if not cancel.is_set():
            result_queue.put(("result", result))

    thread = threading.Thread(
        target=target,
        name=f"paper_extract_agent_textgrad_{operation_name}",
        daemon=False,
    )
    thread.start()
    thread.join(timeout_sec)
    if thread.is_alive():
        cancel.set()
        _increment_textgrad_stat("timeout_failures")
        _increment_textgrad_stat("timeout_orphan_threads")
        thread.name = f"{thread.name}_orphan"  # marker for diagnostics
        raise TimeoutError(f"TextGrad {operation_name} timed out after {timeout_sec}s")

    status, payload = result_queue.get()
    if status == "error":
        raise payload
    return payload


def _direct_rewrite_prompt_bundle(
    llm: Any,
    stage_name: str,
    current_prompts: dict[str, Any],
    judge_feedback: str,
    required_keys: list[str],
    artifact_context: dict[str, Any],
    judge_rubric: str,
    output_contract: dict[str, Any],
    constraints: list[str],
    optimization_card: str = "",
    textgrad_context_max_chars: int | None = None,
    gradient_texts: dict[str, str] | None = None,
) -> dict[str, str]:
    """TextGrad optimizer 协议失败时，用短上下文直接改写 prompt。

    Uses *optimization_card* instead of the full artifact_context when available,
    preventing the fallback itself from exceeding context limits.

    When *gradient_texts* is provided (the backward pass succeeded but
    ``optimizer.step()`` failed or was skipped), the per-prompt gradients are
    folded into the rewrite so the fallback does not throw away the textual
    gradient TextGrad already computed.
    """
    _increment_textgrad_stat("direct_rewrite_attempts")
    original = {key: str(current_prompts.get(key, "")).strip() for key in required_keys}
    revision_context = _extract_prompt_revision_context(judge_feedback)
    context_limit = _normalize_context_limit(textgrad_context_max_chars)

    if optimization_card.strip():
        artifact_signal = f"Optimization card:\n{_limit_text(optimization_card, context_limit if context_limit is not None else 6000)}"
    else:
        artifact_signal = (
            f"Artifact context summary:\n{_serialize_for_textgrad(artifact_context, max_chars=context_limit if context_limit is not None else 6000)}"
        )

    # Fold any textual gradient TextGrad already computed (backward succeeded)
    # into the fallback. Only non-empty gradients per required key are included,
    # so a missing/empty gradient simply contributes nothing.
    gradient_block = ""
    if gradient_texts:
        per_key_limit = 1500
        gradient_parts: list[str] = []
        for key in required_keys:
            grad_text = str(gradient_texts.get(key, "")).strip()
            if grad_text:
                gradient_parts.append(
                    f"{key}:\n{_limit_text(grad_text, per_key_limit)}"
                )
        if gradient_parts:
            gradient_block = (
                "\n\nTextGrad textual gradients (computed by backward; "
                "optimizer.step() could not apply them — apply them here):\n"
                + "\n\n".join(gradient_parts)
                + "\n"
            )
            _increment_textgrad_stat("gradient_fed_to_fallback")

    prompt = (
        "Rewrite an agent prompt bundle after a failed TextGrad optimizer protocol step.\n\n"
        f"Stage: {stage_name}\n\n"
        f"Required prompt keys:\n{json.dumps(required_keys, ensure_ascii=False)}\n\n"
        f"Current prompts:\n{json.dumps(original, ensure_ascii=False, indent=2)}\n\n"
        f"Judge rubric:\n{_limit_text(judge_rubric, context_limit if context_limit is not None else 2000)}\n\n"
        f"Output contract:\n{_limit_text(json.dumps(output_contract, ensure_ascii=False, indent=2, default=str), context_limit if context_limit is not None else 2000)}\n\n"
        f"{artifact_signal}\n\n"
        f"Judge feedback:\n{_limit_text(revision_context, context_limit if context_limit is not None else 4000)}\n\n"
        f"{gradient_block}"
        f"Constraints:\n{json.dumps(constraints, ensure_ascii=False, indent=2)}\n\n"
        "SEMANTIC PRESERVATION RULE (non-negotiable): "
        "You must refine, extend, or correct the current prompts WITHOUT reversing their structural semantics. "
        "(1) Do NOT flatten a schema that the current prompts structure into nested sections — e.g. if the "
        "current evo_prompt organizes fields into structured sections (catalyst/performance/characterization "
        "etc.), keep that structure; do not rewrite it to 'keep schema flat / avoid nested objects'. "
        "(2) Do NOT ban a JSON-schema keyword ('type', 'properties', 'required') that the prompt's own example "
        "or output contract still requires. "
        "(3) Do NOT contradict any NON-NEGOTIABLE CONTRACT line present in the current prompt. "
        "(4) LOCAL DEDUPLICATION: You MAY merge or remove only redundant or semantically "
        "overlapping sub-fields. Preserve every major domain information category, and never "
        "remove a field solely because the current reference document does not report it. "
        "(5) Do not change the type of key_elements (it must remain an array of objects with "
        "name/description/sub_fields; never an array of strings, never an object mapping). "
        "When feedback calls for structural changes, keep the schema reusable across the domain "
        "rather than narrowing it to the current reference document.\n\n"
        "When the judge provides prompt_revision_instructions, apply them directly "
        "to the relevant prompt keys. When textual gradients are provided, treat "
        "them as authoritative revision directions for the corresponding prompt keys. "
        "Return ONLY one JSON object. It must contain "
        "exactly the required prompt keys. Every value must be a non-empty improved "
        "prompt string. No markdown."
    )
    try:
        raw = generate_text(
            llm,
            prompt,
            system_prompt="You are a precise prompt rewrite assistant. Return valid JSON only.",
            json_mode=True,
        )
        parsed = extract_json_object(raw)
        if not isinstance(parsed, dict):
            raise ValueError("fallback response is not a JSON object")
        updated = {
            key: str(parsed.get(key, "")).strip()
            for key in required_keys
        }
        if not all(updated.values()):
            raise ValueError(f"fallback response missing non-empty keys: {required_keys}")
        return updated
    except Exception as exc:
        _increment_textgrad_stat("direct_rewrite_failures")
        print_event(
            "Direct prompt rewrite fallback also failed; optimization made no progress this round. "
            f"Error: {type(exc).__name__}: {exc}",
            level="ERROR",
            module="paper_extract_agent.textgrad_adapter",
        )
        raise RuntimeError(
            f"TextGrad direct rewrite fallback failed ({type(exc).__name__}: {exc}); "
            "keeping previous prompt bundle for this round."
        ) from exc


def _build_forward_artifact_variable(
    tg: Any,
    engine: LLMClientTextGradEngine,
    stage_name: str,
    prompt_variables: dict[str, Any],
    required_keys: list[str],
    artifact_forward_prompt: str,
) -> Any | None:
    """用 TextGrad BlackboxLLM 从 prompt variables 生成可追踪 artifact 节点。"""
    if not artifact_forward_prompt.strip():
        return None
    forward_input = tg.Variable(
        value=(
            f"STAGE: {stage_name}\n"
            f"FORWARD TASK:\n{artifact_forward_prompt}\n\n"
            "Use the prompt variables below to generate the stage artifact."
        ),
        requires_grad=False,
        role_description="Fixed forward instruction for generating an artifact from prompt variables.",
    )
    for key in required_keys:
        forward_input = (
            forward_input
            + tg.Variable(value=f"\n[{key}]\n", requires_grad=False, role_description=f"Prompt key label {key}.")
            + prompt_variables[key]
        )
    blackbox = tg.BlackboxLLM(
        engine=engine,
        system_prompt=(
            "You are executing the forward pass of an agent stage. "
            "Generate the artifact implied by the prompt variables. Return concise JSON/text only."
        ),
    )
    return blackbox(forward_input)


def _serialize_for_textgrad(data: Any, max_chars: int = 5000) -> str:
    """把产物上下文压成 TextGrad loss 可读文本,避免极长文档淹没优化信号。

    默认上限从 20k 降到 8k(约 2k token),降低 optimizer.step() 全量拼装后
    超过模型上下文上限的风险(如 168K 字符的 PDF 文本 + 完整抽取结果 + 3 个
    prompt + gradient 一次发给 optimizer LLM,轻松突破 2M token)。
    """
    text = json.dumps(data, ensure_ascii=False, indent=2, default=str)
    if not _should_limit_text(text, max_chars):
        return text
    return text[:max_chars] + "\n... [truncated for TextGrad optimization context]"


def _extract_prompt_revision_context(judge_feedback: str) -> str:
    """Extract prompt_revision_instructions from judge feedback for TextGrad / direct rewrite.

    If the judge returned the new structured format with ``prompt_revision_instructions``,
    this text is surfaced prominently so the TextGrad backward engine and the direct rewrite
    fallback both see it alongside the full feedback. If the field is absent, the original
    feedback is returned as-is.
    """
    from .json_utils import extract_json_object

    parsed = extract_json_object(judge_feedback)
    if not isinstance(parsed, dict):
        return judge_feedback
    instructions = parsed.get("prompt_revision_instructions")
    if not isinstance(instructions, list) or not instructions:
        return judge_feedback
    do_not_change = parsed.get("do_not_change")
    risk = parsed.get("risk_if_revised")
    parts = ["PROMPT REVISION INSTRUCTIONS (from judge):"]
    for idx, inst in enumerate(instructions, start=1):
        parts.append(f"  {idx}. {inst}")
    if isinstance(do_not_change, list) and do_not_change:
        parts.append("DO NOT CHANGE:")
        for item in do_not_change:
            parts.append(f"  - {item}")
    if isinstance(risk, list) and risk:
        parts.append("RISKS IF REVISED:")
        for item in risk:
            parts.append(f"  - {item}")
    parts.append(f"\nFULL JUDGE FEEDBACK:\n{judge_feedback}")
    return "\n".join(parts)


def _extract_document_signals(
    artifact_context: dict[str, Any],
) -> tuple[list[str], list[str], str]:
    """Extract section verdicts and per-document issues from artifact_context.

    Handles all textgrad_artifact_mode levels:
    - summary: light verdict info + review_issues
    - compact_full: truncated section data
    - full_section: full section extraction detail

    Returns (section_failures, review_issues, verdict_summary).
    """
    section_failures: list[str] = []
    review_issues: list[str] = []
    verdict_tallies: dict[str, int] = {}

    documents = artifact_context.get("documents")
    if not isinstance(documents, list):
        # plan_evo context — extract schema/framework signals instead
        return _extract_plan_evo_signals(artifact_context)

    for doc in documents:
        if not isinstance(doc, dict):
            continue
        doc_name = str(doc.get("source_file", Path(doc.get("output_dir", "?")).name) or "")
        if not doc_name or doc_name == "?":
            doc_name = f"doc_{id(doc)}"

        # --- section verdicts -----------------------------------------------
        section_verdicts = doc.get("section_verdicts")
        if isinstance(section_verdicts, dict):
            for section_name, verdict in section_verdicts.items():
                verdict_upper = str(verdict).upper().strip()
                verdict_tallies[verdict_upper] = verdict_tallies.get(verdict_upper, 0) + 1
                if verdict_upper in ("MAJOR_ERROR", "FAILED"):
                    section_failures.append(f"{doc_name}: {section_name} → {verdict_upper}")

        # --- evaluation_log sections ----------------------------------------
        evaluation = doc.get("evaluation_log")
        if isinstance(evaluation, dict):
            sections = evaluation.get("sections") or {}
            for section_name, section in (sections if isinstance(sections, dict) else {}).items():
                if not isinstance(section, dict):
                    continue
                verdict = str(section.get("final_verdict", "")).upper()
                if verdict:
                    verdict_tallies[verdict] = verdict_tallies.get(verdict, 0) + 1
                if verdict in ("MAJOR_ERROR", "FAILED"):
                    section_failures.append(f"{doc_name}: {section_name} → {verdict}")
                # Collect review issues from attempts
                for attempt in section.get("attempts", []) or []:
                    if not isinstance(attempt, dict):
                        continue
                    for issue in attempt.get("issues", []) or []:
                        issue_text = str(issue).strip()
                        if issue_text:
                            review_issues.append(issue_text)

        # --- top-level review_issues ----------------------------------------
        for issue in doc.get("review_issues", []) or []:
            issue_text = str(issue).strip()
            if issue_text and issue_text not in review_issues:
                review_issues.append(issue_text)

        # --- review_status --------------------------------------------------
        status = str(doc.get("review_status", "")).upper()
        if status:
            verdict_tallies[status] = verdict_tallies.get(status, 0) + 1

    # Dedup
    section_failures = list(dict.fromkeys(section_failures))[:10]
    review_issues = list(dict.fromkeys(review_issues))[:10]

    verdict_summary = ", ".join(
        f"{k}={v}" for k, v in sorted(verdict_tallies.items())
    ) if verdict_tallies else ""

    return section_failures, review_issues, verdict_summary


def _extract_plan_evo_signals(
    artifact_context: dict[str, Any],
) -> tuple[list[str], list[str], str]:
    """Extract schema/framework structural signals for plan_evo optimization."""
    section_failures: list[str] = []
    review_issues: list[str] = []

    framework = artifact_context.get("framework")
    schema = artifact_context.get("schema")

    if isinstance(framework, dict):
        key_elements = framework.get("key_elements")
        if isinstance(key_elements, list):
            review_issues.append(
                f"framework has {len(key_elements)} key_elements: "
                f"{', '.join(str(e.get('name', '?')) for e in key_elements[:10] if isinstance(e, dict))}"
            )

    if isinstance(schema, dict):
        top_sections = [k for k in schema if isinstance(schema.get(k), dict)]
        review_issues.append(f"schema has {len(top_sections)} top-level sections")
        if len(top_sections) <= 2 and len(top_sections) > 0:
            section_failures.append(
                f"schema has only {len(top_sections)} section(s): {top_sections}"
            )

    return section_failures, review_issues, ""



def _build_optimization_card(
    stage_name: str,
    goal: str,
    judge_feedback: str,
    judge_rubric: str,
    artifact_context: dict[str, Any],
    output_contract: dict[str, Any],
    max_chars: int = 10000,
    item_max_chars: int | None = None,
) -> str:
    """Build a compact optimization signal from full pipeline context.

    Extracts failure patterns, missing fields, hallucination cases, prompt revision
    instructions, and null-policy issues from the judge feedback and artifact context.
    The output is a text block suitable for TextLoss backward and direct_rewrite,
    replacing the full extraction artifact which can exceed 100K+ chars.
    """
    from .json_utils import extract_json_object

    parsed = extract_json_object(judge_feedback)
    if not isinstance(parsed, dict):
        parsed = {}

    goal_summary = _limit_text(str(goal or "").strip(), item_max_chars if item_max_chars is not None else 500)

    # --- failure patterns ---------------------------------------------------
    failure_patterns: list[str] = []
    for source in ("issues", "weaknesses"):
        raw = parsed.get(source)
        if isinstance(raw, list):
            for item in raw:
                text = str(item).strip()
                if text and len(text) > 3:
                    failure_patterns.append(_limit_text(text, item_max_chars if item_max_chars is not None else 300))
    # dedup preserve order
    seen: set[str] = set()
    deduped: list[str] = []
    for pat in failure_patterns:
        if pat not in seen:
            seen.add(pat)
            deduped.append(pat)
    failure_patterns = deduped[:8]

    # --- missing fields -----------------------------------------------------
    missing_fields: list[str] = []
    for source in ("missing_required_fields", "missing_key_information", "missing_fields"):
        raw = parsed.get(source)
        if isinstance(raw, list):
            for item in raw:
                text = str(item).strip()
                if text and len(text) > 2:
                    missing_fields.append(_limit_text(text, item_max_chars if item_max_chars is not None else 300))
    missing_fields = list(dict.fromkeys(missing_fields))[:6]

    # --- unsupported / unfaithful cases -------------------------------------
    unsupported_cases: list[str] = []
    critical_log = parsed.get("critical_error_log")
    if isinstance(critical_log, dict):
        for source in ("hallucinated_entities", "hallucinated_values", "contradictions"):
            raw = critical_log.get(source)
            if isinstance(raw, list):
                for item in raw:
                    text = str(item).strip()
                    if text and len(text) > 2:
                        unsupported_cases.append(_limit_text(text, item_max_chars if item_max_chars is not None else 300))
    unsupported_cases = list(dict.fromkeys(unsupported_cases))[:6]

    # --- prompt revision instructions ---------------------------------------
    prompt_edits: list[str] = []
    instructions = parsed.get("prompt_revision_instructions")
    if isinstance(instructions, list):
        for inst in instructions:
            text = str(inst).strip()
            if text and len(text) > 3:
                prompt_edits.append(_limit_text(text, item_max_chars if item_max_chars is not None else 500))
    if not prompt_edits:
        revision = parsed.get("revision_advice") or ""
        if revision and str(revision).strip():
            prompt_edits.append(_limit_text(str(revision).strip(), item_max_chars if item_max_chars is not None else 800))

    # --- null policy issues -------------------------------------------------
    null_policy_issues: list[str] = []
    for key in ("null_policy_issues", "missing_value_handling"):
        raw = parsed.get(key)
        if isinstance(raw, list):
            for item in raw:
                text = str(item).strip()
                if text:
                    null_policy_issues.append(_limit_text(text, item_max_chars if item_max_chars is not None else 300))

    # --- document-level signals from artifact_context ------------------------
    doc_section_failures, doc_review_issues, doc_verdict_summary = _extract_document_signals(
        artifact_context
    )
    # Merge document review issues into failure patterns
    for issue in doc_review_issues:
        if issue not in seen:
            seen.add(issue)
            failure_patterns.append(_limit_text(issue, item_max_chars if item_max_chars is not None else 300))
    failure_patterns = failure_patterns[:8]

    # --- assemble card ------------------------------------------------------
    parts: list[str] = []
    parts.append(f"OPTIMIZATION CARD — {stage_name}")
    if goal_summary:
        parts.append(f"Goal: {goal_summary}")
    parts.append("")

    def _emit_section(heading: str, items: list[str]) -> None:
        if not items:
            return
        parts.append(f"## {heading}")
        for item in items:
            parts.append(f"- {item}")
        parts.append("")

    _emit_section("Top failure patterns", failure_patterns)
    _emit_section("Top missing fields", missing_fields)
    _emit_section("Unsupported / unfaithful cases", unsupported_cases)
    _emit_section("Required prompt edits", prompt_edits)
    _emit_section("Null-policy issues", null_policy_issues)
    if doc_verdict_summary:
        parts.append(f"## Section verdict summary\n{doc_verdict_summary}\n")
    if doc_section_failures:
        _emit_section("Failing sections (MAJOR_ERROR / FAILED per document)", doc_section_failures)

    if item_max_chars == 0 and artifact_context:
        parts.append("## Full artifact context")
        parts.append(_serialize_for_textgrad(artifact_context, max_chars=0))
        parts.append("")


    # --- budget aware score snapshot ----------------------------------------
    score = parsed.get("overall_score")
    if score is not None:
        parts.append(f"Score: {score}")

    card = "\n".join(parts)
    if _should_limit_text(card, max_chars):
        card = card[:max_chars] + "\n... [optimization card truncated]"

    with _TEXTGRAD_STATS_LOCK:
        _TEXTGRAD_STATS.setdefault("optimization_card_chars", []).append(len(card))
    return card


def _select_prompt_assets(
    stage_name: str,
    required_keys: list[str],
    optimization_card: str,
    judge_feedback: str,
) -> list[str]:
    """Return every prompt key to optimize.

    TextGrad's official method backpropagates a shared loss gradient to *all*
    prompt variables and ``optimizer.step()`` updates every variable passed to
    it. Narrowing to a single key (the old behaviour) silently dropped the
    gradient signal for the other prompts, deviating from the official
    "optimize all via shared gradient" approach. Since the fallback-frequency
    audit showed context overflow never triggers at current scale, there is no
    reason to keep the single-key narrowing — return all keys so every prompt
    receives its gradient every round.
    """
    return list(required_keys)


def _estimate_textgrad_step_tokens(
    prompt_variables: dict[str, Any],
    gradient_texts: dict[str, str],
    constraints: list[str],
    batch_card_chars: int = 0,
    feedback_chars: int = 0,
) -> dict[str, int]:
    """Estimate total tokens that optimizer.step() would send to the LLM.

    Uses chars ÷ 2.0 as a conservative token estimator.  Mixed CN/EN content
    has English ≈ 4 chars/tok and Chinese ≈ 1.5–2 chars/tok; dividing by 2.0
    gives a ~50% safety margin on top of the TextGrad internal framing
    overhead (system prompt, role descriptions, formatting, etc.).

    Includes batch card and feedback contributions so preflight catches
    context overflows from batch combined_i accumulation, not just the
    gradient/prompt/constraint sources.

    Also accounts for ``var.gradients_context`` overhead: ``optimizer.step()``
    calls ``get_gradient_and_context_text()`` which wraps each gradient with
    ``GRADIENT_TEMPLATE`` containing the full ``combined_i`` text when
    ``gradients_context[g]`` is not None.  This is the dominant source of
    context consumption in batch mode — far larger than the gradient value
    fetched by ``_read_gradient_texts``.
    """
    prompt_var_chars = sum(len(str(v.value if hasattr(v, "value") else v)) for v in prompt_variables.values())
    gradient_chars = sum(len(g) for g in gradient_texts.values())
    constraint_chars = sum(len(c) for c in constraints)
    overhead = 4000  # system prompt + instruction framing + TextGrad internal wrapping

    # --- gradients_context overhead ---
    # Each gradient with a non-None gradients_context entry is wrapped as:
    #   <CONVERSATION>{context}</CONVERSATION>
    #   <FEEDBACK>{feedback}</FEEDBACK>
    # where ``context`` is the value of the combined_i variable passed to
    # _build_loss (≈ 50K chars when prompts are canonicalized, but can be
    # 400K+ chars if prompts have grown).
    _ctx_overhead = 0
    for var in prompt_variables.values():
        raw_grads = getattr(var, "gradients", None)
        if not raw_grads:
            continue
        ctx_dict = getattr(var, "gradients_context", None)
        if ctx_dict is None:
            continue
        for g in raw_grads:
            ctx = ctx_dict.get(g)
            if ctx is not None:
                context_text = str(ctx.get("context", ""))
                _ctx_overhead += len(context_text) + 300  # 300 = GRADIENT_TEMPLATE framing

    total_chars = prompt_var_chars + gradient_chars + constraint_chars + batch_card_chars + feedback_chars + overhead + _ctx_overhead
    # Safety multiplier: TextGrad's optimizer.step() internally wraps gradients
    # with conversation/feedback templates and adds role descriptions that
    # _estimate_textgrad_step_tokens cannot fully account for.  Empirically
    # the actual request can be 2x the estimated chars.  Apply a 1.5x margin
    # so the preflight check triggers skip→fallback before HTTP 400.
    estimated_tokens = max(1, int(total_chars * 1.5 / 2.0))
    return {
        "textgrad_step_estimated_tokens": estimated_tokens,
        "prompt_var_chars": prompt_var_chars,
        "gradient_chars": gradient_chars,
        "constraint_chars": constraint_chars,
        "batch_card_chars": batch_card_chars,
        "feedback_chars": feedback_chars,
        "context_overhead_chars": _ctx_overhead,
        "total_chars": total_chars,
        "overhead": overhead,
    }


# ── step-context compaction constants ─────────────────────────────────────
# Per-context budget for optimizer.step(): compact the repeated combined_i
# context, not the useful gradient first. Batch mode amplifies this — N
# gradients × budget must stay below the model limit.
_STEP_GRADIENT_MAX_CHARS = 8000
# Raw textual gradients are more semantically important than the repeated
# combined_i context. Keep a larger budget for the gradient value itself while
# still compacting context.
_STEP_RAW_GRADIENT_MAX_CHARS = 30000
# plan_evo usually has only two prompt variables and no per-document batch
# amplification. Keep more of its single-loss gradient by default; explicit
# textgrad_context_max_chars still overrides this.
_PLAN_EVO_SINGLE_RAW_GRADIENT_MAX_CHARS = 50000
_PLAN_EVO_SINGLE_CONTEXT_MAX_CHARS = 30000
# Signal markers: lines containing any of these tokens are kept first.
_STEP_SIGNAL_TOKENS = (
    "should", "must", "missing", "improve", "avoid", "fail",
    "omit", "hallucinat", "unsupported", "contradict", "wrong",
    "incomplete", "insufficien", "reward", "penalize", "require",
    "preserve", "do not", "never", "ensure", "critical", "key",
)


def _gradient_compaction_limits(
    *,
    stage_name: str,
    use_batch: bool,
    gradient_limit: int,
    explicit_context_limit: bool = False,
) -> tuple[int, int]:
    """Return per-gradient and per-context budgets for TextGrad step().

    ``gradient_limit`` comes from user config/defaults.  In batch mode the
    limits are strict because every document contributes a separate gradient
    and ``combined_i`` context.  In plan_evo single-loss mode the default is
    intentionally wider, because the gradient is small in count and usually
    carries high-value schema/prompt revision signal.
    """
    if explicit_context_limit:
        return gradient_limit, gradient_limit
    if use_batch:
        return _STEP_RAW_GRADIENT_MAX_CHARS, _STEP_GRADIENT_MAX_CHARS
    if stage_name == "plan_evo":
        return (
            max(gradient_limit, _PLAN_EVO_SINGLE_RAW_GRADIENT_MAX_CHARS),
            max(gradient_limit, _PLAN_EVO_SINGLE_CONTEXT_MAX_CHARS),
        )
    return gradient_limit, gradient_limit


def _make_step_gradient_compact(gradient_text: str, max_chars: int = _STEP_GRADIENT_MAX_CHARS) -> str:
    """Extract prompt-editing signals from a raw TextGrad gradient.

    Keeps sentences that carry concrete editing directives (should, must,
    missing, improve, avoid, …) and drops boilerplate, role descriptions,
    and full JSON dumps.  If no signal-bearing sentence is found, falls
    back to a simple head-truncation.
    """
    text = str(gradient_text or "")
    if len(text) <= max_chars:
        return text

    import re

    # Split on sentence boundaries
    sentences = re.split(r"(?<=[.!?])\s+(?=[A-Z])", text)
    signal_lines: list[str] = []
    other_lines: list[str] = []

    _drop = frozenset(
        {
            "textgrad", "gradient", "backpropagat", "variable",
            "requires_grad", "role_description", "this is a", "you are a",
            "combined_i", "fixed_prefix", "feedback_suffix",
        }
    )

    for sent in sentences:
        stripped = sent.strip()
        if not stripped:
            continue
        lower = stripped.lower()
        if any(m in lower for m in _drop):
            continue
        if any(tok in lower for tok in _STEP_SIGNAL_TOKENS):
            signal_lines.append(stripped)
        else:
            other_lines.append(stripped)

    # Assemble from signal lines first, then fill remaining budget with others
    result_parts: list[str] = []
    budget = max_chars
    for line in (signal_lines + other_lines):
        candidate = f"{' '.join(result_parts)} {line}".strip()
        if len(candidate) > budget:
            if not result_parts:
                result_parts.append(line[:budget])
            break
        result_parts.append(line)

    result = " ".join(result_parts).strip()
    if result and len(result) >= max_chars - 32:
        tail_budget = max(1000, min(max_chars // 5, 8000))
        marker = "\n...[tail preserved after gradient compaction]...\n"
        head_budget = max_chars - tail_budget - len(marker)
        if head_budget > 0:
            tail = text[-tail_budget:].strip()
            result = (result[:head_budget].rstrip() + marker + tail)[-max_chars:]
    return result or text[:max_chars]


def _compact_textgrad_variable_gradients(
    prompt_variables: dict[str, Any],
    *,
    max_gradient_chars: int,
    max_context_chars: int,
) -> None:
    """Mutate TextGrad variables so optimizer.step sees compact gradients.

    TextGrad optimizer.step calls ``get_gradient_and_context_text(var)``. That
    function wraps every gradient with ``var.gradients_context[g]["context"]``;
    the context is the full ``combined_i`` used during backward and is usually
    the dominant token cost. Compacting only a copied gradient string is not
    enough, so this helper rewrites both gradient values and string contexts.
    """
    for var in prompt_variables.values():
        raw_gradients = getattr(var, "gradients", None)
        if not raw_gradients:
            continue

        context_map = getattr(var, "gradients_context", None)
        new_gradients: list[Any] = []
        new_context_map: dict[Any, Any] = {}

        for gradient in list(raw_gradients):
            gradient_obj = gradient
            gradient_text = _gradient_value_text(gradient_obj)
            compacted_gradient = _make_step_gradient_compact(
                gradient_text,
                max_chars=max_gradient_chars,
            )
            if compacted_gradient != gradient_text:
                gradient_obj = _set_gradient_value_text(gradient_obj, compacted_gradient)
                _increment_textgrad_stat("gradient_compactions")

            context_value = _lookup_gradient_context(context_map, gradient)
            if isinstance(context_value, dict) and isinstance(context_value.get("context"), str):
                context_text = str(context_value.get("context", ""))
                compacted_context = _make_step_context_compact(
                    context_text,
                    max_chars=max_context_chars,
                )
                if compacted_context != context_text:
                    context_value = {**context_value, "context": compacted_context}
                    _increment_textgrad_stat("gradient_compactions")
            new_context_map[gradient_obj] = context_value
            new_gradients.append(gradient_obj)

        if isinstance(raw_gradients, set):
            setattr(var, "gradients", set(new_gradients))
        elif isinstance(raw_gradients, tuple):
            setattr(var, "gradients", tuple(new_gradients))
        else:
            setattr(var, "gradients", list(new_gradients))
        if context_map is not None:
            setattr(var, "gradients_context", new_context_map)


def _gradient_value_text(gradient: Any) -> str:
    if hasattr(gradient, "get_value") and callable(getattr(gradient, "get_value")):
        try:
            return str(gradient.get_value() or "")
        except Exception:
            pass
    if hasattr(gradient, "value"):
        return str(getattr(gradient, "value") or "")
    return str(gradient or "")


def _set_gradient_value_text(gradient: Any, value: str) -> Any:
    if hasattr(gradient, "set_value") and callable(getattr(gradient, "set_value")):
        try:
            gradient.set_value(value)
            return gradient
        except Exception:
            pass
    if hasattr(gradient, "value"):
        try:
            setattr(gradient, "value", value)
            return gradient
        except Exception:
            pass
    return value


def _lookup_gradient_context(context_map: Any, gradient: Any) -> Any:
    if context_map is None:
        return None
    try:
        return context_map.get(gradient)
    except AttributeError:
        pass
    try:
        return context_map[gradient]
    except Exception:
        return None


def _make_step_context_compact(context_text: str, max_chars: int) -> str:
    """Compact TextGrad's combined_i context before optimizer.step."""
    text = str(context_text or "")
    if len(text) <= max_chars:
        return text
    signal_lines: list[str] = []
    for line in text.splitlines():
        cleaned = line.strip()
        if not cleaned:
            continue
        lower = cleaned.lower()
        if any(token in lower for token in _STEP_SIGNAL_TOKENS) and cleaned not in signal_lines:
            signal_lines.append(cleaned)
        if len("\n".join(signal_lines)) >= max_chars:
            break
    if signal_lines:
        compacted = "\n".join(signal_lines)
        return compacted[:max_chars]

    half = max(1, (max_chars - 80) // 2)
    return text[:half] + "\n... [combined_i context compacted] ...\n" + text[-half:]


def _compact_gradient(gradient_text: str, max_chars: int = 3000) -> str:
    """Backward-compatible wrapper — delegates to the step-context compactor."""
    return _make_step_gradient_compact(gradient_text, max_chars=max_chars)


def _read_gradient_texts(
    prompt_variables: dict[str, Any],
) -> dict[str, str]:
    """Read aggregated gradient text from each prompt variable after backward.

    TextGrad 0.1.x stores backward gradients in the plural ``var.gradients``
    set (a set of Variable objects).  ``get_gradient_text()`` aggregates them
    into a single string.  We read that aggregated text here for two purposes:

    1. Logging the raw gradient size per prompt key.
    2. Feeding gradients into the direct-rewrite fallback when ``step()``
       fails or is skipped (so the fallback is not gradient-blind).

    This is read-only: it does NOT mutate ``var.gradients`` or
    ``var.gradients_context``, so ``step()`` still sees the full backward
    context for effective prompt updates.
    """
    gradients: dict[str, str] = {}
    for key, var in prompt_variables.items():
        get_gradient_text = getattr(var, "get_gradient_text", None)
        if not callable(get_gradient_text):
            gradients[key] = ""
            continue
        try:
            grad_text = str(get_gradient_text() or "")
        except Exception:
            grad_text = ""
        # Filter out the placeholder TextGrad returns when no gradient was set.
        if "Parameter" in grad_text:
            grad_text = ""
        gradients[key] = grad_text
    return gradients


def _truncate_text(text: str, max_chars: int) -> str:
    """裁剪普通文本，防止 fallback prompt 继续过长。"""
    return _limit_text(text, max_chars)


def _normalize_context_limit(max_chars: int | None) -> int | None:
    """Normalize optional context limit; None keeps local defaults, 0 disables truncation."""
    if max_chars is None:
        return None
    value = int(max_chars)
    if value < 0:
        return 0
    return value


def _should_limit_text(text: str, max_chars: int | None) -> bool:
    """Return whether text should be truncated under the configured limit."""
    if max_chars is None or int(max_chars) <= 0:
        return False
    return len(str(text or "")) > int(max_chars)


def _limit_text(text: str, max_chars: int | None) -> str:
    """Limit text length; max_chars <= 0 means keep the original text."""
    text = str(text or "")
    if not _should_limit_text(text, max_chars):
        return text
    return text[: int(max_chars)] + "\n... [truncated]"


def _is_non_retryable_error(exc: Exception) -> bool:
    """判断异常是否属于"重试也不会好"的类型(context overflow、认证、权限等)。"""
    message = str(exc).lower()
    non_retryable_markers = (
        "contextwindowexceeded",
        "contextwindowexceedederror",
        "context window",
        "context_length_exceeded",
        "maximum context length",
        "messages resulted in",
        "too many tokens",
        "reduce the length",
        "authentication",
        "unauthorized",
        "forbidden",
        "not found",
        "permission",
    )
    return any(marker in message for marker in non_retryable_markers)


def _default_constraints(stage_name: str, required_keys: list[str]) -> list[str]:
    """给 TextGrad optimizer 的轻量约束，防止 judge 语言污染任务提示词。"""
    constraints = [
        f"Only optimize these {stage_name} prompt keys: {', '.join(required_keys)}.",
        "Do not mention TextGrad, gradients, scores, rubrics, or optimization internals.",
        "Keep prompts task-general; do not hard-code one generated answer.",
        "Preserve strict JSON output requirements when the original prompt requires JSON.",
    ]
    if stage_name == "plan_evo":
        constraints.extend(
            [
                "This project uses a project-specific extraction schema format, not JSON Schema draft-07.",
                "Do not require `$schema`, draft-07 top-level `type/properties`, or JSON Schema `required` arrays.",
                "Boolean `required` flags are valid in this project schema contract.",
                "Optimize for reusable extraction sections and downstream scientific extraction, not validator compatibility.",
                "CRITICAL: Preserve every major domain information category across reusable "
                "framework key_elements. You may merge or remove only redundant or semantically "
                "overlapping sub-fields; never remove a category solely because a particular "
                "reference paper does not report it.",
                "CRITICAL: The plan_prompt must generate a framework with key_elements that are "
                "domain-level concepts, not paper-specific entities. Do not rewrite the plan_prompt "
                "to narrow key_elements to match the contents of specific reference papers.",
            ]
        )
    return constraints
