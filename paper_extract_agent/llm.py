"""paper_extract_agent 使用的统一 LLM 调用封装。"""

from __future__ import annotations

import base64
import threading
import time
import json
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

from .config import APIConfig
from .logging_utils import print_event


class UsageTracker:
    """单次运行内共享的 token usage 统计器。"""

    def __init__(self) -> None:
        """初始化空 usage 统计。"""
        self._lock = threading.Lock()
        self._totals = _empty_usage_totals()

    def record(self, parsed: dict[str, int | bool], provider: str, endpoint: str, model: str) -> None:
        """记录一次模型调用 usage。"""
        with self._lock:
            self._totals["calls"] += 1
            self._totals["input_tokens"] += parsed["input_tokens"]
            self._totals["output_tokens"] += parsed["output_tokens"]
            self._totals["total_tokens"] += parsed["total_tokens"]
            self._totals["records"].append(
                {
                    "provider": provider,
                    "endpoint": endpoint,
                    "model": model,
                    **parsed,
                }
            )

    def snapshot(self) -> dict[str, Any]:
        """返回当前 run-local usage 快照。"""
        with self._lock:
            snapshot = dict(self._totals)
            snapshot["records"] = list(self._totals.get("records", []))
            return snapshot


def _empty_usage_totals() -> dict[str, Any]:
    """构造空 usage 累计结构。"""
    return {
        "calls": 0,
        "input_tokens": 0,
        "output_tokens": 0,
        "total_tokens": 0,
        "records": [],
    }


class LLMClient:
    """普通 LLM 调用的轻量后端切换器。

    .. note::
        ``_usage_lock`` / ``_usage_totals`` / ``reset_usage`` / ``usage_snapshot`` /
        ``_record_usage`` 这一组 class-level 字段是 **legacy**:
        每个 run 的 token 统计请用 ``usage_tracker.snapshot()``(run-local,
        每次 run 独立)。这些 classmethod 仅为向后兼容旧测试保留,新代码不要使用。
    """

    # legacy: 进程级累计 usage,仅供旧测试与外部 caller 调用 ``LLMClient.usage_snapshot()``;
    # 新代码请用 run-local UsageTracker。
    _usage_lock = threading.Lock()
    _usage_totals: dict[str, Any] = _empty_usage_totals()

    def __init__(self, config: APIConfig, usage_tracker: UsageTracker | None = None):
        """保存配置，并把 SDK client 的创建延迟到第一次真实调用。"""
        self.config = config
        self.usage_tracker = usage_tracker or UsageTracker()
        self._client: Any | None = None
        self._http_client: Any | None = None
        self._json_mode_supported: bool | None = None

    @property
    def client(self) -> Any:
        """懒加载 SDK client。"""
        if self._client is None:
            if self.config.api_type == "gemini":
                from google import genai

                self._client = genai.Client(api_key=self.config.api_key)
            elif self.config.api_type == "openai":
                import httpx
                from openai import OpenAI

                self._http_client = httpx.Client(
                    trust_env=bool(self.config.use_env_proxy),
                    timeout=self.config.request_timeout_sec,
                )
                kwargs: dict[str, Any] = {
                    "api_key": self.config.api_key,
                    "max_retries": 0,
                    "http_client": self._http_client,
                }
                if self.config.base_url:
                    kwargs["base_url"] = self.config.base_url
                kwargs["timeout"] = self.config.request_timeout_sec
                extra = getattr(self.config, "extra_headers", {})
                if extra:
                    kwargs["default_headers"] = extra
                self._client = OpenAI(**kwargs)
            else:
                raise ValueError(f"Unsupported api_type: {self.config.api_type}")
        return self._client

    def _reset_openai_client(self) -> None:
        """Detach and best-effort close this instance's OpenAI SDK client."""
        old_client = self._client
        old_http_client = self._http_client
        self._client = None
        self._http_client = None
        if old_client is not None:
            close = getattr(old_client, "close", None)
            if callable(close):
                try:
                    close()
                except Exception as exc:  # noqa: BLE001 - preserve the original retry
                    print_event(
                        "OpenAI client close failed during connection-pool reset: "
                        f"{type(exc).__name__}: {exc}",
                        level="WARNING",
                        module="paper_extract_agent.llm",
                    )
        if old_http_client is not None:
            close_http = getattr(old_http_client, "close", None)
            if callable(close_http):
                try:
                    close_http()
                except Exception as exc:  # noqa: BLE001 - preserve the original retry
                    print_event(
                        "OpenAI HTTP transport close failed during connection-pool reset: "
                        f"{type(exc).__name__}: {exc}",
                        level="WARNING",
                        module="paper_extract_agent.llm",
                    )

    def generate(self, prompt: str, system_prompt: str | None = None, json_mode: bool = False) -> str:
        """用当前配置的供应商生成一次文本回复。"""
        if self.config.api_type == "gemini":
            return self._generate_gemini(prompt, system_prompt, json_mode=json_mode)
        if self.config.use_responses_file_input:
            return self._generate_openai_responses(prompt, system_prompt, json_mode=json_mode)
        return self._generate_openai(prompt, system_prompt, json_mode=json_mode)

    def upload_pdf_and_wait(
        self,
        pdf_path: str,
        poll_interval_sec: int = 2,
        max_wait_sec: int = 300,
    ) -> str:
        """准备 PDF 文件引用；OpenAI 使用本地路径，Gemini 上传并等待可用。"""
        if self.config.api_type == "openai" and self.config.use_responses_file_input:
            file_path = Path(pdf_path).resolve()
            if not file_path.is_file():
                raise FileNotFoundError(f"PDF file does not exist: {file_path}")
            if file_path.suffix.lower() != ".pdf":
                raise ValueError(f"Inline Responses file input requires a PDF: {file_path}")
            if file_path.stat().st_size <= 0:
                raise ValueError(f"PDF file is empty: {file_path}")
            return str(file_path)
        if self.config.api_type != "gemini":
            raise RuntimeError(
                "Direct PDF upload requires api_type='gemini' or api_type='openai' with use_responses_file_input=true."
            )
        file_path = Path(pdf_path)
        file_obj = self.client.files.upload(
            file=str(file_path),
            config={"mime_type": "application/pdf", "display_name": file_path.name},
        )
        file_name = getattr(file_obj, "name", "")
        state = getattr(file_obj, "state", None)
        waited = 0
        while state == "PROCESSING":
            if waited >= max_wait_sec:
                raise RuntimeError(f"File still processing after {max_wait_sec}s: {file_name}")
            time.sleep(poll_interval_sec)
            waited += poll_interval_sec
            file_obj = self.client.files.get(name=file_name)
            state = getattr(file_obj, "state", None)
        if state == "FAILED":
            raise RuntimeError(f"File processing failed: {file_name}")
        return file_name

    def generate_with_file(
        self,
        file_ref: str,
        prompt: str,
        system_prompt: str | None = None,
        json_mode: bool = False,
        strict_json_mode: bool = False,
    ) -> str:
        """基于已准备的文件引用生成回复。"""
        return self.generate_with_files(
            [file_ref], prompt, system_prompt=system_prompt, json_mode=json_mode, strict_json_mode=strict_json_mode
        )

    def generate_with_files(
        self,
        file_refs: list[str],
        prompt: str,
        system_prompt: str | None = None,
        json_mode: bool = False,
        strict_json_mode: bool = False,
    ) -> str:
        """基于一个或多个文件引用生成回复。"""
        file_refs = [file_ref for file_ref in file_refs if file_ref]
        if not file_refs:
            return self.generate(prompt, system_prompt=system_prompt or "", json_mode=json_mode)
        if self.config.api_type == "openai" and self.config.use_responses_file_input:
            return self._generate_openai_with_files(
                file_refs, prompt, system_prompt, json_mode=json_mode, strict_json_mode=strict_json_mode
            )
        if self.config.api_type != "gemini":
            raise RuntimeError(
                "File-based generation requires api_type='gemini' or api_type='openai' with use_responses_file_input=true."
            )
        from google.genai import types

        file_parts = []
        for file_ref in file_refs:
            file_obj = self.client.files.get(name=file_ref)
            file_parts.append(types.Part.from_uri(file_uri=file_obj.uri, mime_type=file_obj.mime_type))
        full_prompt = f"{system_prompt}\n\n{prompt}" if system_prompt else prompt
        response = self.client.models.generate_content(
            model=self.config.model,
            contents=[*file_parts, full_prompt],
            config=self._gemini_generation_config(json_mode=json_mode),
        )
        self._record_response_usage(response, provider="gemini", endpoint="generate_content", model=self.config.model)
        return getattr(response, "text", "") or ""

    def _generate_gemini(self, prompt: str, system_prompt: str | None, json_mode: bool = False) -> str:
        """调用 Gemini 文本生成接口，并返回纯文本。"""
        full_prompt = f"{system_prompt}\n\n{prompt}" if system_prompt else prompt
        response = self.client.models.generate_content(
            model=self.config.model,
            contents=full_prompt,
            config=self._gemini_generation_config(json_mode=json_mode),
        )
        self._record_response_usage(response, provider="gemini", endpoint="generate_content", model=self.config.model)
        return getattr(response, "text", "") or ""

    def _gemini_generation_config(self, json_mode: bool = False) -> dict[str, Any]:
        """构造 Gemini 生成配置；JSON 任务直接启用 Gemini 原生 JSON MIME。"""
        config: dict[str, Any] = {
            "temperature": self.config.temperature,
            "max_output_tokens": self.config.max_tokens,
        }
        if json_mode:
            config["response_mime_type"] = "application/json"
        return config

    def _generate_openai(self, prompt: str, system_prompt: str | None, json_mode: bool = False) -> str:
        """调用 OpenAI-compatible chat completions 接口。"""
        messages = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": prompt})
        kwargs: dict[str, Any] = {
            "model": self.config.model,
            "messages": messages,
            "temperature": self.config.temperature,
            "max_tokens": self.config.max_tokens,
            "timeout": self.config.request_timeout_sec,
        }
        if self._should_use_json_mode(json_mode):
            kwargs["response_format"] = {"type": "json_object"}
        response = self._create_openai_chat_completion_with_retry(kwargs)
        self._record_openai_dict_usage(response, provider="openai", endpoint="chat.completions", model=self.config.model)
        choices = response.get("choices") or []
        return str((choices[0].get("message", {}).get("content", "") if choices else "") or "")

    def _create_openai_chat_completion_with_retry(self, kwargs: dict[str, Any]) -> Any:
        """调用 chat.completions，并对 JSON Mode 降级和临时 429 做统一处理。"""
        current_kwargs = dict(kwargs)
        max_attempts = 5
        max_retries = max_attempts - 1
        for attempt in range(max_attempts):
            try:
                return self._post_openai_chat_completion(current_kwargs)
            except Exception as exc:
                if "response_format" in current_kwargs and _is_response_format_unsupported_error(exc):
                    self._json_mode_supported = False
                    print_event(
                        "JSON Mode disabled for openai chat.completions after response_format error: "
                        f"{type(exc).__name__}: {exc}",
                        level="WARNING",
                        module="paper_extract_agent.llm",
                    )
                    current_kwargs.pop("response_format", None)
                    continue
                if attempt < max_retries and _is_transient_rate_limit_error(exc):
                    delay = min(180.0, 30.0 * (2 ** attempt))
                    print_event(
                        "OpenAI-compatible chat.completions transient rate limit; "
                        f"retry {attempt + 1}/{max_retries} after {delay:.1f}s: {type(exc).__name__}: {exc}",
                        level="WARNING",
                        module="paper_extract_agent.llm",
                    )
                    time.sleep(delay)
                    continue
                if attempt < max_retries and (_is_transient_server_error(exc) or _is_upstream_stream_interrupted_error(exc)):
                    delay = min(180.0, 10.0 * (2 ** attempt))
                    print_event(
                        "OpenAI-compatible chat.completions transient server error; "
                        f"retry {attempt + 1}/{max_retries} after {delay:.1f}s: {type(exc).__name__}: {exc}",
                        level="WARNING",
                        module="paper_extract_agent.llm",
                    )
                    time.sleep(delay)
                    continue
                raise
        raise RuntimeError("unreachable openai chat completion retry state")

    def _post_openai_chat_completion(self, kwargs: dict[str, Any]) -> dict[str, Any]:
        """Use direct HTTP for chat.completions so timeout is enforced consistently."""
        base_url = str(self.config.base_url or "https://api.openai.com/v1").rstrip("/")
        url = f"{base_url}/chat/completions"
        payload = dict(kwargs)
        payload.pop("timeout", None)
        data = json.dumps(payload).encode("utf-8")
        base_headers = {
            "Authorization": f"Bearer {self.config.api_key}",
            "Content-Type": "application/json",
        }
        extra = getattr(self.config, "extra_headers", {})
        if isinstance(extra, dict):
            base_headers.update(extra)
        request = urllib.request.Request(
            url,
            data=data,
            headers=base_headers,
            method="POST",
        )
        opener = (
            urllib.request.build_opener()
            if self.config.use_env_proxy
            else urllib.request.build_opener(urllib.request.ProxyHandler({}))
        )
        try:
            with opener.open(request, timeout=self.config.request_timeout_sec) as response:
                raw = response.read().decode("utf-8", errors="replace")
        except urllib.error.HTTPError as exc:
            body = exc.read().decode("utf-8", errors="replace")
            raise RuntimeError(f"HTTP {exc.code}: {body}") from exc
        try:
            return json.loads(raw)
        except json.JSONDecodeError as exc:
            raise RuntimeError(f"Non-JSON response from API ({type(exc).__name__}): {raw[:500]}") from exc

    def _generate_openai_responses(
        self,
        prompt: str,
        system_prompt: str | None,
        json_mode: bool = False,
    ) -> str:
        """Call streamed OpenAI Responses for text-only requests."""
        full_prompt = f"{system_prompt}\n\n{prompt}" if system_prompt else prompt
        return self._generate_openai_responses_content(
            [{"type": "input_text", "text": full_prompt}],
            json_mode=json_mode,
        )

    def _generate_openai_with_file(
        self,
        file_ref: str,
        prompt: str,
        system_prompt: str | None,
        json_mode: bool = False,
    ) -> str:
        """调用 OpenAI Responses API，把本地 PDF 内联为 input_file。"""
        return self._generate_openai_with_files([file_ref], prompt, system_prompt, json_mode=json_mode)

    @staticmethod
    def _openai_inline_pdf_content(file_ref: str) -> dict[str, str]:
        """Build an inline Responses input_file block without persisting Base64."""
        file_path = Path(file_ref)
        if not file_path.is_file():
            raise FileNotFoundError(f"Inline PDF file does not exist: {file_path}")
        if file_path.suffix.lower() != ".pdf":
            raise ValueError(f"Inline Responses file input requires a PDF: {file_path}")
        pdf_bytes = file_path.read_bytes()
        if not pdf_bytes:
            raise ValueError(f"Inline PDF file is empty: {file_path}")
        encoded = base64.b64encode(pdf_bytes).decode("ascii")
        return {
            "type": "input_file",
            "filename": file_path.name,
            "file_data": f"data:application/pdf;base64,{encoded}",
        }

    def _generate_openai_with_files(
        self,
        file_refs: list[str],
        prompt: str,
        system_prompt: str | None,
        json_mode: bool = False,
        strict_json_mode: bool = False,
    ) -> str:
        """Call streamed OpenAI Responses with inline PDF input_file blocks."""
        full_prompt = f"{system_prompt}\n\n{prompt}" if system_prompt else prompt
        content = [self._openai_inline_pdf_content(file_ref) for file_ref in file_refs if file_ref]
        content.append({"type": "input_text", "text": full_prompt})
        return self._generate_openai_responses_content(
            content, json_mode=json_mode, strict_json_mode=strict_json_mode
        )

    def _generate_openai_responses_content(
        self,
        content: list[dict[str, str]],
        json_mode: bool = False,
        strict_json_mode: bool = False,
    ) -> str:
        """Send prepared Responses content through the common streamed transport."""
        kwargs: dict[str, Any] = {
            "model": self.config.model,
            "input": [
                {
                    "role": "user",
                    "content": content,
                }
            ],
            "temperature": self.config.temperature,
            "max_output_tokens": self.config.max_tokens,
            "stream": True,
        }
        if self._should_use_json_mode(json_mode):
            kwargs["text"] = {"format": {"type": "json_object"}}
        last_error: Exception | None = None
        max_attempts = 5
        consecutive_connection_errors = 0
        for attempt in range(max_attempts):
            try:
                stream = self.client.responses.create(**kwargs)
                output_text, completed_response = self._consume_openai_response_stream(stream)
            except Exception as exc:
                last_error = exc
                if "text" in kwargs and _is_response_format_unsupported_error(exc):
                    if strict_json_mode:
                        raise RuntimeError("OpenAI Responses JSON mode is unsupported; strict JSON mode forbids fallback") from exc
                    consecutive_connection_errors = 0
                    self._json_mode_supported = False
                    print_event(
                        "JSON Mode disabled for openai responses after text.format error: "
                        f"{type(exc).__name__}: {exc}",
                        level="WARNING",
                        module="paper_extract_agent.llm",
                    )
                    kwargs.pop("text", None)
                    continue
                if _is_connection_transport_error(exc):
                    consecutive_connection_errors += 1
                else:
                    consecutive_connection_errors = 0
                if consecutive_connection_errors >= 2:
                    self._reset_openai_client()
                    consecutive_connection_errors = 0
                    print_event(
                        "OpenAI Responses client rebuilt after 2 consecutive connection errors",
                        level="WARNING",
                        module="paper_extract_agent.llm",
                    )
                if attempt < max_attempts - 1 and (
                    _is_transient_rate_limit_error(exc)
                    or _is_transient_server_error(exc)
                    or _is_upstream_stream_interrupted_error(exc)
                ):
                    if _is_cloudflare_524_error(exc):
                        # Cloudflare 524 asks for retry_after >= 120s; use a
                        # 10s-start doubling ladder capped at 60s so we don't
                        # hammer a still-timing-out origin, but don't wait the
                        # full 120s either: 10, 20, 40, 60, 60.
                        delay = min(60.0, 10.0 * (2 ** attempt))
                    elif _is_transient_rate_limit_error(exc):
                        delay = min(120.0, 30.0 * (2 ** attempt))
                    else:
                        delay = min(60.0, 5.0 * (2 ** attempt))
                    print_event(
                        f"OpenAI-compatible responses transient error; "
                        f"retry {attempt + 1}/{max_attempts - 1} after {delay:.1f}s: {type(exc).__name__}: {exc}",
                        level="WARNING",
                        module="paper_extract_agent.llm",
                    )
                    time.sleep(delay)
                    continue
                raise
            break
        else:
            raise RuntimeError("OpenAI responses retry exhausted") from last_error
        self._record_response_usage(completed_response, provider="openai", endpoint="responses", model=self.config.model)
        return output_text

    @staticmethod
    def _consume_openai_response_stream(stream: Any) -> tuple[str, Any | None]:
        """Collect Responses text deltas and retain the completed response for usage."""
        output_chunks: list[str] = []
        completed_response: Any | None = None
        for event in stream:
            event_type = getattr(event, "type", "")
            if event_type == "response.output_text.delta":
                delta = getattr(event, "delta", "")
                if delta:
                    output_chunks.append(str(delta))
            elif event_type == "response.completed":
                completed_response = getattr(event, "response", None)
            elif event_type in {"response.failed", "response.incomplete"}:
                response = getattr(event, "response", None)
                error = getattr(response, "error", None) or getattr(event, "error", None)
                raise RuntimeError(f"OpenAI Responses stream ended with {event_type}: {error or response or event}")
        return "".join(output_chunks), completed_response

    def _should_use_json_mode(self, requested: bool) -> bool:
        """仅当配置允许、调用点请求、且该 client 未判定不支持时启用 JSON Mode。"""
        return bool(self.config.use_json_mode and requested and self._json_mode_supported is not False)

    @classmethod
    def reset_usage(cls) -> None:
        """清空进程内累计 token usage，保证每次运行的 summary 口径独立。"""
        with cls._usage_lock:
            cls._usage_totals = _empty_usage_totals()

    @classmethod
    def usage_snapshot(cls) -> dict[str, Any]:
        """读取进程内累计 token usage 快照。"""
        with cls._usage_lock:
            snapshot = dict(cls._usage_totals)
            snapshot["records"] = list(cls._usage_totals.get("records", []))
            return snapshot

    @classmethod
    def _record_usage(cls, response: Any, provider: str, endpoint: str, model: str) -> None:
        """从 SDK 响应中尽量提取 token usage，并写入进程内累计器。"""
        parsed = cls._parse_usage(getattr(response, "usage", None) or getattr(response, "usage_metadata", None))
        with cls._usage_lock:
            cls._usage_totals["calls"] += 1
            cls._usage_totals["input_tokens"] += parsed["input_tokens"]
            cls._usage_totals["output_tokens"] += parsed["output_tokens"]
            cls._usage_totals["total_tokens"] += parsed["total_tokens"]
            cls._usage_totals["records"].append(
                {
                    "provider": provider,
                    "endpoint": endpoint,
                    "model": model,
                    **parsed,
                }
            )

    def _record_response_usage(self, response: Any, provider: str, endpoint: str, model: str) -> None:
        """同时写入兼容用全局 usage 和当前 run-local usage。"""
        usage = getattr(response, "usage", None) or getattr(response, "usage_metadata", None)
        parsed = self._parse_usage(usage)
        self.usage_tracker.record(parsed, provider=provider, endpoint=endpoint, model=model)
        self._record_usage(response, provider=provider, endpoint=endpoint, model=model)

    def _record_openai_dict_usage(self, response: dict[str, Any], provider: str, endpoint: str, model: str) -> None:
        """Record usage from direct OpenAI-compatible HTTP JSON response."""
        parsed = self._parse_usage(response.get("usage"))
        self.usage_tracker.record(parsed, provider=provider, endpoint=endpoint, model=model)
        with self._usage_lock:
            self._usage_totals["calls"] += 1
            self._usage_totals["input_tokens"] += parsed["input_tokens"]
            self._usage_totals["output_tokens"] += parsed["output_tokens"]
            self._usage_totals["total_tokens"] += parsed["total_tokens"]
            self._usage_totals["records"].append(
                {
                    "provider": provider,
                    "endpoint": endpoint,
                    "model": model,
                    **parsed,
                }
            )

    @staticmethod
    def _parse_usage(usage: Any) -> dict[str, int | bool]:
        """兼容 OpenAI Chat/Responses 与 Gemini usage_metadata 的常见字段名。"""
        if usage is None:
            return {
                "input_tokens": 0,
                "output_tokens": 0,
                "total_tokens": 0,
                "usage_available": False,
            }
        input_tokens = _usage_int(usage, "prompt_tokens", "input_tokens", "prompt_token_count")
        output_tokens = _usage_int(usage, "completion_tokens", "output_tokens", "candidates_token_count")
        total_tokens = _usage_int(usage, "total_tokens", "total_token_count")
        if total_tokens == 0:
            total_tokens = input_tokens + output_tokens
        return {
            "input_tokens": input_tokens,
            "output_tokens": output_tokens,
            "total_tokens": total_tokens,
            "usage_available": input_tokens > 0 or output_tokens > 0 or total_tokens > 0,
        }


def _usage_int(usage: Any, *names: str) -> int:
    """从对象或 dict usage 中安全读取整数 token 字段。"""
    for name in names:
        value = usage.get(name) if isinstance(usage, dict) else getattr(usage, name, None)
        if isinstance(value, bool):
            continue
        if isinstance(value, (int, float)):
            return int(value)
    return 0


def _is_response_format_unsupported_error(exc: Exception) -> bool:
    """判断异常是否明确表示 response_format/JSON Mode 参数不被当前端点支持。"""
    message = str(exc).lower()
    if "response_format" not in message and "text.format" not in message and "text" not in message:
        return False
    unsupported_markers = (
        "not supported",
        "unsupported",
        "unknown parameter",
        "unrecognized",
        "unexpected",
        "invalid parameter",
    )
    return any(marker in message for marker in unsupported_markers)


def _is_cloudflare_524_error(exc: Exception) -> bool:
    """识别 Cloudflare 524 origin_response_timeout。

    apinebula 等代理在源站 120 秒未返回完整响应时返回 524,响应体明确
    建议等待至少 120 秒再重试。这里用状态码 + 文本标记双重识别,避免
    依赖具体异常类型(OpenAI SDK 把 524 包成 InternalServerError)。
    """
    # Direct HTTP status code check (when available on the exception object).
    status = getattr(exc, "status_code", None)
    if status is not None and int(status) == 524:
        return True
    message = str(exc).lower()
    if "524" in message and ("cloudflare" in message or "origin_response_timeout" in message or "a timeout occurred" in message):
        return True
    # Cloudflare 524 body also carries 'error_code: 524'.
    if "error_code: 524" in message or "error_code': 524" in message:
        return True
    return False


def _is_upstream_stream_interrupted_error(exc: Exception) -> bool:
    """识别 OpenAI Responses 的 ``response.failed`` 上游中断（可重试）。

    流式 Responses 在源站中途断流时会发 ``response.failed`` 事件，错误体形如
    ``ResponseError(code='upstream_stream_interrupted', message='Upstream response
    was interrupted. Please retry the request.', type='upstream_error')``。
    ``_consume_openai_response_stream`` 把它包成 RuntimeError 抛出；这条错误明确
    建议重试，属于临时故障，应进入退避重试而不是直接失败。
    """
    message = str(exc).lower()
    markers = (
        "upstream_stream_interrupted",
        "upstream response was interrupted",
        "upstream_error",
        "please retry the request",
        "response.failed",
        "response.incomplete",
        # Some OpenAI-compatible gateways localize the SDK's generic
        # mid-stream APIError instead of exposing an English transport code.
        "网络出现异常",
    )
    return any(marker in message for marker in markers)


def _is_transient_rate_limit_error(exc: Exception) -> bool:
    """识别可退避重试的临时限流/过载错误。"""
    # Check HTTP status code directly first.
    import urllib.error
    if isinstance(exc, urllib.error.HTTPError) and exc.code == 429:
        return True
    # Fallback: message substring matching.
    message = str(exc).lower()
    markers = (
        "code: 429",
        "http 429",
        "rate limit",
        "ratelimit",
        "too many requests",
        "toomanyrequests",
        "serveroverloaded",
        "overload",
        "temporarily unable",
    )
    return any(marker in message for marker in markers)


def _is_connection_transport_error(exc: Exception) -> bool:
    """Return whether a failure indicates a broken connection or stream."""
    import socket as _socket
    import ssl as _ssl
    import urllib.error as _urllib_error

    if isinstance(exc, _urllib_error.HTTPError):
        return False
    status = getattr(exc, "status_code", None)
    if status is not None:
        try:
            if int(status) >= 100:
                return False
        except (TypeError, ValueError):
            pass

    connection_types = (
        ConnectionResetError,
        ConnectionAbortedError,
        ConnectionRefusedError,
        BrokenPipeError,
        TimeoutError,
        _socket.timeout,
        _ssl.SSLEOFError,
        _ssl.SSLError,
    )
    if isinstance(exc, connection_types):
        return True

    if isinstance(exc, _urllib_error.URLError):
        reason = getattr(exc, "reason", None)
        if isinstance(reason, connection_types):
            return True

    message = str(exc).lower()
    http_markers = (
        "http 429",
        "http 500",
        "http 502",
        "http 503",
        "http 504",
        "http 524",
        "status: 429",
        "status: 500",
        "status: 502",
        "status: 503",
        "status: 504",
        "status: 524",
        "error code: 429",
        "error code: 500",
        "error code: 502",
        "error code: 503",
        "error code: 504",
        "error code: 524",
        "error_code': 524",
        'error_code": 524',
    )
    if any(marker in message for marker in http_markers):
        return False

    connection_markers = (
        "apiconnectionerror",
        "connection error",
        "connection reset",
        "connection aborted",
        "connection refused",
        "server disconnected",
        "peer closed connection",
        "incomplete read",
        "incomplete chunked read",
        "broken pipe",
        "unexpected_eof_while_reading",
        "eof occurred",
        "ssl",
        "remoteprotocolerror",
        "connecterror",
    )
    return any(marker in message for marker in connection_markers)


def _is_transient_server_error(exc: Exception) -> bool:
    """识别可退避重试的临时服务端错误（500/502/503/504/连接/超时）。"""
    # Check exception types first (precise), then fall back to message inspection.
    if isinstance(exc, (ConnectionResetError, ConnectionAbortedError, BrokenPipeError, ConnectionRefusedError)):
        return True
    # SSL EOF / handshake failures are transient network issues.
    # urllib wraps SSL errors inside URLError.reason, so check both.
    import ssl as _ssl
    if isinstance(exc, (_ssl.SSLEOFError, _ssl.SSLError)):
        return True
    import urllib.error as _urllib_error
    if isinstance(exc, _urllib_error.URLError):
        reason = getattr(exc, "reason", None)
        if isinstance(reason, (_ssl.SSLEOFError, _ssl.SSLError)):
            return True
    if isinstance(exc, (TimeoutError,)):
        return True
    import socket as _socket
    if isinstance(exc, _socket.timeout):
        return True
    # For HTTP errors, check the status code directly.
    import urllib.error
    if isinstance(exc, urllib.error.HTTPError):
        return exc.code in {500, 502, 503, 504, 524, 429}
    # Fallback: message substring matching (broader, catches wrapped errors).
    message = str(exc).lower()
    markers = (
        "http 500",
        "http 502",
        "http 503",
        "http 504",
        "http 524",
        "status: 500",
        "status: 502",
        "status: 503",
        "status: 504",
        "status: 524",
        "code: 429",
        "rate limit",
        "ratelimit",
        "too many requests",
        "serveroverloaded",
        "internal server error",
        "bad gateway",
        "service unavailable",
        "gateway timeout",
        "a timeout occurred",
        "connection reset",
        "connection aborted",
        "connection error",
        "server disconnected",
        "timed out",
        "broken pipe",
        "reset by peer",
        "incomplete read",
        "incomplete chunked read",
        "peer closed connection",
        "eof occurred",
        "ssl",
        # OpenAI Responses response.failed upstream interruption (retryable).
        "upstream_stream_interrupted",
        "upstream response was interrupted",
        "upstream_error",
        "please retry the request",
        "response.failed",
        "response.incomplete",
    )
    return any(marker in message for marker in markers)
