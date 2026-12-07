"""Compliant ModelGateway, ModelTransport seam, Bailian adapter, and JSONL audit ledger."""

from __future__ import annotations

import json
import re
import threading
import time
from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal, Protocol
from urllib.parse import urlparse

from openai import (
    APIConnectionError,
    APIStatusError,
    APITimeoutError,
    DefaultHttpxClient,
    InternalServerError,
    OpenAI,
    RateLimitError,
)
from pydantic import BaseModel, ConfigDict

from tianchi_table_recognition.config import AppConfig
from tianchi_table_recognition.io_utils import append_json_line, atomic_write_text
from tianchi_table_recognition.models import ExtractionStrategy, ModelRole
from tianchi_table_recognition.run_store import call_counter_path

ALLOWED_BAILIAN_HOSTS: frozenset[str] = frozenset(
    {
        "dashscope.aliyuncs.com",
        "dashscope-intl.aliyuncs.com",
        "dashscope-us.aliyuncs.com",
    }
)

_QWEN_MODEL_PATTERN = re.compile(r"^qwen[a-z0-9._-]*$", re.IGNORECASE)
OCR_TASK = "advanced_recognition"


BudgetReason = Literal["max_calls", "max_cost_cny"]


class ComplianceError(ValueError):
    """Raised when an endpoint or model violates Alibaba Cloud Bailian / Qwen guardrails."""


class BudgetExceededError(RuntimeError):
    """Raised when a Run hits its configured --max-calls or --max-cost-cny ceiling."""

    def __init__(
        self,
        *,
        reason: BudgetReason,
        calls_used: int,
        max_calls: int | None,
        cost_cny_used: float,
        max_cost_cny: float | None,
    ) -> None:
        self.reason = reason
        self.calls_used = calls_used
        self.max_calls = max_calls
        self.cost_cny_used = cost_cny_used
        self.max_cost_cny = max_cost_cny
        if reason == "max_calls":
            msg = f"Run budget exceeded: max_calls={max_calls} reached (calls_used={calls_used})."
        else:
            msg = (
                f"Run budget exceeded: max_cost_cny={max_cost_cny} reached "
                f"(cost_cny_used={cost_cny_used:.6f})."
            )
        super().__init__(msg)


class TransientTransportError(RuntimeError):
    """Retryable transport error raised on transient rate limits or network failures."""

    def __init__(self, message: str, *, status_code: int | None = None) -> None:
        super().__init__(message)
        self.status_code = status_code


def is_transient_error(exc: BaseException) -> bool:
    """Return True if exc represents a retryable transient network/rate-limit failure."""
    if isinstance(exc, (ComplianceError, BudgetExceededError)):
        return False
    if isinstance(
        exc,
        (
            TransientTransportError,
            TimeoutError,
            ConnectionError,
            RateLimitError,
            APITimeoutError,
            APIConnectionError,
            InternalServerError,
        ),
    ):
        return True
    if isinstance(exc, APIStatusError):
        code = exc.status_code
        return code in {408, 409, 429} or code >= 500
    status_code = getattr(exc, "status_code", None)
    if isinstance(status_code, int) and not isinstance(status_code, bool):
        return status_code in {408, 409, 429} or status_code >= 500
    return bool(getattr(exc, "is_transient", False) is True)


class EncodedImage(BaseModel):
    """Filename-stripped, base64-encoded image payload for multimodal requests."""

    model_config = ConfigDict(frozen=True)

    mime_type: str
    data_base64: str
    width: int
    height: int


class TransportRequest(BaseModel):
    """Outbound model request crossing the ModelTransport seam."""

    model_config = ConfigDict(frozen=True)

    model_role: ModelRole
    model_id: str
    system_prompt: str
    user_prompt: str
    images: tuple[EncodedImage, ...] = ()
    stage: str
    document_key: str | None = None
    question_id: str | None = None
    temperature: float = 0.0
    max_tokens: int = 4096


class TransportResponse(BaseModel):
    """Normalized model response returned by ModelTransport."""

    model_config = ConfigDict(frozen=True)

    content: str
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    error: str | None = None  # A completed request can be billable even when unusable.


class ModelTransport(Protocol):
    """Single external seam below ModelGateway for production Bailian client or test fake."""

    def send(self, request: TransportRequest) -> TransportResponse:
        """Execute a single model completion call."""
        ...


def validate_bailian_url(base_url: str) -> str:
    """Validate that base_url points exclusively to an official HTTPS Bailian host."""
    parsed = urlparse(base_url.strip())
    if parsed.scheme != "https":
        raise ComplianceError(
            f"Non-compliant Bailian endpoint scheme {parsed.scheme!r}; HTTPS is required."
        )
    if parsed.username is not None or parsed.password is not None:
        raise ComplianceError("Bailian endpoint URL must not embed user credentials.")
    hostname = (parsed.hostname or "").lower()
    if hostname not in ALLOWED_BAILIAN_HOSTS:
        raise ComplianceError(
            f"Non-compliant Bailian endpoint host {hostname!r}; "
            f"allowed hosts: {sorted(ALLOWED_BAILIAN_HOSTS)}."
        )
    return hostname


def validate_compliant_qwen_model(model_id: str) -> str:
    """Validate that model_id matches the compliant qwen* allowlist."""
    candidate = model_id.strip()
    if not candidate or not _QWEN_MODEL_PATTERN.fullmatch(candidate):
        raise ComplianceError(
            f"Non-compliant model_id {model_id!r}; only Alibaba Cloud qwen* models are allowed."
        )
    return candidate


class BailianOpenAITransport:
    """Production ModelTransport backed by Alibaba Cloud Bailian OpenAI-compatible API."""

    def __init__(self, base_url: str, api_key: str | None) -> None:
        validate_bailian_url(base_url)
        self._base_url = base_url
        self._ocr_url = (
            urlparse(base_url)
            ._replace(
                path="/api/v1/services/aigc/multimodal-generation/generation",
                params="",
                query="",
                fragment="",
            )
            .geturl()
        )
        self._api_key = api_key
        self._client: OpenAI | None = None
        self._client_lock = threading.Lock()

    def _get_client(self) -> OpenAI:
        with self._client_lock:
            if self._client is None:
                if not self._api_key:
                    raise ComplianceError(
                        "DASHSCOPE_API_KEY is required to invoke Alibaba Cloud Bailian."
                    )
                # Every retry must consume a gateway call slot and appear in the ledger.
                self._client = OpenAI(
                    api_key=self._api_key,
                    base_url=self._base_url,
                    max_retries=0,
                    http_client=DefaultHttpxClient(follow_redirects=False),
                )
            return self._client

    def send(self, request: TransportRequest) -> TransportResponse:
        """Dispatch the OCR role to DashScope and other roles to compatible chat."""
        client = self._get_client()
        if request.model_role == ModelRole.OCR:
            return self._recognize_text(client, request)
        if request.images:
            user_content: str | list[dict[str, Any]] = [
                {
                    "type": "image_url",
                    "image_url": {"url": f"data:{img.mime_type};base64,{img.data_base64}"},
                }
                for img in request.images
            ] + [{"type": "text", "text": request.user_prompt}]
        else:
            user_content = request.user_prompt

        messages: list[Any] = [
            {"role": "system", "content": request.system_prompt},
            {"role": "user", "content": user_content},
        ]
        completion = client.chat.completions.create(
            model=request.model_id,
            messages=messages,
            temperature=request.temperature,
            max_tokens=request.max_tokens,
        )
        message = completion.choices[0].message
        content = message.content or ""
        usage = completion.usage
        prompt_tokens = int(usage.prompt_tokens) if usage and usage.prompt_tokens else 0
        completion_tokens = int(usage.completion_tokens) if usage and usage.completion_tokens else 0
        total_tokens = (
            int(usage.total_tokens)
            if usage and usage.total_tokens
            else prompt_tokens + completion_tokens
        )
        return TransportResponse(
            content=content,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            total_tokens=total_tokens,
        )

    def _recognize_text(self, client: OpenAI, request: TransportRequest) -> TransportResponse:
        (image,) = request.images
        content = [
            {
                "image": f"data:{image.mime_type};base64,{image.data_base64}",
                "enable_rotate": False,
            }
        ]
        response = client.post(
            self._ocr_url,
            cast_to=dict[str, Any],
            body={
                "model": request.model_id,
                "input": {"messages": [{"role": "user", "content": content}]},
                "parameters": {
                    "ocr_options": {"task": OCR_TASK},
                    "max_tokens": request.max_tokens,
                },
            },
        )
        error = None
        result = None
        try:
            choice = response["output"]["choices"][0]
            for part in choice["message"]["content"]:
                if isinstance(part, dict) and "ocr_result" in part:
                    result = part["ocr_result"]
                    break
            if choice.get("finish_reason") == "length":
                error = "DashScope OCR result exceeded its output token limit"
        except (KeyError, IndexError, TypeError):
            error = "Invalid DashScope OCR response"
        if error is None and result is None:
            error = "DashScope response is missing ocr_result"
        usage = response.get("usage", {})
        prompt_tokens = usage.get("input_tokens", 0)
        completion_tokens = usage.get("output_tokens", 0)
        return TransportResponse(
            content=json.dumps(result, ensure_ascii=False),
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            total_tokens=usage.get("total_tokens", prompt_tokens + completion_tokens),
            error=error,
        )


class ModelGateway:
    """Single compliance gatekeeper and Run-isolated audit logger for all model calls."""

    def __init__(
        self,
        config: AppConfig,
        transport: ModelTransport,
        run_id: str,
        ledger_path: Path,
        *,
        max_concurrency: int | None = None,
        max_retries: int | None = None,
        retry_base_delay_seconds: float | None = None,
        retry_max_delay_seconds: float | None = None,
        max_cost_cny: float | None = None,
        max_calls: int | None = None,
        initial_calls_used: int = 0,
        initial_cost_cny_used: float = 0.0,
        sleep_fn: Callable[[float], None] = time.sleep,
    ) -> None:
        self._config = config
        self._transport = transport
        self._run_id = run_id
        self._ledger_path = ledger_path
        self._endpoint_host = validate_bailian_url(config.bailian_base_url)
        for model_id in config.model_roles.values():
            validate_compliant_qwen_model(model_id)

        resolved_concurrency = (
            config.max_concurrency if max_concurrency is None else max_concurrency
        )
        resolved_retries = config.max_retries if max_retries is None else max_retries
        resolved_base_delay = (
            config.retry_base_delay_seconds
            if retry_base_delay_seconds is None
            else retry_base_delay_seconds
        )
        resolved_max_delay = (
            config.retry_max_delay_seconds
            if retry_max_delay_seconds is None
            else retry_max_delay_seconds
        )
        resolved_max_cost = config.max_cost_cny if max_cost_cny is None else max_cost_cny
        resolved_max_calls = config.max_calls if max_calls is None else max_calls

        if resolved_concurrency < 1:
            raise ValueError(f"max_concurrency must be >= 1, got {resolved_concurrency}")
        if resolved_retries < 0:
            raise ValueError(f"max_retries must be >= 0, got {resolved_retries}")
        if resolved_base_delay < 0.0 or resolved_max_delay < 0.0:
            raise ValueError("retry delays must be >= 0.0")
        if resolved_max_calls is not None and resolved_max_calls < 0:
            raise ValueError(f"max_calls must be >= 0, got {resolved_max_calls}")
        if resolved_max_cost is not None and resolved_max_cost < 0.0:
            raise ValueError(f"max_cost_cny must be >= 0.0, got {resolved_max_cost}")
        if initial_calls_used < 0:
            raise ValueError(f"initial_calls_used must be >= 0, got {initial_calls_used}")
        if initial_cost_cny_used < 0.0:
            raise ValueError(
                f"initial_cost_cny_used must be >= 0.0, got {initial_cost_cny_used}"
            )

        self._max_concurrency = resolved_concurrency
        self._max_retries = resolved_retries
        self._retry_base_delay_seconds = resolved_base_delay
        self._retry_max_delay_seconds = resolved_max_delay
        self._max_cost_cny = resolved_max_cost
        self._max_calls = resolved_max_calls
        self._sleep = sleep_fn
        self._semaphore = threading.BoundedSemaphore(self._max_concurrency)
        self._state_lock = threading.Lock()
        self._budget_condition = threading.Condition(self._state_lock)
        self._inflight = 0
        self._optional_inflight = False
        self._calls_used = initial_calls_used
        self._cost_cny_used = round(initial_cost_cny_used, 8)
        self._budget_exceeded: BudgetExceededError | None = None
        self._ledger_path.parent.mkdir(parents=True, exist_ok=True)

    @property
    def extraction_strategy(self) -> ExtractionStrategy:
        """Configured Stage 1 strategy for callers of extract_document."""
        return self._config.extraction_strategy

    @property
    def run_id(self) -> str:
        """Identifier of the active Run."""
        return self._run_id

    @property
    def ledger_path(self) -> Path:
        """Path to the Run-isolated JSONL audit ledger."""
        return self._ledger_path

    @property
    def calls_used(self) -> int:
        """Total model transport calls initiated so far in this Run."""
        with self._state_lock:
            return self._calls_used

    @property
    def cost_cny_used(self) -> float:
        """Cumulative estimated CNY cost of completed calls in this Run."""
        with self._state_lock:
            return self._cost_cny_used

    @property
    def is_budget_exceeded(self) -> bool:
        """Return True if the Run budget circuit breaker has tripped."""
        with self._state_lock:
            return self._budget_exceeded is not None

    @property
    def budget_exceeded_error(self) -> BudgetExceededError | None:
        """Return the tripped BudgetExceededError if budget was exceeded, else None."""
        with self._state_lock:
            return self._budget_exceeded

    def _check_budget_locked(self, *, optional: bool = False) -> BudgetExceededError | None:
        if self._budget_exceeded is not None:
            return self._budget_exceeded
        reason: BudgetReason
        if self._max_calls is not None and self._calls_used >= self._max_calls:
            reason = "max_calls"
        elif self._max_cost_cny is not None and self._cost_cny_used >= self._max_cost_cny:
            reason = "max_cost_cny"
        else:
            return None
        error = BudgetExceededError(
            reason=reason,
            calls_used=self._calls_used,
            max_calls=self._max_calls,
            cost_cny_used=self._cost_cny_used,
            max_cost_cny=self._max_cost_cny,
        )
        # Skip discretionary work without halting questions that can finish locally.
        if not optional:
            self._budget_exceeded = error
        return error

    def check_budget(self) -> None:
        """Raise BudgetExceededError if the Run has reached its call or cost ceiling."""
        with self._state_lock:
            err = self._check_budget_locked()
            if err is not None:
                raise err

    def _fit_optional_request(
        self, request: TransportRequest, remaining: float
    ) -> TransportRequest:
        # Bound text input by UTF-8 bytes plus framing, and image input conservatively
        # by pixels. Cap the completion before dispatch using the same rates as the ledger.
        input_bound = 64 + len(request.system_prompt.encode()) + len(request.user_prompt.encode())
        input_bound += sum(64 + image.width * image.height for image in request.images)
        rates = self._config.pricing_for_model(request.model_id)
        output_budget = remaining * 1000 - input_bound * rates.input
        max_tokens = request.max_tokens
        if rates.output and output_budget < max_tokens * rates.output:
            max_tokens = int(output_budget / rates.output)
        if output_budget < 0 or max_tokens < 1:
            raise BudgetExceededError(
                reason="max_cost_cny",
                calls_used=self._calls_used,
                max_calls=self._max_calls,
                cost_cny_used=self._cost_cny_used,
                max_cost_cny=self._max_cost_cny,
            )
        return request.model_copy(update={"max_tokens": max_tokens})

    @contextmanager
    def _call_slot(self, request: TransportRequest, optional: bool) -> Iterator[TransportRequest]:
        with self._budget_condition:
            # A cost-capped ballot needs settled spend. Required calls can still run together.
            if self._max_cost_cny is not None:
                if optional:
                    self._budget_condition.wait_for(lambda: self._inflight == 0)
                else:
                    self._budget_condition.wait_for(lambda: not self._optional_inflight)
            err = self._check_budget_locked(optional=optional)
            if err is not None:
                raise err
            if optional and self._max_cost_cny is not None:
                request = self._fit_optional_request(
                    request, self._max_cost_cny - self._cost_cny_used
                )
            # Reserve before dispatch so a killed transport cannot free a budget slot.
            next_call = self._calls_used + 1
            atomic_write_text(call_counter_path(self._ledger_path), str(next_call))
            self._calls_used = next_call
            if optional and self._max_cost_cny is not None:
                self._optional_inflight = True
            self._inflight += 1
        try:
            yield request
        finally:
            with self._budget_condition:
                self._inflight -= 1
                if optional:
                    self._optional_inflight = False
                self._budget_condition.notify_all()

    def model_for_role(self, model_role: ModelRole) -> str:
        """Resolve and compliance-validate the model ID for a logical Model Role."""
        return validate_compliant_qwen_model(self._config.model_for_role(model_role))

    def invoke(
        self,
        *,
        model_role: ModelRole,
        system_prompt: str,
        user_prompt: str,
        stage: str,
        images: Sequence[EncodedImage] = (),
        document_key: str | None = None,
        question_id: str | None = None,
        temperature: float = 0.0,
        max_tokens: int = 4096,
        optional: bool = False,
    ) -> TransportResponse:
        """Validate compliance guardrails, execute via ModelTransport, and record audit ledger."""
        validate_bailian_url(self._config.bailian_base_url)
        model_id = self.model_for_role(model_role)

        request = TransportRequest(
            model_role=model_role,
            model_id=model_id,
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            images=tuple(images),
            stage=stage,
            document_key=document_key,
            question_id=question_id,
            temperature=temperature,
            max_tokens=max_tokens,
        )

        # Optional ballots already have independent samples; each consumes at most one call.
        retries = 0 if optional else self._max_retries
        for attempt in range(1, retries + 2):
            try:
                with self._semaphore, self._call_slot(request, optional) as admitted:
                    return self._send(admitted, attempt)
            except Exception as exc:
                if not is_transient_error(exc) or attempt > retries:
                    raise
                self.check_budget()
                delay = min(
                    self._retry_base_delay_seconds * (2 ** (attempt - 1)),
                    self._retry_max_delay_seconds,
                )
                self._sleep(delay)

        raise AssertionError("Unreachable retry loop exit")

    def _send(self, request: TransportRequest, attempt: int) -> TransportResponse:
        started = time.perf_counter()
        try:
            response = self._transport.send(request)
        except (KeyboardInterrupt, Exception) as exc:
            self._append_ledger_entry(
                request=request,
                response=None,
                latency_ms=round((time.perf_counter() - started) * 1000, 2),
                status="error",
                error=str(exc) or type(exc).__name__,
                attempt=attempt,
            )
            raise
        elapsed_ms = round((time.perf_counter() - started) * 1000, 2)
        cost_cny = self._estimate_cost_cny(
            request.model_id,
            response.prompt_tokens,
            response.completion_tokens,
        )
        with self._state_lock:
            self._cost_cny_used = round(self._cost_cny_used + cost_cny, 8)
        self._append_ledger_entry(
            request=request,
            response=response,
            latency_ms=elapsed_ms,
            status="error" if response.error else "ok",
            error=response.error,
            attempt=attempt,
        )
        if response.error:
            raise ValueError(response.error)
        return response

    def _estimate_cost_cny(
        self, model_id: str, prompt_tokens: int, completion_tokens: int
    ) -> float:
        rate = self._config.pricing_for_model(model_id)
        cost = (prompt_tokens / 1000.0) * rate.input + (completion_tokens / 1000.0) * rate.output
        return round(cost, 8)

    def _append_ledger_entry(
        self,
        *,
        request: TransportRequest,
        response: TransportResponse | None,
        latency_ms: float,
        status: str,
        error: str | None,
        attempt: int = 1,
    ) -> None:
        prompt_tokens = response.prompt_tokens if response else 0
        completion_tokens = response.completion_tokens if response else 0
        total_tokens = response.total_tokens if response else 0
        record = {
            "timestamp": datetime.now(UTC).isoformat(),
            "run_id": self._run_id,
            "model_role": request.model_role.value,
            "model_id": request.model_id,
            "endpoint_host": self._endpoint_host,
            "stage": request.stage,
            "document_key": request.document_key,
            "question_id": request.question_id,
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "total_tokens": total_tokens,
            "estimated_cost_cny": self._estimate_cost_cny(
                request.model_id, prompt_tokens, completion_tokens
            ),
            "latency_ms": latency_ms,
            "status": status,
            "error": error,
            "attempt": attempt,
        }
        with self._state_lock:
            append_json_line(self._ledger_path, json.dumps(record, ensure_ascii=False))
