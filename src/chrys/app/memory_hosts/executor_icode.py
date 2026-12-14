# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.

"""Run one background-maintenance proposal request through the native client.

Background maintenance never lets the model write memory: it asks for a JSON
proposal and the maintainer reviews and commits it under the scope locks.
This module owns only the wire call: profile validation, the kernel client with
its transient-retry recipe, the timeout and a bounded usage summary. It returns
the answer text verbatim; parsing and every storage decision belong to the
maintainer.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import logging
from collections.abc import Awaitable, Callable, Mapping
from dataclasses import dataclass, replace
from typing import Literal

from chrys.foundation.errors import ProviderResponseError
from chrys.foundation.util.once_close import OnceClose
from chrys.kernel import Agent, ChatContext, ChatMiddleware, ChatResponse, StallExhaustedAction, ToolLoopLayer
from chrys.kernel.client import OUTPUT_CAP_OPTION_ALIASES
from chrys.orchestration.invoker.attempts import WireRecipe
from chrys.service.agent_middleware.response_validation import ResponseValidationMiddleware
from chrys.service.llm.clients import create_client
from chrys.service.memory.extraction import ExtractionError
from chrys.service.profiles.models.options import (
    AUTO_INTERLEAVED_THINKING_OPTION,
    THINKING_BLOCK_BINDING_OPTION,
    effective_chat_options,
)
from chrys.service.profiles.models.schema import ModelProfile, uses_responses_wire_dialect
from chrys.service.session.persistence import model_profile_context_fingerprint

logger = logging.getLogger(__name__)

Wire = Literal["responses", "messages"]
_PREPARED_KEY = object()
_COMMON_OPTIONS = frozenset(
    {"temperature", "top_p", "metadata", "service_tier", "allow_multiple_tool_calls", *OUTPUT_CAP_OPTION_ALIASES}
)
_RESPONSES_OPTIONS = _COMMON_OPTIONS | {"reasoning", "store", "parallel_tool_calls", "prompt_cache_key"}
_MESSAGES_OPTIONS = _COMMON_OPTIONS | {
    "top_k",
    "thinking",
    "betas",
    "additional_beta_flags",
    THINKING_BLOCK_BINDING_OPTION,
    AUTO_INTERLEAVED_THINKING_OPTION,
    "output_config",
}
_USAGE_FIELDS = (
    "input_token_count",
    "output_token_count",
    "total_token_count",
    "reasoning_output_token_count",
    "cache_read_input_token_count",
    "cache_creation_input_token_count",
)


class ProposalError(Exception):
    """A maintenance proposal call that produced no usable answer."""

    def __init__(self, kind: str, message: str) -> None:
        super().__init__(message)
        self.kind = kind
        self.message = message


@dataclass(frozen=True, slots=True, init=False)
class PreparedProfile:
    """A run-local validated profile, constructed only by prepare_profile."""

    profile: ModelProfile
    wire: Wire

    def __init__(self, profile: ModelProfile, wire: Wire, *, _key: object) -> None:
        if _key is not _PREPARED_KEY:
            raise TypeError("Use prepare_profile to construct PreparedProfile.")
        object.__setattr__(self, "profile", profile)
        object.__setattr__(self, "wire", wire)


def model_route_fingerprint(profile: ModelProfile) -> str:
    """Bind a maintenance authorization to both the model identity and its transport choices."""
    identity = model_profile_context_fingerprint(profile)
    route = f"{identity}:{profile.bypass_proxy}:{profile.verify_ssl}"
    return hashlib.sha256(route.encode("ascii")).hexdigest()


def _validate_options(options: dict[str, object], allowed: frozenset[str], prefix: str = "") -> None:
    for key, value in options.items():
        path = prefix + key
        if key not in allowed:
            raise ExtractionError("memory_invalid_input", f"Maintenance profile option is not allowed: {path}.")
        if key == "output_config":
            if not isinstance(value, dict):
                raise ExtractionError("memory_invalid_input", f"Invalid maintenance profile option: {path}.")
            for nested in value:
                if nested != "effort":
                    raise ExtractionError(
                        "memory_invalid_input", f"Maintenance profile option is not allowed: {path}.{nested}."
                    )


def _validate_thinking(options: Mapping[str, object], cap: int, prefix: str = "") -> None:
    value = options.get("thinking")
    if isinstance(value, dict):
        if value.get("type") == "enabled" and "budget_tokens" not in value:
            raise ExtractionError("memory_invalid_input", f"{prefix}thinking.budget_tokens is required when enabled.")
        if "budget_tokens" in value:
            budget = value["budget_tokens"]
            if not isinstance(budget, int) or isinstance(budget, bool) or not 1024 <= budget < cap:
                raise ExtractionError(
                    "memory_invalid_input",
                    f"{prefix}thinking.budget_tokens must be at least 1024 and below the output cap.",
                )


def prepare_profile(profile: ModelProfile, max_output_tokens: int = 16_384) -> PreparedProfile:
    """Validate only user-supplied options, then normalize one run-local copy."""
    wire: Wire
    if profile.provider == "anthropic":
        wire = "messages"
    elif uses_responses_wire_dialect(profile):
        wire = "responses"
    else:
        raise ProposalError(
            "unsupported_extraction_protocol", "Maintenance requires a Responses or Anthropic Messages profile."
        )
    if max_output_tokens <= 0:
        raise ProposalError("memory_invalid_input", "max_output_tokens must be positive.")
    try:
        raw = json.loads(profile.chat_options) if profile.chat_options else {}
    except ValueError, TypeError:
        raise ProposalError("memory_invalid_input", "Invalid maintenance profile chat options.") from None
    if not isinstance(raw, dict):
        raise ProposalError("memory_invalid_input", "Invalid maintenance profile chat options.")
    extra = raw.get("extra_body", {})
    if not isinstance(extra, dict):
        raise ProposalError("memory_invalid_input", "Invalid maintenance profile extra_body.")
    cap = min(max_output_tokens, profile.max_output_tokens)
    allowed = _MESSAGES_OPTIONS if wire == "messages" else _RESPONSES_OPTIONS
    _validate_options({key: value for key, value in raw.items() if key != "extra_body"}, allowed)
    _validate_options(extra, allowed | ({"cache_control"} if wire == "messages" else set()), "extra_body.")
    copied = replace(profile, max_output_tokens=cap)
    options = dict(effective_chat_options(copied) or {})
    clean_extra = dict(options.get("extra_body") or {})
    _validate_thinking(options, cap)
    _validate_thinking(clean_extra, cap, "extra_body.")
    for key in OUTPUT_CAP_OPTION_ALIASES:
        options.pop(key, None)
        clean_extra.pop(key, None)
    options.update(max_tokens=cap, tool_choice="auto")
    if wire == "responses":
        options["store"] = False
        if "store" in clean_extra:
            clean_extra["store"] = False
    if clean_extra:
        options["extra_body"] = clean_extra
    else:
        options.pop("extra_body", None)
    normalized = replace(copied, chat_options=json.dumps(options, ensure_ascii=True))
    return PreparedProfile(normalized, wire, _key=_PREPARED_KEY)


class RawUsage(ChatMiddleware):
    """Keep each wire response's own usage fields, including failed responses."""

    def __init__(self) -> None:
        self.observations: list[Mapping[str, object] | None] = []

    async def process(self, context: ChatContext, call_next: Callable[[], Awaitable[None]]) -> None:
        try:
            await call_next()
        except ProviderResponseError as error:
            self.observations.append(error.usage_details)
            raise
        except asyncio.CancelledError:
            self.observations.append(None)
            raise
        except Exception:
            self.observations.append(None)
            raise
        if not isinstance(context.result, ChatResponse):
            self.observations.append(None)
        else:
            self.observations.append(context.result.usage_details)

    def totals(self) -> dict[str, int | float]:
        names = set(_USAGE_FIELDS)
        for observation in self.observations:
            if observation is not None:
                names.update(observation)
        totals: dict[str, int | float] = {}
        for name in sorted(names):
            values = [None if row is None else row.get(name) for row in self.observations]
            actual = [value for value in values if isinstance(value, int | float) and not isinstance(value, bool)]
            if actual:
                totals[name] = sum(actual)
        return totals


class RequestGuard(ChatMiddleware):
    """Revalidate just before each wire attempt, including retries."""

    def __init__(self, check: Callable[[], None]) -> None:
        self._check = check

    async def process(self, context: ChatContext, call_next: Callable[[], Awaitable[None]]) -> None:
        await asyncio.to_thread(self._check)
        await call_next()


def _wire_retry_policy() -> object:
    """The same bounded transient retry the extraction executor used."""

    async def _sleep(seconds: int) -> bool:
        await asyncio.sleep(seconds)
        return False

    async def _on_retry(
        _message: str,
        attempt: int,
        max_attempts: int,
        delay_seconds: int,
        exc: BaseException,
    ) -> None:
        logger.warning(
            "Memory maintenance transient retry %d/%d in %ds: error=%s",
            attempt,
            max_attempts,
            delay_seconds,
            type(exc).__name__,
        )

    return WireRecipe(
        max_retries=3,
        stall_timeout_seconds=120.0,
        stall_max_retries=2,
        stall_exhausted_action=StallExhaustedAction.RAISE,
        backoff_schedule=(3, 7, 15),
        interrupted=lambda: False,
        interruptible_sleep=_sleep,
        publish_retry=_on_retry,
        prepare_retry=None,
        hosted_commits_in_flight=None,
        answer_shown=lambda: False,
    ).build()


@dataclass(frozen=True, slots=True)
class ProposalAnswer:
    """The model's answer text and the wire usage actually observed."""

    text: str
    usage: Mapping[str, int | float]


async def run_proposal(
    profile: ModelProfile,
    prompt: str,
    *,
    instructions: str,
    timeout_seconds: float,
    before_send: Callable[[], None] | None = None,
) -> ProposalAnswer:
    """One bounded, tool-free request; every failure is a stable ``ProposalError``."""
    try:
        async with asyncio.timeout(timeout_seconds):
            return await _run_proposal(profile, prompt, instructions=instructions, before_send=before_send)
    except TimeoutError as error:
        raise ProposalError("timeout", "The maintenance model call exceeded its budget.") from error


async def _run_proposal(
    profile: ModelProfile,
    prompt: str,
    *,
    instructions: str,
    before_send: Callable[[], None] | None,
) -> ProposalAnswer:
    usage = RawUsage()
    try:
        # Only the guarded wire layer may resend a request.
        client = await create_client(replace(profile, http_max_retries=0))
    except asyncio.CancelledError:
        raise
    except Exception as error:
        logger.warning("Memory maintenance client build failed: %s", type(error).__name__)
        raise ProposalError("client_build_error", "The maintenance model client could not be built.") from error

    async def cleanup() -> None:
        async with asyncio.timeout(5):
            await client.aclose()

    close = OnceClose(cleanup)
    try:
        if not isinstance(client, ToolLoopLayer):
            raise ProposalError("memory_invalid_input", "Maintenance requires the factory tool-loop stack.")
        client.max_iterations = 1
        middleware: list[ChatMiddleware] = [ResponseValidationMiddleware(), usage]
        if before_send is not None:
            middleware.append(RequestGuard(before_send))
        agent = Agent(
            client,
            instructions=instructions,
            tools=[],
            context_providers=[],
            middleware=middleware,
        )
        try:
            response = await agent.run(
                prompt,
                stream=False,
                session=None,
                options=effective_chat_options(profile),
                client_kwargs={"wire_retry_policy": _wire_retry_policy()},
            )
        except asyncio.CancelledError, ProposalError:
            raise
        except Exception as error:
            logger.warning("Memory maintenance model call failed: %s", type(error).__name__)
            raise ProposalError("model_call_failed", "The maintenance model call failed.") from error
        text = response.text.strip()
        if not text:
            raise ProposalError("blank_response", "The maintenance model returned no proposals.")
        return ProposalAnswer(text, usage.totals())
    finally:
        try:
            await close()
        except asyncio.CancelledError:
            raise
        except Exception:
            logger.warning("Memory maintenance client close failed", exc_info=True)
