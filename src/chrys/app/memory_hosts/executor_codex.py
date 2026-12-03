# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.

"""Dispatch Codex's structured proposals to the host's batch-bound, source-verifying tools."""

from __future__ import annotations

import asyncio
import json
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any, ClassVar

from chrys.app.memory_hosts import codex_exec
from chrys.app.memory_hosts.executor_icode import (
    BatchExecutor,
    ExtractionGuard,
    ExtractionStopped,
    RawUsage,
    _settle,
    settled_tool_call,
)
from chrys.app.memory_hosts.extraction_tasks import OperationOwner
from chrys.foundation.util.once_close import finish_close
from chrys.kernel import Content, FunctionTool, invoke_standalone_function
from chrys.service.memory.extraction import ExtractionBatch, ExtractionError, ExtractionResult


@dataclass(frozen=True)
class CodexProfile:
    """Local planning budgets; no provider credentials or iCode model client."""

    provider: ClassVar[str] = "codex"
    wire: ClassVar[str] = "codex_exec"
    api_style: ClassVar[str] = "codex_exec"
    max_context_tokens: ClassVar[int] = 128_000
    max_output_tokens: int = 16_384
    model_id: str = "gpt-6.1-sol"

    def __post_init__(self) -> None:
        if self.max_output_tokens <= 0:
            raise ExtractionError("memory_invalid_input", "The output cap must be positive.")
        if "codex:" + self.model_id not in codex_exec.SELECTORS:
            raise ExtractionError("memory_invalid_input", "This Codex model is not supported for extraction.")

    @classmethod
    def from_selector(cls, selector: str | None) -> CodexProfile | None:
        model = codex_exec.SELECTORS.get(selector or "")
        return cls(model_id=model) if model is not None else None

    @property
    def id(self) -> str:
        return "codex:" + self.model_id

    @property
    def name(self) -> str:
        return self.id


class CodexExecutor(BatchExecutor[CodexProfile]):
    async def run(self, batch: ExtractionBatch) -> ExtractionResult:
        owner = OperationOwner()
        guard = ExtractionGuard(
            owner,
            self.max_turns,
            None,
            tool_names=self.material_profile.tool_names,
            allow_input_rejections=self.material_profile.allow_input_rejections,
        )
        tools, prepare = self.batch_tools(batch, owner, guard)
        return await run_codex(
            self.profile,
            guard,
            tools,
            prepare,
            instructions=self.material_profile.instructions,
            timeout_seconds=self.timeout_seconds,
        )


async def _dispatch(
    calls: list[tuple[str, str]], tools: dict[str, FunctionTool], guard: ExtractionGuard
) -> list[dict[str, Any]]:
    guard.current_calls.clear()
    start = len(guard.accepted)
    for identity, (name, args) in enumerate(calls, start):
        call_id = str(identity)
        content = Content.from_function_call(call_id, name, arguments=args)
        guard.current_calls[call_id] = (identity, content)
        guard.accepted.append((identity, content))
    results = []
    for identity, (name, _) in enumerate(calls, start):
        _, content = guard.current_calls[str(identity)]
        answered = await invoke_standalone_function(content, tools[name])
        record = settled_tool_call(guard, identity, name, answered, guard.records.get(identity))
        if record is None or record.name != name:
            raise codex_exec.CodexError("unrecorded_tool_call")
        guard.records[identity] = record
        if record.outcome == "failure":
            guard.termination, guard.stop_reason = "failed", "tool_failure"
            raise ExtractionStopped("failed")
        results.append({"name": name, "result": answered.result})
    return results


async def run_codex(
    profile: CodexProfile,
    guard: ExtractionGuard,
    tools: list[FunctionTool],
    prepare: Callable[[], Awaitable[str]],
    *,
    instructions: str,
    timeout_seconds: float,
    allow_zero_calls: bool = False,
) -> ExtractionResult:
    owner = guard.owner
    usage = RawUsage()
    by_name = {tool.name: tool for tool in tools}
    timeout = asyncio.timeout(timeout_seconds)
    try:
        async with timeout:
            source = await prepare()
            prompt = (
                "Act as a memory curator. Only request operations in the supplied memory tool list. "
                "Return a JSON object with calls in execution order. Each call has a name and arguments encoded "
                "as a JSON object string. To finish, return an empty calls list. Never use built-in Codex tools. "
                "The next user message will contain the results of your requested tools.\n"
                + instructions
                + "\n"
                + json.dumps([tool.to_json_schema_spec() for tool in tools], ensure_ascii=False)
                + "\n"
                + source
            )
            with TemporaryDirectory(prefix="icode-memory-codex-") as directory:
                schema = Path(directory) / "response.json"
                (Path(directory) / "work").mkdir()
                schema.write_text(json.dumps(codex_exec.SCHEMA), encoding="utf-8")
                thread_id = None
                previous_usage = None
                for _ in range(guard.max_turns):
                    if owner.cancel_requested:
                        raise asyncio.CancelledError()
                    guard.requests += 1
                    round_ = codex_exec.Round(thread_id=thread_id)
                    try:
                        await codex_exec.run_round(profile.model_id, prompt, schema, round_)
                    finally:
                        turn_usage = round_.usage_since(previous_usage)
                        usage.observations.append(turn_usage or None)
                        guard.unsupported.update(round_.event_counts)
                    previous_usage = round_.cumulative_usage
                    calls = round_.calls(set(by_name))
                    output = turn_usage.get("output_token_count")
                    if output is None:
                        raise codex_exec.CodexError("missing_codex_output_usage")
                    if output > profile.max_output_tokens:
                        if any(guard.records[i].outcome == "rejection" for i, _ in guard.current_calls.values()):
                            raise codex_exec.CodexError("unanswered_rejection")
                        guard.termination, guard.stop_reason = "output_limited", "max_output_tokens"
                        break
                    if not calls:
                        guard.termination = "completed"
                        break
                    results = await _dispatch(calls, by_name, guard)
                    thread_id = round_.thread_id
                    prompt = json.dumps(results, ensure_ascii=False)
                else:
                    if any(guard.records[i].outcome == "rejection" for i, _ in guard.current_calls.values()):
                        raise codex_exec.CodexError("unanswered_rejection")
                    guard.termination, guard.stop_reason = "turn_limited", "max_turns"
    except ExtractionStopped:
        pass
    except asyncio.CancelledError:
        owner.cancel_requested = True
    except TimeoutError:
        guard.fail("timeout")
    except codex_exec.CodexError as error:
        guard.fail(str(error))
    except Exception:
        guard.fail("codex_execution_error")
    finally:
        try:
            await finish_close(asyncio.create_task(owner.drain()))
        except asyncio.CancelledError:
            owner.cancel_requested = True
    if timeout.expired() and guard.stop_reason != "timeout":
        guard.fail("timeout")
    return _settle(guard, usage, owner, (), allow_zero_calls=allow_zero_calls)
