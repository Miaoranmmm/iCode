# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.

"""One isolated Codex CLI round. A proposal becomes visible only after a clean EOF and exit."""

from __future__ import annotations

import asyncio
import json
import os
import re
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from chrys.foundation.platform.process import spawn_managed_stdio_process
from chrys.foundation.platform.stdio_cleanup import close_stdio_tree, discard_stream
from chrys.foundation.util.once_close import finish_close

CODEX = "/Applications/ChatGPT.app/Contents/Resources/codex-cli/bin/codex"
# Model selectors the extraction entry points accept, mapped to the Codex CLI model id.
SELECTORS = {"codex:" + model: model for model in ("gpt-6.1-sol", "gpt-6.2-sol")}
_LINE_LIMIT = 1024 * 1024
_STREAM_LIMIT = 4 * _LINE_LIMIT
_DISABLED = (
    "shell_tool",
    "unified_exec",
    "shell_snapshot",
    "apps",
    "plugins",
    "hooks",
    "multi_agent",
    "browser_use",
    "browser_use_external",
    "computer_use",
    "image_generation",
    "view_image",
    "code_mode",
    "code_mode_host",
    "goals",
    "sleep_tool",
    "remote_plugin",
    "multi_agent_v2",
    "in_app_browser",
    "in_app_local_automation",
    "code_mode_prewarm",
    "skill_mcp_dependency_install",
)
_USAGE = {
    "input_tokens": "input_token_count",
    "cached_input_tokens": "cache_read_input_token_count",
    "output_tokens": "output_token_count",
    "reasoning_output_tokens": "reasoning_output_token_count",
    "total_tokens": "total_token_count",
}
# The adapter dispatches JSON arguments after the subprocess exits. No address or credentials for a writer
# cross the process boundary. An empty list is the equivalent of a final response with no function calls.
SCHEMA = {
    "type": "object",
    "properties": {
        "calls": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {"name": {"type": "string"}, "arguments": {"type": "string"}},
                "required": ["name", "arguments"],
                "additionalProperties": False,
            },
        }
    },
    "required": ["calls"],
    "additionalProperties": False,
}


class CodexError(ValueError):
    """A content-free failure kind safe to put in a report."""


def _object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    obj = dict(pairs)
    if len(pairs) != len(obj):
        raise CodexError("duplicate_codex_json_key")
    return obj


def _invalid_number(value: str) -> None:
    raise CodexError("invalid_codex_number")


def _decode(data: str | bytes) -> Any:
    return json.loads(data, object_pairs_hook=_object, parse_constant=_invalid_number)


def _type_label(value: object) -> str:
    return value if isinstance(value, str) and re.fullmatch(r"[A-Za-z][A-Za-z0-9_.-]{0,63}", value) else "unknown"


@dataclass
class Round:
    thread_id: str | None = None
    state: str = "new"
    message: str | None = None
    cumulative_usage: dict[str, int] = field(default_factory=dict)
    event_counts: Counter[str] = field(default_factory=Counter)
    pending: dict[str, str] = field(default_factory=dict)
    finished: set[str] = field(default_factory=set)

    def usage_since(self, previous: dict[str, int] | None) -> dict[str, int]:
        # On resume, turn.completed.usage contains cumulative counters for the entire Codex session.
        if previous is None:
            return self.cumulative_usage
        return {
            name: value - previous[name]
            for name, value in self.cumulative_usage.items()
            if name in previous and value >= previous[name]
        }

    def count_diagnostic_event(self, event: object = None) -> None:
        event_type = _type_label(event.get("type") if isinstance(event, dict) else None)
        description = f"state={self.state} type={event_type}"
        if event_type.startswith("item.") and isinstance(event, dict):
            item = event.get("item")
            description += " item.type=" + _type_label(item.get("type") if isinstance(item, dict) else None)
        self.event_counts[description] += 1

    def observe(self, event: dict[str, Any]) -> None:
        match (self.state, event.get("type")):
            case ("new", "thread.started") if isinstance(event.get("thread_id"), str) and event["thread_id"]:
                if self.thread_id is not None and self.thread_id != event["thread_id"]:
                    raise CodexError("codex_thread_mismatch")
                self.thread_id = event["thread_id"]
                self.state = "thread"
            case ("new" | "thread", "item.completed") if event["item"]["type"] == "error":
                return
            case ("thread", "turn.started"):
                self.state = "running"
            case ("running", "error"):
                self.count_diagnostic_event(event)
            case ("running", ("item.started" | "item.completed") as stage):
                item = event["item"]
                kind, key = item["type"], item["id"]
                if kind not in {"agent_message", "reasoning"}:
                    raise CodexError("unexpected_codex_item")
                if not isinstance(key, str) or not key or key in self.finished or self.message is not None:
                    raise CodexError("invalid_codex_item")
                if stage == "item.started":
                    if key in self.pending:
                        raise CodexError("duplicate_codex_item")
                    self.pending[key] = kind
                else:
                    if self.pending.pop(key, kind) != kind:
                        raise CodexError("invalid_codex_item")
                    self.finished.add(key)
                    if kind == "agent_message":
                        if not isinstance(item.get("text"), str) or item.get("phase") not in (None, "final_answer"):
                            raise CodexError("invalid_codex_answer")
                        self.message = item["text"]
            case ("running", "turn.completed") if not self.pending and self.message is not None:
                raw = event.get("usage") or {}
                for key, name in _USAGE.items():
                    if key in raw and raw[key] is not None:
                        if type(raw[key]) is not int or raw[key] < 0:
                            raise CodexError("invalid_codex_usage")
                        self.cumulative_usage[name] = raw[key]
                self.state = "complete"
            case _:
                raise CodexError("unexpected_codex_event")

    def calls(self, allowed: set[str]) -> list[tuple[str, str]]:
        if self.state != "complete" or self.message is None:
            raise CodexError("incomplete_codex_stream")
        envelope = _decode(self.message)
        if not isinstance(envelope, dict) or set(envelope) != {"calls"} or not isinstance(envelope["calls"], list):
            raise CodexError("invalid_codex_proposal")
        calls = []
        for call in envelope["calls"]:
            if not isinstance(call, dict) or set(call) != {"name", "arguments"} or call["name"] not in allowed:
                raise CodexError("unexpected_tool_call")
            raw = call["arguments"]
            if not isinstance(raw, str):
                raise CodexError("invalid_tool_arguments")
            try:
                _decode(raw)
            except CodexError:
                raise  # Ambiguous keys and non-finite numbers invalidate the whole proposal.
            except ValueError:
                pass  # The kernel diagnoses malformed argument JSON just as it does on the native wire.
            calls.append((call["name"], raw))
        return calls


def _command(model: str, schema: Path, thread_id: str | None) -> list[str]:
    return [
        CODEX,
        "exec",
        *(["resume"] if thread_id is not None else []),
        "-m",
        model,
        "--json",
        "--ignore-user-config",
        "--ignore-rules",
        "--strict-config",
        "--skip-git-repo-check",
        "--output-schema",
        str(schema),
        "-c",
        'approval_policy="never"',
        "-c",
        'default_permissions="memory"',
        "-c",
        'permissions.memory.filesystem={":root"="deny"}',
        "-c",
        "permissions.memory.network.enabled=false",
        "-c",
        "tools.update_plan.enabled=false",
        "--enable",
        "skip_host_skill_discovery",
        "-c",
        'web_search="disabled"',
        "-c",
        "mcp_servers={}",
        "-c",
        'forced_login_method="chatgpt"',
        "-c",
        "project_doc_max_bytes=0",
        "-c",
        "sqlite_home=" + json.dumps(str(schema.parent)),
        "-c",
        "log_dir=" + json.dumps(str(schema.parent)),
        "-c",
        'history.persistence="none"',
        "-c",
        "analytics.enabled=false",
        "-c",
        "feedback.enabled=false",
        *(arg for feature in _DISABLED for arg in ("--disable", feature)),
        *(["--", thread_id] if thread_id is not None else []),
        "-",
    ]


async def run_round(model: str, prompt: str, schema: Path, observed: Round) -> None:
    env_names = {
        "HOME",
        "USERPROFILE",
        "APPDATA",
        "LOCALAPPDATA",
        "SYSTEMROOT",
        "PATH",
        "TMPDIR",
        "TMP",
        "TEMP",
        "CODEX_HOME",
        "HTTP_PROXY",
        "HTTPS_PROXY",
        "ALL_PROXY",
        "NO_PROXY",
        "SSL_CERT_FILE",
        "SSL_CERT_DIR",
    }
    env = {k: v for k, v in os.environ.items() if k.upper() in env_names}
    command, *args = _command(model, schema, observed.thread_id)
    process = await spawn_managed_stdio_process(
        command, *args, cwd=str(schema.parent / "work"), env=env, limit=_LINE_LIMIT
    )

    async def send() -> None:
        process.stdin.write(prompt.encode("utf-8"))
        await process.stdin.drain()
        process.close_stdin()

    async def events() -> None:
        size = 0
        event = None
        try:
            async for line in process.stdout:
                size += len(line)
                if size > _STREAM_LIMIT or not line.endswith(b"\n"):
                    raise CodexError("invalid_codex_stream")
                event = _decode(line)
                if not isinstance(event, dict):
                    raise CodexError("invalid_codex_event")
                observed.observe(event)
                event = None
        except (ValueError, TypeError, KeyError) as error:
            observed.count_diagnostic_event(event)
            if isinstance(error, CodexError):
                raise
            raise CodexError("invalid_codex_event") from None

    try:
        try:
            async with asyncio.TaskGroup() as group:
                group.create_task(send())
                group.create_task(events())
                group.create_task(discard_stream(process.stderr))
        except* CodexError as errors:
            raise CodexError(str(errors.exceptions[0])) from None
        if await process.wait() != 0:
            raise CodexError("codex_exit_error")
        if observed.state != "complete":
            observed.count_diagnostic_event()
            raise CodexError("incomplete_codex_stream")
    finally:
        try:
            await finish_close(asyncio.create_task(close_stdio_tree(process)))
        except OSError as error:
            raise CodexError("codex_tree_cleanup_failed") from error
