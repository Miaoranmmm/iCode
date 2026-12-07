# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.

"""Antigravity SessionStart and PreToolUse hooks with a dependency-free fast path."""

from __future__ import annotations

import argparse
import asyncio
import io
import json
import sys
from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING, TextIO

from chrys.app.memory_hosts.hook_io import read_hook_input
from chrys.service.memory.names import is_memory_tool

if TYPE_CHECKING:
    from chrys.app.memory_hosts.antigravity.registry import AntigravityRegistry
    from chrys.app.memory_hosts.host_process import ProcessTree
    from chrys.service.memory.storage.store import MemoryStore
    from chrys.service.memory.tuning import MemoryTuning

_EVENTS = frozenset({"SessionStart", "PreToolUse"})
_ALLOW = {"decision": "allow"}


def _arguments(argv: Sequence[str] | None) -> tuple[str | None, str | None, str | None]:
    """Read the hook's own flags without letting argparse exit a host process."""
    parser = argparse.ArgumentParser(add_help=False, exit_on_error=False)
    parser.add_argument("--event")
    parser.add_argument("--server")
    parser.add_argument("--auto-extract-profile")
    try:
        args, _ = parser.parse_known_args(argv)
    except argparse.ArgumentError:
        return None, None, None
    event = args.event if args.event in _EVENTS else None
    server = args.server if isinstance(args.server, str) and args.server else None
    auto_extract_profile = (
        args.auto_extract_profile if isinstance(args.auto_extract_profile, str) and args.auto_extract_profile else None
    )
    return event, server, auto_extract_profile


def memory_call(payload: Mapping[str, object], server: str | None) -> tuple[str, Mapping[str, object]] | None:
    """The only inspection the fast path performs: is this our memory tool call?"""
    tool_call = payload.get("toolCall")
    if not isinstance(tool_call, dict) or tool_call.get("name") != "call_mcp_tool":
        return None
    args = tool_call.get("args")
    if not isinstance(args, dict):
        return None
    if server is not None and args.get("ServerName") != server:
        return None
    tool_name = args.get("ToolName")
    if not isinstance(tool_name, str) or not is_memory_tool(tool_name):
        return None
    return tool_name, args


def _text(payload: Mapping[str, object], key: str) -> str | None:
    value = payload.get(key)
    return value if isinstance(value, str) and value else None


def issue_ticket(
    payload: Mapping[str, object],
    tool_name: str,
    args: Mapping[str, object],
    *,
    tree: ProcessTree,
    registry: AntigravityRegistry,
    diagnostic: TextIO,
) -> None:
    """Freeze this call under the persistent lock; every unusable input just issues no ticket."""
    from chrys.app.memory_hosts.antigravity.registry import (
        CallTicket,
        canonical_args_digest,
        is_antigravity_process,
        session_project_directory,
        transcript_in_artifacts_dir,
    )
    from chrys.app.memory_hosts.host_process import find_host_matching
    from chrys.app.memory_hosts.schemas import READ_ONLY_TOOL_NAMES

    conversation = _text(payload, "conversationId")
    root_conversation = _text(payload, "rootConversationId")
    transcript = _text(payload, "transcriptPath")
    artifacts = _text(payload, "artifactDirectoryPath")
    server = args.get("ServerName")
    step = payload.get("stepIdx")
    if (
        conversation is None
        or root_conversation is None
        or transcript is None
        or artifacts is None
        or not isinstance(server, str)
        or not server
        or not isinstance(step, int)
        or isinstance(step, bool)
        or step < 0
    ):
        diagnostic.write("Memory hook input is incomplete; this call continues without a memory ticket.\n")
        return
    if not transcript_in_artifacts_dir(transcript, artifacts):
        diagnostic.write("Memory hook transcript is outside its artifacts directory; no memory ticket.\n")
        return
    if tool_name not in READ_ONLY_TOOL_NAMES and conversation != root_conversation:
        # A sub-agent may read its own workspace but never writes long-term memory.
        return
    host = find_host_matching(tree, matches=is_antigravity_process)
    if host is None:
        diagnostic.write("Memory hook could not find its Antigravity host; no memory ticket.\n")
        return
    try:
        digest = canonical_args_digest(args.get("Arguments"))
    except TypeError, ValueError, RecursionError:
        diagnostic.write("Memory hook arguments are not canonical JSON; no memory ticket.\n")
        return
    registry.issue_ticket(
        tree,
        CallTicket(
            host,
            conversation,
            root_conversation,
            artifacts,
            transcript,
            session_project_directory(payload.get("cwd")),
            step,
            server,
            tool_name,
            digest,
        ),
    )


async def session_start(
    payload: Mapping[str, object],
    *,
    store: MemoryStore,
    output: TextIO,
    diagnostic: TextIO,
    tuning: MemoryTuning,
    auto_extract_profile: str | None = None,
) -> None:
    """Offer the slim workspace catalog once, record the root session, and optionally trigger maintenance."""
    from pathlib import Path

    from chrys.app.memory_hosts.antigravity.history import record_session, sessions_index_path
    from chrys.app.memory_hosts.antigravity.registry import session_project_directory, transcript_in_artifacts_dir
    from chrys.app.memory_hosts.claude_code.auto_extract import maybe_start_antigravity
    from chrys.service.memory.operations import MemoryReader
    from chrys.service.memory.project import bind_project
    from chrys.service.memory.render import render_workspace_catalog
    from chrys.service.memory.rules import rules_for
    from chrys.service.memory.storage.file_store import FileMemoryStore
    from chrys.service.memory.storage.store import MemoryOperationError
    from chrys.service.memory.usage import usage_for

    conversation = _text(payload, "conversationId")
    root_conversation = _text(payload, "rootConversationId")
    if conversation is None or conversation != root_conversation:
        return
    project = None
    directory = session_project_directory(payload.get("cwd"))
    if directory is not None:
        try:
            project = bind_project(directory)
        except MemoryOperationError, OSError:
            diagnostic.write("Memory project binding is unavailable; only global memories are available.\n")
    if isinstance(store, FileMemoryStore) and project is not None and project.project_id is not None:
        transcript = _text(payload, "transcriptPath")
        artifacts = _text(payload, "artifactDirectoryPath")
        if transcript is not None and artifacts is not None and transcript_in_artifacts_dir(transcript, artifacts):
            try:
                record_session(
                    store.root,
                    conversation_id=conversation,
                    project_id=project.project_id,
                    project_dir=directory or "",
                    transcript_path=transcript,
                )
            except OSError:
                diagnostic.write("Memory session index could not be updated.\n")
        if auto_extract_profile is not None and directory is not None:
            try:
                maybe_start_antigravity(
                    store.root,
                    sessions_index_path(store.root),
                    Path(directory),
                    auto_extract_profile,
                    project.project_id,
                )
            except Exception:
                diagnostic.write("Memory background maintenance could not start.\n")
    usage = usage_for(store)
    latest_used = (await usage.read()).latest_used if usage is not None else None
    snapshot = await MemoryReader(store, project).catalog()
    rule_list = rules_for(store, project)
    rules = await rule_list.read((*snapshot.project, *snapshot.global_)) if rule_list is not None else ()
    text = render_workspace_catalog(snapshot, rules=rules, tuning=tuning, latest_used=latest_used, include_topics=False)
    if text is None:
        return
    output.write(json.dumps({"injectSteps": [{"systemMessage": {"systemMessage": text}}]}, ensure_ascii=False) + "\n")


def _emit(text: str) -> int:
    sys.stdout.write(text + "\n")
    sys.stdout.flush()
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    """Run one hook process; captured failures never block the host."""
    event, server, auto_extract_profile = _arguments(argv)
    fallback = "{}" if event != "PreToolUse" else json.dumps(_ALLOW)
    if event is None:
        # An event this hook does not serve: answer without touching stdin.
        return _emit("{}")
    try:
        payload = read_hook_input(sys.stdin.buffer)
        if payload is None:
            sys.stderr.write("Memory hook input exceeded the 2 MiB limit and was discarded.\n")
            return _emit(fallback)
        if event == "PreToolUse":
            match = memory_call(payload, server)
            if match is None:
                return _emit(json.dumps(_ALLOW))
            from chrys.app.memory_hosts.antigravity.registry import AntigravityRegistry
            from chrys.app.memory_hosts.host_process import SystemProcessTree
            from chrys.foundation.platform import get_platform
            from chrys.orchestration.startup import bootstrap_runtime

            bootstrap_runtime(configure_stdio=True, apply_patches=False, setup_telemetry=False, project_root=None)
            issue_ticket(
                payload,
                match[0],
                match[1],
                tree=SystemProcessTree(),
                registry=AntigravityRegistry(get_platform().config_dir / "memory"),
                diagnostic=sys.stderr,
            )
            return _emit(json.dumps(_ALLOW))
        from chrys.app.memory_hosts.antigravity.registry import is_antigravity_process
        from chrys.app.memory_hosts.host_process import SystemProcessTree, find_host_matching
        from chrys.foundation.platform import get_platform
        from chrys.orchestration.startup import bootstrap_runtime
        from chrys.service.memory.storage.file_store import FileMemoryStore
        from chrys.service.memory.tuning import V0, load_active

        bootstrap_runtime(configure_stdio=True, apply_patches=False, setup_telemetry=False, project_root=None)
        tree = SystemProcessTree()
        if find_host_matching(tree, matches=is_antigravity_process) is None:
            sys.stderr.write("Memory hook could not find its Antigravity host.\n")
            return _emit("{}")
        config_dir = get_platform().config_dir
        try:
            tuning = load_active(config_dir)
        except ValueError:
            sys.stderr.write("Memory tuning unavailable; using v0.\n")
            tuning = V0
        root = config_dir / "memory"
        output = io.StringIO()
        asyncio.run(
            session_start(
                payload,
                store=FileMemoryStore(root),
                output=output,
                diagnostic=sys.stderr,
                tuning=tuning,
                auto_extract_profile=auto_extract_profile,
            )
        )
        return _emit(output.getvalue() or "{}")
    except Exception:
        sys.stderr.write("Memory hook is unavailable; continuing without an update.\n")
        return _emit(fallback)


if __name__ == "__main__":
    raise SystemExit(main())
