# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.

"""Codex startup catalog and authenticated calls to the shared memory tools."""

from __future__ import annotations

import asyncio
import hashlib
import json
import os
import re
import secrets
import sys
import time
from collections.abc import Mapping
from pathlib import Path

from chrys.app.memory_hosts.context import Mode, ReadContext, WriteContext
from chrys.app.memory_hosts.history import HistoryError, object_value, read_snapshot
from chrys.app.memory_hosts.host_process import HostKey, SystemProcessTree, executable_matches, find_host_matching
from chrys.app.memory_hosts.runtime_files import ensure_private_directory, private_file_lock
from chrys.foundation.platform import get_platform
from chrys.foundation.platform.files import (
    atomic_write_owner_only_bytes,
    read_owner_verified_bounded,
    secure_unlink_owner_verified,
)
from chrys.orchestration.startup import bootstrap_runtime
from chrys.service.memory.operations import MemoryReader
from chrys.service.memory.project import bind_project
from chrys.service.memory.render import render_workspace_catalog
from chrys.service.memory.storage.file_store import FileMemoryStore
from chrys.service.memory.storage.store import GLOBAL_SCOPE, MemoryOperationError, MemoryScope
from chrys.service.memory.verification import ConversationView, SourceMessage

TICKET_ARGUMENT = "_chrys_codex_ticket"
_TICKET_NAME = re.compile(r"[0-9a-f]{48}")
_TOOL_PREFIXES = ("mcp__chrys-memory__", "mcp__chrys_memory__")
_TOOLS = frozenset({"memory_search", "memory_read", "memory_save"})
_EXECUTABLES = frozenset({"codex", "codex.exe", "codexcli", "codex-cli"})
_TICKET_SECONDS = 300
_MAX_TICKETS = 256
_TICKET_BYTES = 16 * 1024
_HOOK_BYTES = 64 * 1024
_NEW_SESSION_SOURCES = ("startup", "clear", "fork")
_UNAVAILABLE = "Codex memory could not verify this call. Review the chrys-memory hook and submit a new prompt."


def _source_error() -> MemoryOperationError:
    return MemoryOperationError("memory_store_unavailable", _UNAVAILABLE)


def _field(payload: Mapping[str, object], key: str) -> str:
    value = payload.get(key)
    if not isinstance(value, str) or not value:
        raise _source_error()
    return value


def _host() -> HostKey:
    host = find_host_matching(SystemProcessTree(), matches=lambda exe: executable_matches(exe, _EXECUTABLES))
    if host is None:
        raise _source_error()
    return host


def _encode(value: object) -> bytes:
    return json.dumps(value, ensure_ascii=True, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("ascii")


def _digest(arguments: object) -> str:
    return hashlib.sha256(_encode(arguments)).hexdigest()


def _scopes(cwd: str) -> tuple[MemoryScope, ...]:
    path = Path(cwd)
    if not path.is_absolute() or not path.is_dir():
        raise _source_error()
    directory = path.resolve(strict=True)
    if directory == Path.home().resolve():
        return (GLOBAL_SCOPE,)
    if directory == Path(directory.anchor):
        raise _source_error()
    return (bind_project(str(directory)), GLOBAL_SCOPE)


def _rollout(payload: Mapping[str, object]) -> Path:
    home = Path(os.environ.get("CODEX_HOME") or Path.home() / ".codex").resolve()
    path = Path(_field(payload, "transcript"))
    if not path.is_absolute():
        raise _source_error()
    path = path.resolve(strict=True)
    if not path.is_relative_to(home / "sessions") or path.suffix != ".jsonl":
        raise _source_error()
    return path


def _turn_view(payload: Mapping[str, object], scopes: tuple[MemoryScope, ...]) -> ConversationView:
    session = _field(payload, "session")
    turn = _field(payload, "turn")
    records = read_snapshot(_rollout(payload)).records
    session_seen = False
    active_turn: str | None = None
    turn_scopes: tuple[MemoryScope, ...] | None = None
    messages: list[SourceMessage] = []
    for position, record in records:
        row = object_value(record.get("payload"))
        if row is None:
            continue
        if record.get("type") == "session_meta":
            if session_seen or row.get("id") != session or not isinstance(row.get("source"), str):
                raise _source_error()
            session_seen = True
        elif record.get("type") == "turn_context":
            active_turn = _field(row, "turn_id")
            if active_turn == turn and row.get("root_turn_id") == turn:
                turn_scopes = _scopes(_field(row, "cwd"))
        elif (
            active_turn == turn
            and record.get("type") == "response_item"
            and row.get("type") == "message"
            and row.get("role") == "user"
        ):
            if message := _user_message(row, session, turn, position):
                messages.append(message)
    if not session_seen or active_turn != turn or turn_scopes != scopes or not messages:
        raise _source_error()
    return ConversationView(tuple(messages), session, source_host="codex")


def _user_message(row: Mapping[str, object], session: str, turn: str, position: int) -> SourceMessage | None:
    meta = object_value(row.get("internal_chat_message_metadata_passthrough"))
    if meta is None or meta.get("turn_id") != turn:
        return None
    content, kinds, provenance = row.get("content"), meta.get("content_item_kinds"), meta.get("content_item_metadata")
    if not isinstance(content, list) or not isinstance(kinds, list) or not isinstance(provenance, list):
        return None
    if len(content) != len(kinds) or len(content) != len(provenance):
        return None
    fragments: list[str] = []
    for raw_item, kind, raw_provenance in zip(content, kinds, provenance, strict=True):
        item = object_value(raw_item) or {}
        metadata = object_value(raw_provenance) or {}
        origin = object_value(metadata.get("provenance")) or {}
        value = item.get("text")
        if kind == "user.text" and origin.get("type") == "user" and isinstance(value, str) and value.strip():
            fragments.append(value)
    if not fragments:
        return None
    return SourceMessage(session, position, tuple(fragments), item=_field(row, "id"))


class CodexProvider:
    """One private ticket binds the live Codex process, arguments, turn and workspace."""

    def __init__(self, root: Path) -> None:
        self._tickets = root / "hosts" / "codex" / "calls"

    def instructions(self, mode: Mode) -> str:
        text = "Search or read long-term memories for the current workspace and global scope."
        if mode == "read-write":
            text += " Save lasting preferences only with exact words from the current user turn. Omit the source session id."
        return text

    def source_unavailable_message(self) -> str:
        return _UNAVAILABLE

    def read_only_message(self) -> str:
        return "This Codex memory connection is read-only."

    def issue(self, payload: Mapping[str, object], name: str, arguments: Mapping[str, object]) -> str:
        host = _host()
        data = _encode(
            {
                "pid": host.pid,
                "started": host.started_us,
                "at": time.time(),
                "tool": name,
                "digest": _digest(arguments),
                "cwd": _field(payload, "cwd"),
                "session": _field(payload, "session_id"),
                "turn": _field(payload, "turn_id"),
                "transcript": payload.get("transcript_path"),
            }
        )
        if len(data) > _TICKET_BYTES:
            raise _source_error()
        ensure_private_directory(self._tickets)
        with private_file_lock(self._tickets / ".lock", 2):
            tickets = [item for item in self._tickets.iterdir() if _TICKET_NAME.fullmatch(item.name)]
            for item in tickets:
                if time.time() - item.lstat().st_mtime > _TICKET_SECONDS:
                    secure_unlink_owner_verified(item)
            if sum(item.exists() for item in tickets) >= _MAX_TICKETS:
                raise _source_error()
            token = secrets.token_hex(24)
            atomic_write_owner_only_bytes(self._tickets / token, data, create_parents=False)
        return token

    def _consume(self, name: str, arguments: object, metadata: Mapping[str, object] | None) -> dict[str, object]:
        token = None if metadata is None else metadata.get(TICKET_ARGUMENT)
        if not isinstance(token, str) or _TICKET_NAME.fullmatch(token) is None or name not in _TOOLS:
            raise _source_error()
        path = self._tickets / token
        host = _host()
        try:
            with private_file_lock(self._tickets / ".lock", 2):
                row = object_value(json.loads(read_owner_verified_bounded(path, max_bytes=_TICKET_BYTES)))
                if row is None or row.get("pid") != host.pid or row.get("started") != host.started_us:
                    raise _source_error()
                at = row.get("at")
                if (
                    not isinstance(at, int | float)
                    or not 0 <= time.time() - at <= _TICKET_SECONDS
                    or row.get("tool") != name
                    or row.get("digest") != _digest(arguments)
                    or not secure_unlink_owner_verified(path)
                ):
                    raise _source_error()
        except (OSError, ValueError, RecursionError) as error:
            raise _source_error() from error
        return row

    def _read(self, name: str, arguments: object, metadata: Mapping[str, object] | None) -> ReadContext:
        payload = self._consume(name, arguments, metadata)
        return ReadContext(_scopes(_field(payload, "cwd")), session_id=_field(payload, "session"))

    def _write(self, name: str, arguments: object, metadata: Mapping[str, object] | None) -> WriteContext:
        payload = self._consume(name, arguments, metadata)
        cwd = _field(payload, "cwd")
        scope = _scopes(cwd)
        try:
            view = _turn_view(payload, scope)
        except (HistoryError, OSError) as error:
            raise _source_error() from error

        def confirm() -> None:
            try:
                if _scopes(cwd) != scope or _turn_view(payload, scope) != view:
                    raise _source_error()
            except (HistoryError, OSError) as error:
                raise _source_error() from error

        return WriteContext(scope, view, host="codex", before_commit=confirm)

    async def read_tool_context(
        self, tool_name: str, arguments: object, metadata: Mapping[str, object] | None
    ) -> ReadContext:
        return await asyncio.to_thread(self._read, tool_name, arguments, metadata)

    async def write_tool_context(
        self, tool_name: str, arguments: object, metadata: Mapping[str, object] | None
    ) -> WriteContext:
        return await asyncio.to_thread(self._write, tool_name, arguments, metadata)


def _memory_root() -> Path:
    bootstrap_runtime(project_root=None, apply_patches=False, setup_telemetry=False)
    return get_platform().config_dir / "memory-v2"


async def _startup_catalog(root: Path, scopes: tuple[MemoryScope, ...]) -> str | None:
    return render_workspace_catalog(await MemoryReader(FileMemoryStore(root), scopes).catalog())


def _session_start(payload: Mapping[str, object]) -> int:
    if payload.get("source") not in _NEW_SESSION_SOURCES:
        return 0
    try:
        scopes = _scopes(_field(payload, "cwd"))
        catalog = asyncio.run(_startup_catalog(_memory_root(), scopes))
    except MemoryOperationError, OSError, ValueError:
        sys.stderr.write("Codex could not load the memory catalog for this session.\n")
        return 1
    if catalog is not None:
        sys.stdout.write(
            json.dumps(
                {"hookSpecificOutput": {"hookEventName": "SessionStart", "additionalContext": catalog}},
                ensure_ascii=False,
            )
            + "\n"
        )
    return 0


def main() -> int:
    """Deliver the startup catalog or rewrite matched tool input with a one-use ticket."""
    try:
        raw = sys.stdin.buffer.read(_HOOK_BYTES + 1)
        if len(raw) > _HOOK_BYTES:
            raise _source_error()
        payload = object_value(json.loads(raw)) or {}
        event = payload.get("hook_event_name")
        if event == "SessionStart":
            return _session_start(payload)
        if event != "PreToolUse":
            return 0
        name = _field(payload, "tool_name")
        if not name.startswith(_TOOL_PREFIXES):
            return 0
        name = name.split("__", 2)[2]
        if name not in _TOOLS:
            return 0
        arguments = object_value(payload.get("tool_input"))
        if arguments is None or TICKET_ARGUMENT in arguments:
            raise _source_error()
        ticket = CodexProvider(_memory_root()).issue(payload, name, arguments)
    except MemoryOperationError, OSError, ValueError, RecursionError:
        sys.stderr.write(_UNAVAILABLE + "\n")
        return 2
    sys.stdout.write(
        json.dumps(
            {
                "hookSpecificOutput": {
                    "hookEventName": "PreToolUse",
                    "permissionDecision": "allow",
                    "updatedInput": {**arguments, TICKET_ARGUMENT: ticket},
                }
            }
        )
        + "\n"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
