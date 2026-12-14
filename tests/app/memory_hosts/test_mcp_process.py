# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.

"""Offline SDK clients exercise the standalone memory server over real stdio."""

from __future__ import annotations

import asyncio
import os
import sys
from collections.abc import Iterator, Mapping
from dataclasses import dataclass, field
from datetime import timedelta
from pathlib import Path
from typing import TextIO

import anyio
import mcp.client.stdio as sdk_stdio
import psutil
import pytest
from anyio.abc import Process
from mcp import ClientSession, types
from mcp.client.stdio import StdioServerParameters, stdio_client
from mcp.shared.memory import create_client_server_memory_streams

from chrys.app.memory_hosts.antigravity.registry import AntigravityRegistry
from chrys.app.memory_hosts.context import (
    ANTIGRAVITY_INSTRUCTIONS,
    ANTIGRAVITY_READ_ONLY_INSTRUCTIONS,
    ANTIGRAVITY_READ_ONLY_REASON,
    ANTIGRAVITY_SOURCE_UNAVAILABLE,
    ReadContext,
    WriteContext,
)
from chrys.app.memory_hosts.host_process import HostKey, ProcessInfo
from chrys.app.memory_hosts.mcp_server import create_server
from chrys.service.memory.project import bind_project
from chrys.service.memory.storage.file_store import FileMemoryStore
from chrys.service.memory.storage.store import GLOBAL_SCOPE, MemoryEntryDraft, UserQuote
from chrys.service.memory.verification import ConversationView
from tests.app.memory_hosts.test_antigravity_conversation import (
    SESSION as AGY_SESSION,
)
from tests.app.memory_hosts.test_antigravity_conversation import (
    append_rows,
)
from tests.app.memory_hosts.test_antigravity_conversation import (
    call as agy_call,
)
from tests.app.memory_hosts.test_antigravity_conversation import (
    generic as agy_generic,
)
from tests.app.memory_hosts.test_antigravity_conversation import (
    planner as agy_planner,
)
from tests.app.memory_hosts.test_antigravity_conversation import (
    ticket as agy_ticket,
)
from tests.app.memory_hosts.test_antigravity_conversation import (
    user as agy_user,
)
from tests.app.memory_hosts.test_antigravity_conversation import (
    write_rows as write_agy_rows,
)
from tests.support.paths import SRC_ROOT
from tests.support.waiting import ENGINE_TURN_TIMEOUT


@dataclass(frozen=True, slots=True)
class _ChildEnvironment:
    env: dict[str, str]
    workdir: Path
    memory_root: Path
    stderr: TextIO


@pytest.fixture
def child_environment(tmp_path: Path) -> Iterator[_ChildEnvironment]:
    home = tmp_path / "home"
    appdata = tmp_path / "appdata"
    workdir = tmp_path / "workspace"
    home.mkdir()
    appdata.mkdir()
    workdir.mkdir()
    env = dict(os.environ)
    env.update(
        HOME=str(home),
        USERPROFILE=str(home),
        APPDATA=str(appdata),
        XDG_CONFIG_HOME=str(tmp_path / "xdg-config"),
        PYTHONPATH=str(SRC_ROOT),
        CHRYS_SESSION_ROOT_DIR=str(tmp_path / "sessions"),
    )
    memory_root = (appdata / "chrys" if sys.platform == "win32" else home / ".chrys") / "memory-v2"
    with (tmp_path / "server-stderr.txt").open("w+", encoding="utf-8") as stderr:
        yield _ChildEnvironment(env, workdir, memory_root, stderr)


@pytest.fixture
def captured_children(monkeypatch: pytest.MonkeyPatch) -> list[psutil.Process]:
    """Keep the exact SDK transport while capturing its owned child before shutdown."""
    children: list[psutil.Process] = []
    original = sdk_stdio._create_platform_compatible_process

    async def capture_process(
        command: str,
        args: list[str],
        env: dict[str, str] | None = None,
        errlog: TextIO = sys.stderr,
        cwd: Path | str | None = None,
    ) -> Process:
        process = await original(command=command, args=args, env=env, errlog=errlog, cwd=cwd)
        children.append(psutil.Process(process.pid))
        return process

    monkeypatch.setattr(sdk_stdio, "_create_platform_compatible_process", capture_process)
    return children


_AGY_HOST = HostKey(20, 1_700_000)
_AGY_SERVER = "chrys-memory_memory"


class _AntigravityTree:
    def inspect(self, pid: int) -> ProcessInfo | None:
        if pid == _AGY_HOST.pid:
            return ProcessInfo(_AGY_HOST.pid, 0, "/fixtures/agy", _AGY_HOST.started_us, ("agy",))
        return None


def _antigravity_params(child: _ChildEnvironment, mode: str) -> StdioServerParameters:
    return StdioServerParameters(
        command=sys.executable,
        args=[
            str(Path(__file__).with_name("mcp_antigravity_runner.py")),
            "--host",
            "antigravity",
            "--mode",
            mode,
        ],
        env=child.env,
        cwd=child.workdir,
    )


def _antigravity_meta(session: str, artifacts: Path, step: int) -> dict[str, object]:
    return {
        "antigravity.google/conversation_id": session,
        "antigravity.google/root_conversation_id": session,
        "antigravity.google/artifacts_dir": str(artifacts),
        "progressToken": f"trajectory:{step}",
    }


def _antigravity_transcript(child: _ChildEnvironment, session: str, rows: list[dict[str, object]]) -> tuple[Path, Path]:
    artifacts = child.workdir / "brain" / session
    path = artifacts / ".system_generated" / "logs" / "transcript_full.jsonl"
    path.parent.mkdir(parents=True)
    write_agy_rows(path, rows)
    return artifacts, path


def _issue_antigravity_ticket(
    child: _ChildEnvironment,
    path: Path,
    artifacts: Path,
    step: int,
    *,
    tool: str,
    arguments: object | None = None,
    session: str = AGY_SESSION,
) -> None:
    AntigravityRegistry(child.memory_root).issue_ticket(
        _AntigravityTree(),
        agy_ticket(
            path,
            artifacts,
            step,
            tool=tool,
            arguments=arguments,
            session=session,
            project=str(child.workdir),
            server=_AGY_SERVER,
        ),
    )


def _text(result: types.CallToolResult) -> str:
    assert len(result.content) == 1
    content = result.content[0]
    assert isinstance(content, types.TextContent)
    return content.text


@dataclass(slots=True)
class _RecordingContext:
    reads: list[Mapping[str, object] | None] = field(default_factory=list)

    async def read_context(self, metadata: Mapping[str, object] | None) -> ReadContext:
        self.reads.append(metadata)
        return ReadContext(())

    async def write_context(self, metadata: Mapping[str, object] | None) -> WriteContext:
        return WriteContext((), ConversationView((), "unused-session"))


async def test_sdk_metadata_snapshot_keeps_standard_custom_and_absent_fields(tmp_path: Path) -> None:
    context = _RecordingContext()
    server = create_server(FileMemoryStore(tmp_path / "memory"), "read-only", context)
    metadata = {"progressToken": "progress-fixture", "claudecode/toolUseId": "custom-call", "nested": {"key": 1}}
    with anyio.fail_after(ENGINE_TURN_TIMEOUT):
        async with (
            create_client_server_memory_streams() as (client_streams, server_streams),
            anyio.create_task_group() as tasks,
        ):
            tasks.start_soon(server.run, *server_streams, server.create_initialization_options())
            async with ClientSession(*client_streams) as session:
                await session.initialize()
                for meta in (None, {}, metadata):
                    result = await session.call_tool("memory_search", {"query": ""}, meta=meta)
                    assert result.isError is False
            tasks.cancel_scope.cancel()
    assert context.reads == [None, {}, metadata]


async def test_real_antigravity_stdio_read_only_reads_with_a_ticket_and_refuses_writes(
    child_environment: _ChildEnvironment, captured_children: list[psutil.Process]
) -> None:
    child = child_environment
    store = FileMemoryStore(child.memory_root)
    created = await store.create(
        GLOBAL_SCOPE,
        MemoryEntryDraft(
            title="Keep answers concise",
            body="Keep answers concise across projects.",
            written_by="user",
            sources=(UserQuote("Keep answers concise across projects.", "cli"),),
        ),
    )
    project = await asyncio.to_thread(bind_project, str(child.workdir))
    project_entry = await store.create(
        project,
        MemoryEntryDraft(
            title="Use the workspace formatter",
            body="Use the workspace formatter before sharing a patch.",
            written_by="user",
            sources=(UserQuote("Use the workspace formatter.", "cli"),),
        ),
    )
    session = AGY_SESSION
    artifacts, path = _antigravity_transcript(
        child,
        session,
        [
            agy_user(0, "Keep answers concise across projects."),
            agy_planner(1, (agy_call("memory_search", {"query": ""}),)),
        ],
    )
    _issue_antigravity_ticket(child, path, artifacts, 2, tool="memory_search", arguments={"query": ""})
    with anyio.fail_after(ENGINE_TURN_TIMEOUT):
        async with (
            stdio_client(_antigravity_params(child, "read-only"), errlog=child.stderr) as (read_stream, write_stream),
            ClientSession(
                read_stream, write_stream, read_timeout_seconds=timedelta(seconds=ENGINE_TURN_TIMEOUT)
            ) as session_client,
        ):
            initialized = await session_client.initialize()
            assert initialized.instructions == ANTIGRAVITY_READ_ONLY_INSTRUCTIONS
            listed = await session_client.list_tools()
            assert {tool.name for tool in listed.tools} == {"memory_read", "memory_search"}
            plain = await session_client.call_tool("memory_search", {"query": ""})
            assert plain.isError is False
            # No host identity means no readable scope: even global memory stays hidden.
            assert created.ref not in _text(plain)
            assert project_entry.ref not in _text(plain)
            ticketed = await session_client.call_tool(
                "memory_search", {"query": ""}, meta=_antigravity_meta(session, artifacts, 2)
            )
            assert ticketed.isError is False
            assert created.ref in _text(ticketed) and project_entry.ref in _text(ticketed)
            rejected = await session_client.call_tool(
                "memory_save",
                {"title": "T", "body": "B", "sources": [{"text": "x", "session": session}]},
                meta={"antigravity.google/conversation_id": session},
            )
            assert rejected.isError is True
            assert _text(rejected) == f"Error: {ANTIGRAVITY_READ_ONLY_REASON}"
            append_rows(
                path,
                [agy_generic(2, "catalog output"), agy_planner(3, (agy_call("memory_read", {"ref": created.ref}),))],
            )
            _issue_antigravity_ticket(child, path, artifacts, 4, tool="memory_read", arguments={"ref": created.ref})
            read = await session_client.call_tool(
                "memory_read", {"ref": created.ref}, meta=_antigravity_meta(session, artifacts, 4)
            )
            assert read.isError is False
            assert created.ref in _text(read) and created.version in _text(read)
    assert len(captured_children) == 1
    assert not captured_children[0].is_running()
    assert len(await store.list_entries(GLOBAL_SCOPE)) == 1
    assert len(await store.list_entries(project)) == 1


async def test_real_antigravity_stdio_read_write_verifies_the_transcript(
    child_environment: _ChildEnvironment, captured_children: list[psutil.Process]
) -> None:
    child = child_environment
    store = FileMemoryStore(child.memory_root)
    project = await asyncio.to_thread(bind_project, str(child.workdir))
    session = AGY_SESSION
    save = {
        "title": "Use the formatter",
        "body": "Use the project formatter before sharing changes.",
        "sources": [{"text": "Remember to use the formatter."}],
    }
    artifacts, path = _antigravity_transcript(
        child,
        session,
        [
            agy_user(0, "Remember to use the formatter."),
            agy_planner(1, (agy_call("memory_save", save),)),
        ],
    )
    _issue_antigravity_ticket(child, path, artifacts, 2, tool="memory_save", arguments=save)
    with anyio.fail_after(ENGINE_TURN_TIMEOUT):
        async with (
            stdio_client(_antigravity_params(child, "read-write"), errlog=child.stderr) as (read_stream, write_stream),
            ClientSession(read_stream, write_stream) as session_client,
        ):
            initialized = await session_client.initialize()
            assert initialized.instructions == ANTIGRAVITY_INSTRUCTIONS
            saved = await session_client.call_tool("memory_save", save, meta=_antigravity_meta(session, artifacts, 2))
            assert saved.isError is False
            entries = await store.list_entries(project)
            assert len(entries) == 1
            entry = entries[0]
            assert [(source.text, source.session) for source in entry.entry.sources] == [
                ("Remember to use the formatter.", session)
            ]

            read_arguments = {"ref": entry.entry.ref}
            append_rows(
                path,
                [agy_generic(2, "Saved."), agy_planner(3, (agy_call("memory_read", read_arguments),))],
            )
            _issue_antigravity_ticket(child, path, artifacts, 4, tool="memory_read", arguments=read_arguments)
            read = await session_client.call_tool(
                "memory_read", read_arguments, meta=_antigravity_meta(session, artifacts, 4)
            )
            assert read.isError is False
            assert entry.entry.ref in _text(read) and session in _text(read)

            delete = {
                "ref": entry.entry.ref,
                "version": entry.version,
                "confirm": True,
                "sources": [{"text": "Forget the formatter rule.", "session": session}],
            }
            append_rows(
                path,
                [
                    agy_generic(4, "read output"),
                    {**agy_user(5, "Forget the formatter rule."), "created_at": "2026-11-11T12:00:00Z"},
                    agy_planner(6, (agy_call("memory_delete", delete),)),
                ],
            )
            _issue_antigravity_ticket(child, path, artifacts, 7, tool="memory_delete", arguments=delete)
            deleted = await session_client.call_tool(
                "memory_delete", delete, meta=_antigravity_meta(session, artifacts, 7)
            )
            assert deleted.isError is False
            assert _text(deleted).startswith("Deleted ")
            assert await store.list_entries(project) == []
    assert len(captured_children) == 1
    assert not captured_children[0].is_running()


async def test_one_antigravity_ticket_is_consumed_by_only_one_process(
    child_environment: _ChildEnvironment, captured_children: list[psutil.Process]
) -> None:
    child = child_environment
    store = FileMemoryStore(child.memory_root)
    created = await store.create(
        GLOBAL_SCOPE,
        MemoryEntryDraft(
            title="Keep answers concise",
            body="Keep answers concise across projects.",
            written_by="user",
            sources=(UserQuote("Keep answers concise across projects.", "cli"),),
        ),
    )
    session = AGY_SESSION
    artifacts, path = _antigravity_transcript(
        child,
        session,
        [
            agy_user(0, "Keep answers concise across projects."),
            agy_planner(1, (agy_call("memory_read", {"ref": created.ref}),)),
        ],
    )
    _issue_antigravity_ticket(child, path, artifacts, 2, tool="memory_read", arguments={"ref": created.ref})
    meta = _antigravity_meta(session, artifacts, 2)
    results: list[types.CallToolResult] = []

    async def ask() -> None:
        async with (
            stdio_client(_antigravity_params(child, "read-only"), errlog=child.stderr) as (read_stream, write_stream),
            ClientSession(read_stream, write_stream) as session_client,
        ):
            await session_client.initialize()
            results.append(await session_client.call_tool("memory_read", {"ref": created.ref}, meta=meta))

    with anyio.fail_after(ENGINE_TURN_TIMEOUT):
        async with anyio.create_task_group() as tasks:
            tasks.start_soon(ask)
            tasks.start_soon(ask)
    assert len(captured_children) == 2
    assert all(not process.is_running() for process in captured_children)
    assert len(results) == 2
    assert len([result for result in results if result.isError is False]) == 1
    failure = next(result for result in results if result.isError is True)
    assert _text(failure) == f"Error: {ANTIGRAVITY_SOURCE_UNAVAILABLE}"
