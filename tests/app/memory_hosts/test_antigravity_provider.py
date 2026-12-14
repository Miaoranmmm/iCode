# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.

"""Antigravity resolves each request from its own single-use ticket and call anchor."""

from __future__ import annotations

import asyncio
import os
from collections.abc import Mapping
from dataclasses import dataclass, replace
from pathlib import Path

import pytest

from chrys.app.memory_hosts.antigravity import provider as provider_module
from chrys.app.memory_hosts.antigravity.conversation import AnchorClock, AnchoredView
from chrys.app.memory_hosts.antigravity.provider import AntigravityProvider
from chrys.app.memory_hosts.antigravity.registry import AntigravityRegistry, CallTicket, canonical_args_digest
from chrys.app.memory_hosts.context import (
    ANTIGRAVITY_INSTRUCTIONS,
    ANTIGRAVITY_READ_ONLY_INSTRUCTIONS,
    ANTIGRAVITY_SOURCE_UNAVAILABLE,
    ANTIGRAVITY_WORKSPACE_UNAVAILABLE,
    HostPolicyProvider,
    VerifiedToolContextProvider,
    WriteContext,
)
from chrys.app.memory_hosts.host_process import HostKey, ProcessInfo
from chrys.app.memory_hosts.mcp_server import MemoryTools, create_server
from chrys.service.memory.project import bind_project
from chrys.service.memory.storage.file_store import FileMemoryStore
from chrys.service.memory.storage.store import (
    GLOBAL_SCOPE,
    MemoryEntryDraft,
    MemoryOperationError,
    UserQuote,
)
from chrys.service.memory.verification import ConversationView
from tests.app.memory_hosts.test_antigravity_conversation import (
    SERVER,
    SESSION,
    Transcript,
    append_rows,
    call,
    generic,
    planner,
    user,
    write_rows,
)

SESSION_B = "22222222-2222-4222-8222-222222222222"
HOST = HostKey(10, 1_700_000)


@dataclass
class Tree:
    records: dict[int, ProcessInfo | None]

    def inspect(self, pid: int) -> ProcessInfo | None:
        return self.records.get(pid)


def _process(pid: int, ppid: int, exe: str, started: int = 1_700_000) -> ProcessInfo:
    return ProcessInfo(pid, ppid, exe, started, (exe,))


def live_tree() -> Tree:
    return Tree({os.getpid(): _process(os.getpid(), 10, "python"), 10: _process(10, 0, "/fixtures/agy")})


@dataclass
class Harness:
    root: Path
    workspace: Path
    transcript: Transcript
    registry: AntigravityRegistry
    tree: Tree
    provider: AntigravityProvider

    def issue(
        self,
        step: int,
        *,
        tool: str = "memory_read",
        arguments: object | None = None,
        session: str = SESSION,
        root: str | None = None,
        project: str | None = "__workspace__",
        artifacts: Path | None = None,
        transcript: Transcript | None = None,
        allow_global: bool = False,
    ) -> CallTicket:
        host = self.provider.host
        assert host is not None
        source = transcript or self.transcript
        ticket = CallTicket(
            host,
            session,
            root or session,
            str(artifacts or source.artifacts),
            str(source.path),
            str(self.workspace) if project == "__workspace__" else project,
            step,
            SERVER,
            tool,
            canonical_args_digest(arguments or {}),
            allow_global,
        )
        self.registry.issue_ticket(self.tree, ticket)
        return ticket


def meta(session: str, step: int, artifacts: Path, *, token: str | None = None) -> dict[str, object]:
    return {
        "antigravity.google/conversation_id": session,
        "antigravity.google/root_conversation_id": session,
        "antigravity.google/artifacts_dir": str(artifacts),
        "progressToken": token if token is not None else f"trajectory:{step}",
    }


@pytest.fixture
def harness(tmp_path: Path) -> Harness:
    artifacts = tmp_path / "artifacts"
    path = artifacts / ".system_generated" / "logs" / "transcript_full.jsonl"
    path.parent.mkdir(parents=True)
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    write_rows(path, [user(0, "Use the workspace formatter."), planner(1, (call(),))])
    tree = live_tree()
    registry = AntigravityRegistry(tmp_path / "memory")
    return Harness(
        tmp_path, workspace, Transcript(artifacts, path), registry, tree, AntigravityProvider(registry, tree)
    )


def project_scope(context: object) -> object | None:
    scopes = context.scopes if hasattr(context, "scopes") else context.writable
    return next((scope for scope in scopes if scope.scope == "project"), None)


def _assert_source_error(
    error: pytest.ExceptionInfo[MemoryOperationError], message: str = ANTIGRAVITY_SOURCE_UNAVAILABLE
) -> None:
    assert error.value.kind == "memory_store_unavailable"
    assert error.value.message == message


def test_the_provider_is_the_verified_tool_and_host_policy_provider(harness: Harness) -> None:
    assert isinstance(harness.provider, VerifiedToolContextProvider)
    assert isinstance(harness.provider, HostPolicyProvider)
    assert harness.provider.instructions("read-write") == ANTIGRAVITY_INSTRUCTIONS
    assert harness.provider.instructions("read-only") == ANTIGRAVITY_READ_ONLY_INSTRUCTIONS
    assert harness.provider.source_unavailable_message() == ANTIGRAVITY_SOURCE_UNAVAILABLE
    store = FileMemoryStore(harness.root / "memory")
    assert create_server(store, "read-write", harness.provider).instructions == ANTIGRAVITY_INSTRUCTIONS
    assert create_server(store, "read-only", harness.provider).instructions == ANTIGRAVITY_READ_ONLY_INSTRUCTIONS


async def test_absent_metadata_reads_nothing_and_never_writes(harness: Harness) -> None:
    reading = await harness.provider.read_tool_context("memory_read", {}, None)
    assert reading.scopes == () and reading.session_id is None
    with pytest.raises(MemoryOperationError) as failure:
        await harness.provider.write_tool_context("memory_save", {}, None)
    _assert_source_error(failure)


@pytest.mark.parametrize(
    "metadata",
    [
        {},
        {"antigravity.google/conversation_id": SESSION},
        {"antigravity.google/conversation_id": SESSION, "antigravity.google/root_conversation_id": SESSION},
        {
            "antigravity.google/conversation_id": SESSION,
            "antigravity.google/root_conversation_id": SESSION,
            "antigravity.google/artifacts_dir": "/tmp",
            "progressToken": "no-step",
        },
        {
            "antigravity.google/conversation_id": SESSION,
            "antigravity.google/root_conversation_id": SESSION,
            "antigravity.google/artifacts_dir": "/tmp",
            "progressToken": "trajectory:01",
        },
        {
            "antigravity.google/conversation_id": SESSION,
            "antigravity.google/root_conversation_id": SESSION,
            "antigravity.google/artifacts_dir": "/tmp",
            "progressToken": ":1",
        },
        {
            "antigravity.google/conversation_id": SESSION,
            "antigravity.google/root_conversation_id": SESSION,
            "antigravity.google/artifacts_dir": 3,
            "progressToken": "trajectory:1",
        },
    ],
)
async def test_malformed_metadata_is_rejected_before_any_work(harness: Harness, metadata: Mapping[str, object]) -> None:
    for read in (True, False):
        with pytest.raises(MemoryOperationError) as failure:
            if read:
                await harness.provider.read_tool_context("memory_read", {}, metadata)
            else:
                await harness.provider.write_tool_context("memory_save", {}, metadata)
        _assert_source_error(failure)


async def test_read_binds_the_ticket_workspace_and_reports_the_conversation(harness: Harness) -> None:
    harness.issue(2)
    reading = await harness.provider.read_tool_context(
        "memory_read", {}, meta(SESSION, 2, harness.transcript.artifacts)
    )
    assert project_scope(reading) == await asyncio.to_thread(bind_project, str(harness.workspace))
    assert reading.session_id == SESSION
    # A consumed ticket cannot be replayed.
    with pytest.raises(MemoryOperationError) as failure:
        await harness.provider.read_tool_context("memory_read", {}, meta(SESSION, 2, harness.transcript.artifacts))
    _assert_source_error(failure)


async def test_write_builds_only_the_view_before_the_anchor(harness: Harness) -> None:
    arguments: dict[str, object] = {}
    write_rows(
        harness.transcript.path,
        [
            user(0, "Use the workspace formatter."),
            planner(1, (call(arguments={}),)),
            generic(2, "Earlier tool output."),
            planner(3, (call(tool="memory_save", arguments=arguments), call(tool="memory_save", arguments=arguments))),
        ],
    )
    harness.issue(4, tool="memory_save", arguments=arguments)
    writing = await harness.provider.write_tool_context(
        "memory_save", arguments, meta(SESSION, 4, harness.transcript.artifacts)
    )
    assert project_scope(writing) == await asyncio.to_thread(bind_project, str(harness.workspace))
    assert [message.kind for message in writing.view.messages] == ["user", "tool_result"]
    assert writing.view.messages[1].attributes == (("tool", "memory_read"), ("args", "{}"))


async def test_a_delete_context_carries_a_host_ticket_bound_to_its_ref_and_version(harness: Harness) -> None:
    store = FileMemoryStore(harness.registry.root)
    scope = await asyncio.to_thread(bind_project, str(harness.workspace))
    stored = await store.create(
        scope,
        MemoryEntryDraft(
            title="Old rule", body="Remove it.", written_by="user", sources=(UserQuote("old words", "s"),)
        ),
    )
    arguments: dict[str, object] = {"ref": stored.ref, "version": stored.version, "confirm": True}
    write_rows(
        harness.transcript.path,
        [
            user(0, "Use the workspace formatter."),
            planner(1, (call(arguments={}),)),
            generic(2, "Earlier tool output."),
            planner(3, (call(tool="memory_delete", arguments=arguments),)),
        ],
    )
    harness.issue(4, tool="memory_delete", arguments=arguments)
    context = await harness.provider.write_tool_context(
        "memory_delete", arguments, meta(SESSION, 4, harness.transcript.artifacts)
    )

    assert context.host == "antigravity"
    assert context.delete_approval is not None
    assert (context.delete_approval.ref, context.delete_approval.version) == (stored.ref, stored.version)
    harness.issue(4, tool="memory_delete", arguments=arguments)
    result = await MemoryTools(store, "read-write", harness.provider).call(
        "memory_delete", arguments, meta(SESSION, 4, harness.transcript.artifacts)
    )
    assert context.delete_approval.user_confirmed is False
    assert result.isError is True
    assert len(await store.list_entries(scope)) == 1


async def test_two_conversations_in_one_provider_keep_their_own_workspace_and_session(
    harness: Harness, tmp_path: Path
) -> None:
    other_artifacts = tmp_path / "other-artifacts"
    other_path = other_artifacts / ".system_generated" / "logs" / "transcript_full.jsonl"
    other_path.parent.mkdir(parents=True)
    other_workspace = tmp_path / "other-workspace"
    other_workspace.mkdir()
    write_rows(other_path, [user(0, "Use the other linter."), planner(1, (call(),))])
    harness.issue(2)
    own = await harness.provider.read_tool_context("memory_read", {}, meta(SESSION, 2, harness.transcript.artifacts))
    reading = CallTicket(
        harness.provider.host or HOST,
        SESSION_B,
        SESSION_B,
        str(other_artifacts),
        str(other_path),
        str(other_workspace),
        2,
        SERVER,
        "memory_read",
        canonical_args_digest({}),
    )
    harness.registry.issue_ticket(harness.tree, reading)
    other = await harness.provider.read_tool_context("memory_read", {}, meta(SESSION_B, 2, other_artifacts))
    assert own.session_id == SESSION and other.session_id == SESSION_B
    assert project_scope(own) != project_scope(other)
    assert project_scope(other) == await asyncio.to_thread(bind_project, str(other_workspace))
    assert (await harness.provider.read_tool_context("memory_read", {}, None)).scopes == ()


async def test_the_same_conversation_and_step_can_only_be_admitted_once(harness: Harness) -> None:
    harness.issue(2)
    payload = meta(SESSION, 2, harness.transcript.artifacts)
    results = await asyncio.gather(
        harness.provider.read_tool_context("memory_read", {}, payload),
        harness.provider.read_tool_context("memory_read", {}, payload),
        return_exceptions=True,
    )
    successes = [result for result in results if not isinstance(result, BaseException)]
    failures = [result for result in results if isinstance(result, BaseException)]
    assert len(successes) == 1 and len(failures) == 1
    assert isinstance(failures[0], MemoryOperationError)
    assert failures[0].message == ANTIGRAVITY_SOURCE_UNAVAILABLE


async def test_a_ticket_is_bound_to_its_tool_and_arguments_but_survives_a_wrong_attempt(harness: Harness) -> None:
    harness.issue(2)
    payload = meta(SESSION, 2, harness.transcript.artifacts)
    with pytest.raises(MemoryOperationError):
        await harness.provider.write_tool_context("memory_save", {}, payload)
    with pytest.raises(MemoryOperationError):
        await harness.provider.read_tool_context("memory_read", {"ref": "global:123456789abc"}, payload)
    reading = await harness.provider.read_tool_context("memory_read", {}, payload)
    assert reading.session_id == SESSION


async def test_a_sub_agent_reads_its_own_workspace_but_can_never_write(harness: Harness) -> None:
    harness.issue(2, session="sub-session", root=SESSION)
    payload = meta("sub-session", 2, harness.transcript.artifacts)
    with pytest.raises(MemoryOperationError) as failure:
        await harness.provider.write_tool_context("memory_save", {}, payload)
    _assert_source_error(failure)
    assert (await harness.provider.read_tool_context("memory_read", {}, payload)).session_id == "sub-session"


async def test_a_workspace_deleted_before_the_call_fails_as_workspace_unavailable(harness: Harness) -> None:
    harness.issue(2)
    payload = meta(SESSION, 2, harness.transcript.artifacts)
    harness.workspace.rmdir()
    with pytest.raises(MemoryOperationError) as failure:
        await harness.provider.read_tool_context("memory_read", {}, payload)
    _assert_source_error(failure, ANTIGRAVITY_WORKSPACE_UNAVAILABLE)


async def test_a_workspace_deleted_after_the_wait_is_rechecked_before_returning(
    harness: Harness, monkeypatch: pytest.MonkeyPatch
) -> None:
    harness.issue(2, tool="memory_save")
    workspace = harness.workspace

    def vanished(ticket: CallTicket, *, clock: AnchorClock | None = None) -> AnchoredView:
        workspace.rmdir()
        return AnchoredView(ConversationView((), SESSION), (0, 0, 0, 0))

    monkeypatch.setattr(provider_module, "build_anchored_view", vanished)
    with pytest.raises(MemoryOperationError) as failure:
        await harness.provider.write_tool_context("memory_save", {}, meta(SESSION, 2, harness.transcript.artifacts))
    _assert_source_error(failure, ANTIGRAVITY_WORKSPACE_UNAVAILABLE)


async def test_a_host_that_died_after_the_wait_is_rechecked_before_returning(
    harness: Harness, monkeypatch: pytest.MonkeyPatch
) -> None:
    harness.issue(2, tool="memory_save")

    def report_other_story(ticket: CallTicket, *, clock: AnchorClock | None = None) -> AnchoredView:
        harness.tree.records[HOST.pid] = replace(_process(HOST.pid, 0, "/fixtures/agy"), started_us=1)
        return AnchoredView(ConversationView((), SESSION), (0, 0, 0, 0))

    monkeypatch.setattr(provider_module, "build_anchored_view", report_other_story)
    with pytest.raises(MemoryOperationError) as failure:
        await harness.provider.write_tool_context("memory_save", {}, meta(SESSION, 2, harness.transcript.artifacts))
    _assert_source_error(failure)


async def test_a_transcript_rewritten_while_the_view_is_built_is_refused(
    harness: Harness, monkeypatch: pytest.MonkeyPatch
) -> None:
    arguments: dict[str, object] = {}
    write_rows(
        harness.transcript.path,
        [user(0, "Use the workspace formatter."), planner(1, (call(tool="memory_save", arguments=arguments),))],
    )
    harness.issue(2, tool="memory_save", arguments=arguments)
    original = provider_module.build_anchored_view

    def rewritten(ticket: CallTicket, *, clock: AnchorClock | None = None) -> AnchoredView:
        anchored = original(ticket, clock=clock)
        append_rows(harness.transcript.path, [generic(2, "Rewritten result.")])
        return anchored

    monkeypatch.setattr(provider_module, "build_anchored_view", rewritten)
    with pytest.raises(MemoryOperationError) as failure:
        await harness.provider.write_tool_context(
            "memory_save", arguments, meta(SESSION, 2, harness.transcript.artifacts)
        )
    _assert_source_error(failure)


async def test_a_transcript_rewritten_after_the_wait_is_refused(
    harness: Harness, monkeypatch: pytest.MonkeyPatch
) -> None:
    arguments: dict[str, object] = {}
    write_rows(
        harness.transcript.path,
        [user(0, "Use the workspace formatter."), planner(1, (call(tool="memory_save", arguments=arguments),))],
    )
    harness.issue(2, tool="memory_save", arguments=arguments)
    original = AntigravityProvider._recheck

    def recheck_then_rewrite(self: AntigravityProvider, ticket: CallTicket) -> None:
        original(self, ticket)
        append_rows(harness.transcript.path, [generic(2, "Late result.")])

    monkeypatch.setattr(AntigravityProvider, "_recheck", recheck_then_rewrite)
    with pytest.raises(MemoryOperationError) as failure:
        await harness.provider.write_tool_context(
            "memory_save", arguments, meta(SESSION, 2, harness.transcript.artifacts)
        )
    _assert_source_error(failure)


async def test_meta_artifacts_directory_must_match_the_ticket(harness: Harness, tmp_path: Path) -> None:
    harness.issue(2)
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    with pytest.raises(MemoryOperationError) as failure:
        await harness.provider.read_tool_context("memory_read", {}, meta(SESSION, 2, elsewhere))
    _assert_source_error(failure)
    # A refused attempt leaves the ticket for the request that agrees with it.
    reading = await harness.provider.read_tool_context(
        "memory_read", {}, meta(SESSION, 2, harness.transcript.artifacts)
    )
    assert reading.session_id == SESSION


async def test_without_a_workspace_only_an_explicit_global_scope_can_be_saved(harness: Harness) -> None:
    write_rows(
        harness.transcript.path,
        [user(0, "Remember the linter."), planner(1, (call(tool="memory_save", arguments={}),))],
    )
    harness.issue(2, tool="memory_save", project=None, allow_global=True)
    writing = await harness.provider.write_tool_context(
        "memory_save", {}, meta(SESSION, 2, harness.transcript.artifacts)
    )
    assert isinstance(writing, WriteContext) and project_scope(writing) is None

    store = FileMemoryStore(harness.root / "memory")
    tools = MemoryTools(store, "read-write", harness.provider)
    global_arguments = {
        "title": "Use the linter",
        "body": "Use the workspace linter.",
        "scope": "global",
        "sources": [{"text": "Remember the linter.", "session": SESSION}],
    }
    append_rows(
        harness.transcript.path,
        [generic(2, "Saved."), planner(3, (call(tool="memory_save", arguments=global_arguments),))],
    )
    harness.issue(4, tool="memory_save", project=None, arguments=global_arguments, allow_global=True)
    saved = await tools.call("memory_save", global_arguments, meta(SESSION, 4, harness.transcript.artifacts))
    assert saved.isError is False
    assert len(await store.list_entries(GLOBAL_SCOPE)) == 1

    project_arguments = {key: value for key, value in global_arguments.items() if key != "scope"}
    append_rows(
        harness.transcript.path,
        [
            generic(4, "Saved."),
            user(5, "Remember it for this project."),
            planner(6, (call(tool="memory_save", arguments=project_arguments),)),
        ],
    )
    harness.issue(7, tool="memory_save", project=None, arguments=project_arguments)
    rejected = await tools.call("memory_save", project_arguments, meta(SESSION, 7, harness.transcript.artifacts))
    assert rejected.isError is True


async def test_a_missing_workspace_without_host_authorization_is_not_global(harness: Harness) -> None:
    write_rows(
        harness.transcript.path,
        [user(0, "Remember the linter."), planner(1, (call(tool="memory_save", arguments={}),))],
    )
    harness.issue(2, tool="memory_save", project=None)
    with pytest.raises(MemoryOperationError) as failure:
        await harness.provider.write_tool_context("memory_save", {}, meta(SESSION, 2, harness.transcript.artifacts))
    assert failure.value.kind == "memory_store_unavailable"


async def test_rewind_during_scope_lock_acquisition_rejects_the_commit(
    harness: Harness, monkeypatch: pytest.MonkeyPatch
) -> None:
    from contextlib import contextmanager

    from chrys.service.memory.storage import file_store

    store = FileMemoryStore(harness.registry.root)
    arguments = {
        "title": "Formatter",
        "body": "Use the formatter.",
        "sources": [{"text": "Use the workspace formatter.", "session": SESSION}],
    }
    write_rows(
        harness.transcript.path,
        [user(0, "Use the workspace formatter."), planner(1, (call(tool="memory_save", arguments=arguments),))],
    )
    harness.issue(2, tool="memory_save", arguments=arguments)
    original = file_store.scope_locks

    @contextmanager
    def rewind(root, scopes):
        with original(root, scopes):
            write_rows(harness.transcript.path, [user(0, "A different branch.")])
            yield

    monkeypatch.setattr(file_store, "scope_locks", rewind)
    result = await MemoryTools(store, "read-write", harness.provider).call(
        "memory_save", arguments, meta(SESSION, 2, harness.transcript.artifacts)
    )
    assert result.isError is True
    scope = await asyncio.to_thread(bind_project, str(harness.workspace))
    assert await store.list_entries(scope) == []


async def test_project_rebinding_during_scope_lock_rejects_commit(
    harness: Harness, monkeypatch: pytest.MonkeyPatch
) -> None:
    from contextlib import contextmanager

    from chrys.app.memory_hosts.antigravity import provider
    from chrys.service.memory.storage import file_store
    from chrys.service.memory.storage.store import MemoryScope

    store = FileMemoryStore(harness.registry.root)
    arguments = {
        "title": "Formatter",
        "body": "Use the formatter.",
        "sources": [{"text": "Use the workspace formatter.", "session": SESSION}],
    }
    write_rows(
        harness.transcript.path,
        [user(0, "Use the workspace formatter."), planner(1, (call(tool="memory_save", arguments=arguments),))],
    )
    harness.issue(2, tool="memory_save", arguments=arguments)
    original = file_store.scope_locks
    scope = await asyncio.to_thread(bind_project, str(harness.workspace))

    @contextmanager
    def rebind(root, scopes):
        with original(root, scopes):
            monkeypatch.setattr(provider, "bind_project", lambda directory: MemoryScope("project", "fedcba9876543210"))
            yield

    monkeypatch.setattr(file_store, "scope_locks", rebind)
    result = await MemoryTools(store, "read-write", harness.provider).call(
        "memory_save", arguments, meta(SESSION, 2, harness.transcript.artifacts)
    )
    assert result.isError is True
    assert await store.list_entries(scope) == []
