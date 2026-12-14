# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.

"""The shared four-tool boundary, independent of a host."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path

import pytest
from mcp.types import CallToolResult, TextContent

from chrys.app.memory_hosts.context import (
    ANTIGRAVITY_INSTRUCTIONS,
    ANTIGRAVITY_READ_ONLY_INSTRUCTIONS,
    ANTIGRAVITY_READ_ONLY_REASON,
    ANTIGRAVITY_SOURCE_UNAVAILABLE,
    ReadContext,
    WriteContext,
)
from chrys.app.memory_hosts.mcp_server import MemoryTools, create_server
from chrys.app.memory_hosts.schemas import decode_request, tool_definitions
from chrys.service.memory.operations import DeleteApproval, SaveRequest
from chrys.service.memory.storage.file_store import FileMemoryStore
from chrys.service.memory.storage.store import (
    GLOBAL_SCOPE,
    MemoryEntryDraft,
    MemoryOperationError,
    MemoryScope,
    StoredMemory,
    UserQuote,
)
from chrys.service.memory.verification import ConversationView, SourceMessage

PROJECT = MemoryScope("project", "0123456789abcdef")
VIEW = ConversationView(
    (SourceMessage("full-session-id", 3, ('Use SQLite.\nKeep "quotes".',), item="u1"),), "full-session-id"
)


@dataclass
class Context:
    view: ConversationView = VIEW
    project: MemoryScope | None = PROJECT
    scopes: tuple[MemoryScope, ...] | None = None
    error: Exception | None = None
    reads: list[Mapping[str, object] | None] = field(default_factory=list)
    writes: list[Mapping[str, object] | None] = field(default_factory=list)
    host: str = ""
    approval: DeleteApproval | None = None

    def _scopes(self) -> tuple[MemoryScope, ...]:
        if self.scopes is not None:
            return self.scopes
        return (self.project, GLOBAL_SCOPE) if self.project is not None else (GLOBAL_SCOPE,)

    async def read_context(self, metadata: Mapping[str, object] | None) -> ReadContext:
        self.reads.append(metadata)
        if self.error is not None:
            raise self.error
        return ReadContext(self._scopes())

    async def write_context(self, metadata: Mapping[str, object] | None) -> WriteContext:
        self.writes.append(metadata)
        if self.error is not None:
            raise self.error
        return WriteContext(self._scopes(), self.view, host=self.host, delete_approval=self.approval)


def text(result: CallToolResult) -> str:
    assert len(result.content) == 1
    block = result.content[0]
    assert isinstance(block, TextContent)
    return block.text


def arguments() -> dict[str, object]:
    return {
        "title": "Use SQLite",
        "body": "Use SQLite locally.",
        "sources": [{"text": 'Use SQLite.\nKeep "quotes".', "session": "full-session-id"}],
    }


@pytest.fixture
def store(tmp_path: Path) -> FileMemoryStore:
    return FileMemoryStore(tmp_path / "memory")


async def test_save_read_search_delete_roundtrip(store: FileMemoryStore) -> None:
    context = Context()
    tools = MemoryTools(store, "read-write", context)
    meta = {"claudecode/toolUseId": "call-1"}
    saved = await tools.call("memory_save", arguments(), meta)
    assert saved.isError is False
    entries = await store.list_entries(PROJECT)
    assert len(entries) == 1
    stored = entries[0]
    assert stored.entry.sources == (UserQuote('Use SQLite.\nKeep "quotes".', "full-session-id", item="u1"),)
    read = await tools.call("memory_read", {"ref": stored.entry.ref}, meta)
    assert read.isError is False
    assert r'"Use SQLite.\nKeep \"quotes\"."' in text(read)
    search = await tools.call("memory_search", {"query": "SQLite"}, None)
    assert stored.entry.ref in text(search)
    context.approval = DeleteApproval(stored.entry.ref, stored.version, "host-ticket", user_confirmed=True)
    deleted = await tools.call(
        "memory_delete", {"ref": stored.entry.ref, "version": stored.version, "confirm": True}, meta
    )
    assert deleted.isError is False
    assert text(deleted).startswith("Deleted ")
    assert await store.list_entries(PROJECT) == []
    assert context.reads == [meta, None]
    assert context.writes == [meta, meta]


async def test_delete_needs_explicit_confirmation(store: FileMemoryStore) -> None:
    saved = await store.create(PROJECT, MemoryEntryDraft("T", "Body", "model", sources=(UserQuote("words", "s"),)))
    result = await MemoryTools(store, "read-write", Context()).call(
        "memory_delete", {"ref": saved.ref, "version": saved.version, "confirm": False}, None
    )
    assert result.isError is True
    assert "confirm=true" in text(result)
    assert len(await store.list_entries(PROJECT)) == 1


async def test_delete_without_a_host_ticket_is_rejected_even_when_the_model_confirms(
    store: FileMemoryStore,
) -> None:
    saved = await store.create(PROJECT, MemoryEntryDraft("T", "Body", "model", sources=(UserQuote("words", "s"),)))
    result = await MemoryTools(store, "read-write", Context()).call(
        "memory_delete", {"ref": saved.ref, "version": saved.version, "confirm": True}, None
    )

    assert result.isError is True
    assert "approval" in text(result)
    assert len(await store.list_entries(PROJECT)) == 1


async def test_a_host_approved_delete_is_accepted(store: FileMemoryStore) -> None:
    saved = await store.create(PROJECT, MemoryEntryDraft("T", "Body", "model", sources=(UserQuote("words", "s"),)))
    context = Context(approval=DeleteApproval(saved.ref, saved.version, "host-ticket", user_confirmed=True))
    result = await MemoryTools(store, "read-write", context).call(
        "memory_delete", {"ref": saved.ref, "version": saved.version, "confirm": True}, None
    )

    assert result.isError is False
    assert await store.list_entries(PROJECT) == []


@pytest.mark.parametrize("tool", ["memory_save", "memory_delete"])
async def test_read_only_forgery_never_resolves_source_or_writes(store: FileMemoryStore, tool: str) -> None:
    context = Context(error=RuntimeError("private /secret/path"))
    result = await MemoryTools(store, "read-only", context).call(tool, None, {})
    assert result.isError is True
    assert text(result) == "Error: " + ANTIGRAVITY_READ_ONLY_REASON
    assert context.reads == context.writes == []
    assert not store._root.exists()


async def test_empty_permission_never_leaks_global(store: FileMemoryStore) -> None:
    await store.create(GLOBAL_SCOPE, MemoryEntryDraft("Global", "Global body", "user", sources=(UserQuote("g", "s"),)))
    tools = MemoryTools(store, "read-write", Context(scopes=()))
    search = await tools.call("memory_search", {"query": "Global"}, None)
    assert search.isError is False
    assert "No matches" in text(search)
    read = await tools.call("memory_read", {"ref": "global:123456789abc"}, None)
    assert read.isError is True
    assert "No memory entry" in text(read)


@pytest.mark.parametrize(
    ("name", "bad", "problem"),
    [
        ("memory_read", {"ref": None}, "ref is required"),
        ("memory_read", {"ref": "global:123456789abc", "item": "fake"}, "Unknown argument 'item'"),
        ("memory_search", {"query": "", "scope": None}, "scope must be project, global or all"),
        ("memory_search", {"query": 1}, "query must be text"),
        ("memory_delete", {"ref": "r", "version": "v", "confirm": "yes"}, "Deleting memory needs confirm=true"),
        ("memory_save", {**arguments(), "sources": []}, "sources must be a nonempty array"),
        ("memory_save", {**arguments(), "sources": None}, "sources must be a nonempty array"),
        (
            "memory_save",
            {**arguments(), "sources": [{"text": "x", "at": "now", "session": "s"}]},
            "sources[0] has an unknown field 'at'",
        ),
        (
            "memory_save",
            {**arguments(), "sources": [{"text": "x", "session": None}]},
            "sources[0].session must be non-empty text",
        ),
        ("memory_save", {**arguments(), "title": "two\nlines"}, "title must be one line"),
        ("memory_save", {**arguments(), "title": "x" * 81}, "title is over 80 characters"),
        ("memory_save", {**arguments(), "body": "x" * 1501}, "body is over 1500 characters"),
        ("memory_save", {**arguments(), "scope": "all"}, "scope must be project or global"),
        ("memory_save", {**arguments(), "pinned": "yes"}, "pinned must be true or false"),
        ("memory_save", {**arguments(), "ref": "global:123456789abc"}, "ref needs version"),
        ("memory_save", {**arguments(), "version": "v"}, "version needs ref"),
        ("memory_save", {**arguments(), "written_by": "user"}, "Unknown argument 'written_by'"),
    ],
)
async def test_strict_decode_rejects_before_source(
    store: FileMemoryStore, name: str, bad: object, problem: str
) -> None:
    context = Context()
    result = await MemoryTools(store, "read-write", context).call(name, bad, None)
    assert result.isError is True
    assert problem in text(result)
    assert context.reads == context.writes == []


def test_omitted_sources_are_distinct_and_the_claim_is_exact() -> None:
    decoded = decode_request("memory_save", {"title": "x", "body": "y"})
    assert isinstance(decoded, SaveRequest)
    assert decoded.sources is None
    decoded = decode_request(
        "memory_save", {**arguments(), "sources": [{"text": "x", "session": "full", "item": "u1"}]}
    )
    assert isinstance(decoded, SaveRequest)
    assert decoded.sources is not None
    claim = decoded.sources[0]
    assert (claim.field, claim.text, claim.session, claim.item) == ("sources[0]", "x", "full", "u1")


async def test_new_entry_needs_sources_and_missing_quote_is_a_store_error(store: FileMemoryStore) -> None:
    context = Context()
    tools = MemoryTools(store, "read-write", context)
    missing = await tools.call("memory_save", {"title": "x", "body": "y"}, None)
    assert text(missing).startswith("Error:")
    assert "sources" in text(missing)
    not_said = await tools.call("memory_save", {**arguments(), "sources": [{"text": "not said", "session": "s"}]}, None)
    assert not_said.isError is True
    assert "not in the given session" in text(not_said)


async def test_ambiguous_quote_names_visible_ids_and_accepts_item(store: FileMemoryStore) -> None:
    ambiguous_view = ConversationView(
        (SourceMessage("s", 1, ("same",), item="a"), SourceMessage("s", 2, ("same",), item="b")), "s"
    )
    tools = MemoryTools(store, "read-write", Context(view=ambiguous_view))
    ambiguous = await tools.call("memory_save", {**arguments(), "sources": [{"text": "same", "session": "s"}]}, None)
    assert ambiguous.isError is True
    assert "matches more than one user message" in text(ambiguous)
    assert "a" in text(ambiguous) and "b" in text(ambiguous)
    assert "candidate" not in text(ambiguous)
    resolved = await tools.call(
        "memory_save", {**arguments(), "sources": [{"text": "same", "session": "s", "item": "b"}]}, None
    )
    assert resolved.isError is False


async def test_write_after_read_uses_version_and_keeps_sources(store: FileMemoryStore) -> None:
    context = Context()
    tools = MemoryTools(store, "read-write", context)
    await tools.call("memory_save", arguments(), {})
    entry = (await store.list_entries(PROJECT))[0]
    conflict = await tools.call("memory_save", {**arguments(), "ref": entry.entry.ref, "version": "stale"}, {})
    assert "changed since it was read" in text(conflict)
    context.view = ConversationView(
        (*VIEW.messages, SourceMessage("full-session-id", 4, ("Rename the rule.",), item="u2")), "full-session-id"
    )
    renamed = await tools.call(
        "memory_save",
        {
            "title": "Renamed",
            "body": "Body",
            "ref": entry.entry.ref,
            "version": entry.version,
            "sources": [{"text": "Rename the rule.", "session": "full-session-id", "item": "u2"}],
        },
        {},
    )
    assert renamed.isError is False
    stored = await store.get(PROJECT, entry.entry.ref)
    assert stored.entry.title == "Renamed"
    assert stored.entry.sources[:-1] == entry.entry.sources
    assert stored.entry.sources[-1].text == "Rename the rule."
    assert stored.version != entry.version


async def test_source_conversion_is_narrow_and_unexpected_errors_are_fixed(store: FileMemoryStore) -> None:
    invalid = Context(error=MemoryOperationError("memory_invalid_input", "bad view /private/path"))
    result = await MemoryTools(store, "read-write", invalid).call("memory_save", arguments(), None)
    assert result.isError is True
    assert text(result) == "Error: " + ANTIGRAVITY_SOURCE_UNAVAILABLE
    assert "/private/path" not in text(result)
    for name, args in (("memory_read", {"ref": "x"}), ("memory_save", arguments())):
        result = await MemoryTools(store, "read-write", Context(error=RuntimeError("private path"))).call(
            name, args, {}
        )
        assert text(result) == "Error: Memory operation failed. Try again later."
        assert result.isError is True
    unknown = await MemoryTools(store, "read-write", Context()).call("unknown", {}, None)
    assert text(unknown) == "Error: Unknown memory tool 'unknown'."
    assert unknown.isError is True


class CursorStore(FileMemoryStore):
    def __init__(self, root: Path) -> None:
        super().__init__(root)
        self.received: tuple[tuple[MemoryScope, ...], str, str | None] | None = None

    async def search(
        self, scopes: tuple[MemoryScope, ...], query: str, cursor: str | None = None
    ) -> tuple[list[StoredMemory], str | None]:
        self.received = (scopes, query, cursor)
        entries = [item for scope in scopes for item in await self.list_entries(scope)]
        return entries, 'next\n"opaque"'


async def test_cursor_is_opaque_and_empty_query_is_allowed(tmp_path: Path) -> None:
    store = CursorStore(tmp_path / "memory")
    await store.create(GLOBAL_SCOPE, MemoryEntryDraft("Title", "Body", "user", sources=(UserQuote("words", "cli"),)))
    result = await MemoryTools(store, "read-only", Context(project=None)).call(
        "memory_search", {"query": "", "cursor": 'in\n"opaque"'}, None
    )
    assert result.isError is False
    assert store.received == ((GLOBAL_SCOPE,), "", 'in\n"opaque"')
    assert r"next\n\"opaque\"" in text(result)


def test_schemas_are_closed_and_instructions_match_antigravity_modes(store: FileMemoryStore) -> None:
    writable = tool_definitions(writable=True)
    assert [tool.name for tool in writable] == [
        "memory_search",
        "memory_read",
        "memory_save",
        "memory_delete",
    ]
    assert [tool.name for tool in tool_definitions(writable=False)] == ["memory_search", "memory_read"]
    save = next(tool for tool in writable if tool.name == "memory_save").inputSchema
    assert save["additionalProperties"] is False
    assert save["properties"]["sources"]["items"]["additionalProperties"] is False
    assert save["properties"]["sources"]["items"]["properties"]["text"]["maxLength"] == 500
    assert save["dependentRequired"] == {"ref": ["version"], "version": ["ref"]}
    assert save["required"] == ["title", "body"]
    delete = next(tool for tool in writable if tool.name == "memory_delete").inputSchema
    assert delete["required"] == ["ref", "version", "confirm"]
    assert create_server(store, "read-write", Context()).instructions == ANTIGRAVITY_INSTRUCTIONS
    assert create_server(store, "read-only", Context()).instructions == ANTIGRAVITY_READ_ONLY_INSTRUCTIONS


def test_schema_rejects_newlines_null_sources_and_missing_version() -> None:
    from jsonschema import Draft202012Validator

    schema = next(tool for tool in tool_definitions(writable=True) if tool.name == "memory_save").inputSchema
    validator = Draft202012Validator(schema)
    assert validator.is_valid(arguments())
    for changed in (
        {"title": "title\n"},
        {"title": "title\r"},
        {"applies_when": None},
        {"ref": "global:123456789abc"},
        {"version": "v"},
        {"sources": [{"text": "x", "session": None}]},
        {"cwd": "/tmp"},
    ):
        assert not validator.is_valid({**arguments(), **changed})


class FailedReadStore(FileMemoryStore):
    def __init__(self, root: Path, error: MemoryOperationError) -> None:
        super().__init__(root)
        self.error = error

    async def get(self, scope: MemoryScope, ref: str) -> StoredMemory:
        raise self.error


@pytest.mark.parametrize(
    "kind",
    [
        "memory_not_found",
        "memory_version_conflict",
        "memory_full",
        "memory_entry_invalid",
        "memory_store_unavailable",
        "memory_registry_unavailable",
    ],
)
async def test_store_business_errors_retain_their_rendering(tmp_path: Path, kind: str) -> None:
    from chrys.service.memory.storage.store import MemoryErrorKind

    kinds: dict[str, MemoryErrorKind] = {name: name for name in (kind,)}
    store = FailedReadStore(tmp_path / "memory", MemoryOperationError(kinds[kind], "Fixed store diagnostic."))
    result = await MemoryTools(store, "read-only", Context()).call("memory_read", {"ref": "global:123456789abc"}, {})
    assert result.isError is True
    assert text(result) == "Error: Fixed store diagnostic."


def test_entrypoint_bootstrap_failure_is_a_fixed_stderr_diagnostic(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    from chrys.app.memory_hosts import mcp_server
    from chrys.orchestration.startup import RuntimeBootstrap

    def failed_bootstrap(
        *, configure_stdio: bool, apply_patches: bool, setup_telemetry: bool, project_root: Path | None
    ) -> RuntimeBootstrap:
        assert (configure_stdio, apply_patches, setup_telemetry, project_root) == (True, False, False, None)
        raise RuntimeError("private /absolute/config/path")

    monkeypatch.setattr(mcp_server, "bootstrap_runtime", failed_bootstrap)
    assert mcp_server.main(["--host", "antigravity", "--mode", "read-only"]) == 1
    captured = capsys.readouterr()
    assert captured.out == ""
    assert captured.err == "Memory MCP server could not start.\n"
