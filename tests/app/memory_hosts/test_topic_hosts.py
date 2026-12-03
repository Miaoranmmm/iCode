# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.

"""Topic-aware host delivery and compacted-session recall use only isolated fakes."""

from __future__ import annotations

import io
import json
from dataclasses import replace
from pathlib import Path
from types import ModuleType

import pytest
from mcp.types import ListToolsRequest

from chrys.app.memory_hosts.claude_code import hook, in_use
from chrys.app.memory_hosts.claude_code import registry as registry_module
from chrys.app.memory_hosts.claude_code.registry import DeliveryState, Registry
from chrys.app.memory_hosts.mcp_server import MemoryTools, create_server
from chrys.service.memory.operations import MemoryReader
from chrys.service.memory.storage.file_store import FileMemoryStore
from chrys.service.memory.storage.store import GLOBAL_SCOPE, MemoryEntryDraft, MemoryScope, Quote
from chrys.service.memory.usage import UsageLog, UsageRecord
from tests.app.memory_hosts.test_hook import KEY, Harness, Tree
from tests.app.memory_hosts.test_mcp import Context, text
from tests.support.secure_files import plant_owner_only_bytes

PROJECT = MemoryScope("project", "0123456789abcdef")


def _call(ref: str, *, name: str = "mcp__memory__memory_read") -> dict[str, object]:
    return {"type": "tool_use", "name": name, "input": {"ref": ref}}


def _assistant(*blocks: dict[str, object]) -> dict[str, object]:
    return {"type": "assistant", "message": {"role": "assistant", "content": list(blocks)}}


def _transcript(path: Path, *records: dict[str, object]) -> None:
    plant_owner_only_bytes(path, ("\n".join(json.dumps(record) for record in records) + "\n").encode("utf-8"))


def _draft(title: str, topic: str | None = None) -> MemoryEntryDraft:
    return MemoryEntryDraft("intent", title, title, "model", quotes=(Quote(title, "message", "s"),), topic=topic)


def test_transcript_filters_bytes_skips_broken_lines_and_keeps_latest_read_order(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / "transcript.jsonl"
    a, b, c = (f"global:{index:012x}" for index in range(1, 4))
    rows = [
        _assistant(_call(a), _call(b)),
        {"type": "user", "message": {"role": "user", "content": [_call(c)]}},
        _assistant({"type": "text", "text": c + " memory_read"}),
        _assistant(_call(c, name="memory_save")),
        {**_assistant(_call(c)), "isSidechain": True},
        _assistant(_call(a)),
    ]
    lines = [(json.dumps(row) + "\n").encode("utf-8") for row in rows]
    lines.insert(1, b"{broken memory_read\n")
    irrelevant = b"malformed but not a matching tool line\n"
    lines.insert(2, irrelevant)
    lines.append(b'{"type":"assistant","memory_read":')
    plant_owner_only_bytes(path, b"".join(lines))
    parsed: list[bytes] = []
    parser = ModuleType("json")

    def loads(raw: bytes) -> object:
        parsed.append(raw)
        return json.loads(raw)

    parser.loads = loads
    monkeypatch.setattr(in_use, "json", parser)
    diagnostic = io.StringIO()
    assert in_use.read_memory_refs(path, diagnostic) == (a, b)
    assert diagnostic.getvalue() == ""
    assert irrelevant.rstrip(b"\n") not in parsed
    assert parsed[1] == b"{broken memory_read"
    assert parsed[-1] == lines[-1]


@pytest.mark.parametrize("failure", ["missing", "timeout"])
def test_transcript_failure_returns_no_partial_refs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, failure: str
) -> None:
    path = tmp_path / "transcript.jsonl"
    if failure != "missing":
        _transcript(path, _assistant(_call("global:000000000001")))
    if failure == "timeout":
        timer = ModuleType("time")
        moments = iter((0.0, 3.0))
        timer.monotonic = lambda: next(moments, 3.0)
        monkeypatch.setattr(in_use, "time", timer)
    diagnostic = io.StringIO()
    assert in_use.read_memory_refs(path, diagnostic) == ()
    assert diagnostic.getvalue().count("\n") == 1


@pytest.mark.parametrize("cut_record", [False, True])
def test_transcript_reads_only_bounded_tail_and_keeps_complete_edge_records(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, cut_record: bool
) -> None:
    path = tmp_path / "transcript.jsonl"
    first, latest = "global:000000000001", "global:000000000002"
    edge = (json.dumps(_assistant(_call(first))) + "\n").encode("utf-8")
    final = (json.dumps(_assistant(_call(latest))) + "\n").encode("utf-8")
    prefix = (json.dumps(_assistant(_call("global:000000000003"))) + "\n").encode("utf-8")
    plant_owner_only_bytes(path, prefix + edge + final)
    offset = 5 if cut_record else 0
    monkeypatch.setattr(in_use, "MAX_HISTORY_BYTES", len(edge) + len(final) - offset)
    diagnostic = io.StringIO()
    assert in_use.read_memory_refs(path, diagnostic) == ((latest,) if cut_record else (latest, first))
    assert diagnostic.getvalue() == ""


def test_transcript_parse_exceeding_time_budget_returns_no_partial_refs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / "transcript.jsonl"
    _transcript(path, _assistant(_call("global:000000000001")))
    expired = False
    timer = ModuleType("time")
    timer.monotonic = lambda: 3.0 if expired else 0.0
    parser = ModuleType("json")

    def loads(raw: bytes) -> object:
        nonlocal expired
        result = json.loads(raw)
        expired = True
        return result

    parser.loads = loads
    monkeypatch.setattr(in_use, "time", timer)
    monkeypatch.setattr(in_use, "json", parser)
    diagnostic = io.StringIO()
    assert in_use.read_memory_refs(path, diagnostic) == ()
    assert diagnostic.getvalue().count("\n") == 1


async def test_compact_recalls_reads_without_rechecking_sources_and_stop_checks_complete_delivery(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    store = FileMemoryStore(tmp_path / "memory")
    first = await store.create(GLOBAL_SCOPE, _draft("First", "Storage"))
    second = await store.create(PROJECT, _draft("Second", "Storage"))
    transcript = tmp_path / "transcript.jsonl"
    _transcript(transcript, _assistant(_call(first.ref), _call(second.ref)))
    registry = Registry(store.root)
    output, diagnostic = io.StringIO(), io.StringIO()
    monkeypatch.setattr(registry_module, "bind_project", lambda directory: PROJECT)

    async def forbidden_read(self: MemoryReader, ref: str) -> None:
        raise AssertionError("Compact recall must not verify external memory sources.")

    monkeypatch.setattr(MemoryReader, "read", forbidden_read)

    async def invoke(event: str, source: str = "startup") -> str:
        output.seek(0)
        output.truncate()
        await hook.handle_hook(
            {
                "hook_event_name": event,
                "source": source,
                "session_id": "full-session-id",
                "transcript_path": str(transcript),
                "prompt_id": "current-prompt",
                "last_assistant_message": "Done",
            },
            tree=Tree(),
            registry=registry,
            store=store,
            environ={"CLAUDE_PROJECT_DIR": str(tmp_path)},
            output=output,
            diagnostic=diagnostic,
            pid=10,
        )
        return output.getvalue()

    delivered = (await invoke("SessionStart", "compact")).removesuffix("\n")
    assert "<memory_in_use>" in delivered
    recalled = delivered.partition("<memory_in_use>")[2]
    assert recalled.index(second.ref) < recalled.index(first.ref)
    state = registry.read_delivery(KEY, "full-session-id")
    assert state is not None
    assert state.catalog_text == delivered.partition("\n<memory_in_use>")[0]
    assert state.delivered_text == delivered
    assert await invoke("UserPromptSubmit") == ""
    assert registry.read_delivery(KEY, "full-session-id").delivered_text == delivered

    harness = Harness(Tree(), registry, store, {}, output, diagnostic, transcript)
    harness.transcript_rows(catalog=state.catalog_text)
    assert await invoke("Stop") == ""
    assert registry.needs_redeliver(KEY, "full-session-id") is True
    registry.clear_redeliver(KEY, "full-session-id")
    harness.transcript_rows(catalog=delivered)
    assert await invoke("Stop") == ""
    assert registry.needs_redeliver(KEY, "full-session-id") is False


async def test_in_use_skips_missing_withdrawn_archived_and_other_project_entries(tmp_path: Path) -> None:
    store = FileMemoryStore(tmp_path / "memory")
    live = await store.create(GLOBAL_SCOPE, _draft("Live"))
    withdrawn = await store.create(GLOBAL_SCOPE, _draft("Withdrawn"))
    before = await store.get(GLOBAL_SCOPE, withdrawn.ref)
    await store.update(
        GLOBAL_SCOPE,
        withdrawn.ref,
        withdrawn.version,
        replace(
            before.entry.draft(),
            status="withdrawn",
            status_basis=Quote("No longer applies", "message", "s", "2026-11-15T00:00:00Z", "u"),
        ),
    )
    archived = await store.create(GLOBAL_SCOPE, _draft("Archived"))
    await store.archive(GLOBAL_SCOPE, archived.ref, archived.version)
    other = await store.create(MemoryScope("project", "fedcba9876543210"), _draft("Other"))
    refs = (other.ref, withdrawn.ref, archived.ref, "global:000000000000", live.ref)
    assert [item.ref for item in await in_use.in_use_items(store, PROJECT, refs)] == [live.ref]


def test_delivery_state_uses_two_fields_and_invalidates_legacy_shape(tmp_path: Path) -> None:
    registry = Registry(tmp_path)
    path = registry.delivery_path(KEY, "session")
    path.parent.mkdir(parents=True)
    plant_owner_only_bytes(path, b'{"session_id":"session","last_text":"old","ever_nonempty":true}')
    old = registry.read_delivery(KEY, "session")
    assert old is not None and old.valid is False and old.ever_nonempty is True
    new = DeliveryState("session", "catalog", True, delivered_text="catalog\nin-use")
    registry.write_delivery(KEY, new)
    assert registry.read_delivery(KEY, "session") == new
    assert json.loads(path.read_text(encoding="utf-8")) == {
        "session_id": "session",
        "catalog_text": "catalog",
        "delivered_text": "catalog\nin-use",
        "ever_nonempty": True,
    }


async def test_mcp_catalog_expands_a_topic_and_uses_usage_order(tmp_path: Path) -> None:
    store = FileMemoryStore(tmp_path / "memory")
    first = await store.create(GLOBAL_SCOPE, _draft("First", "Storage"))
    second = await store.create(GLOBAL_SCOPE, _draft("Second", "Other"))
    await UsageLog(store.root).record((UsageRecord(first.ref, first.version, "used", "2099-11-16T00:00:00Z", "s"),))
    tools = MemoryTools(store, "read-only", Context(project=None))
    listing = text(await tools.call("memory_catalog", {}, None))
    assert "Topics (" in listing
    assert listing.index("- Storage · 1 entries") < listing.index("- Other · 1 entries")
    assert first.ref not in listing and second.ref not in listing
    expanded = text(await tools.call("memory_catalog", {"topic": " storage "}, None))
    assert first.ref in expanded and second.ref not in expanded
    invalid = await tools.call("memory_catalog", {"topic": 7}, None)
    assert invalid.isError is True


async def test_mcp_server_advertises_topic_parameters(tmp_path: Path) -> None:
    server = create_server(FileMemoryStore(tmp_path / "memory"), "read-write", Context())
    listed = await server.request_handlers[ListToolsRequest](ListToolsRequest(method="tools/list"))
    tools = {tool.name: tool for tool in listed.root.tools}
    assert "topic" in tools["memory_save"].inputSchema["properties"]
    assert "topic" in tools["memory_catalog"].inputSchema["properties"]
