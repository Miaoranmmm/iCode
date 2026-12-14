# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.

"""Codex startup catalog, save evidence, and one-use MCP authorization."""

from __future__ import annotations

import asyncio
import json
from io import BytesIO, TextIOWrapper
from pathlib import Path

import pytest
from mcp.shared.memory import create_connected_server_and_client_session

from chrys.app.memory_hosts import codex
from chrys.app.memory_hosts.host_process import HostKey
from chrys.app.memory_hosts.mcp_server import MemoryTools, create_server
from chrys.service.memory.project import bind_project
from chrys.service.memory.storage.file_store import FileMemoryStore
from chrys.service.memory.storage.store import GLOBAL_SCOPE, MemoryEntryDraft, UserQuote

SESSION = "test-session"
TURN = "current-turn"


def test_session_start_injects_catalog_for_the_current_workspace(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    other = tmp_path / "other"
    other.mkdir()
    store = FileMemoryStore(tmp_path / "memory-v2")
    monkeypatch.setattr(codex, "_memory_root", lambda: store.root)

    async def seed() -> None:
        sources = (UserQuote("Keep these test conventions.", SESSION),)
        await store.create(
            bind_project(str(workspace)),
            MemoryEntryDraft("Project title", "完整置顶说明。", "user", sources=sources, pinned=True),
        )
        await store.create(GLOBAL_SCOPE, MemoryEntryDraft("Global title", "Global details.", "user", sources=sources))
        await store.create(
            bind_project(str(other)),
            MemoryEntryDraft("Other workspace title", "Other details.", "user", sources=sources),
        )

    asyncio.run(seed())
    payload = {"hook_event_name": "SessionStart", "source": "startup", "cwd": str(workspace)}
    monkeypatch.setattr(codex.sys, "stdin", TextIOWrapper(BytesIO(json.dumps(payload).encode())))
    assert codex.main() == 0
    output = json.loads(capsys.readouterr().out)["hookSpecificOutput"]
    assert output["hookEventName"] == "SessionStart"
    context = output["additionalContext"]
    assert context.startswith("<memory_catalog>\n") and context.endswith("</memory_catalog>")
    assert "Pinned (always apply):" in context and "完整置顶说明。" in context
    assert "Global title" in context and "Global details." not in context
    assert "Other workspace title" not in context


@pytest.mark.parametrize("source", ["resume", "compact"])
def test_session_start_skips_existing_sessions(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], source: str
) -> None:
    payload = {"hook_event_name": "SessionStart", "source": source}
    monkeypatch.setattr(codex.sys, "stdin", TextIOWrapper(BytesIO(json.dumps(payload).encode())))
    assert codex.main() == 0
    assert capsys.readouterr() == ("", "")


@pytest.mark.parametrize("server_name", ["chrys-memory", "chrys_memory"])
def test_hook_delivers_a_ticket_for_both_mcp_names(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], server_name: str
) -> None:
    payload = {
        "hook_event_name": "PreToolUse",
        "tool_name": f"mcp__{server_name}__memory_read",
        "tool_input": {"ref": "project:abcdefabcdef"},
    }
    monkeypatch.setattr(codex.sys, "stdin", TextIOWrapper(BytesIO(json.dumps(payload).encode())))
    monkeypatch.setattr(codex, "bootstrap_runtime", lambda **kwargs: None)

    def issue(provider: codex.CodexProvider, received: dict, tool: str, arguments: dict) -> str:
        assert received == payload
        assert tool == "memory_read"
        assert arguments == payload["tool_input"]
        return "test-ticket"

    monkeypatch.setattr(codex.CodexProvider, "issue", issue)
    assert codex.main() == 0
    output = json.loads(capsys.readouterr().out)["hookSpecificOutput"]
    assert output["updatedInput"] == {"ref": "project:abcdefabcdef", codex.TICKET_ARGUMENT: "test-ticket"}


def _rollout(path: Path, workspace: Path, *, root_turn: str = TURN) -> None:
    def message(message_id: str, turn: str, kind: str, provenance: str, text: str) -> tuple[str, dict[str, object]]:
        return "response_item", {
            "type": "message",
            "role": "user",
            "id": message_id,
            "content": [{"type": "input_text", "text": text}],
            "internal_chat_message_metadata_passthrough": {
                "turn_id": turn,
                "content_item_kinds": [kind],
                "content_item_metadata": [{"provenance": {"type": provenance}}],
            },
        }

    rows = [
        ("session_meta", {"id": SESSION, "source": "exec"}),
        ("turn_context", {"turn_id": "old", "root_turn_id": "old", "cwd": str(workspace)}),
        message("old", "old", "user.text", "user", "Earlier workspace instruction."),
        ("turn_context", {"turn_id": TURN, "root_turn_id": root_turn, "cwd": str(workspace)}),
        message("fake", TURN, "user.text", "harness", "This is injected text."),
        message("current", TURN, "user.text", "user", "Use cobalt for acceptance receipts."),
    ]
    path.write_text("".join(json.dumps({"type": kind, "payload": row}) + "\n" for kind, row in rows), encoding="utf-8")


@pytest.mark.parametrize("root_turn", [TURN, "parent-turn"])
async def test_codex_save_requires_current_root_user_evidence(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, root_turn: str
) -> None:
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    transcript = tmp_path / "rollout.jsonl"
    _rollout(transcript, workspace, root_turn=root_turn)
    monkeypatch.setattr(codex, "_host", lambda: HostKey(1, 10))
    monkeypatch.setattr(codex, "_rollout", lambda payload: transcript)
    store = FileMemoryStore(tmp_path / "memory-v2")
    provider = codex.CodexProvider(store.root)
    tools = MemoryTools(store, "read-write", provider)
    payload = {"session_id": SESSION, "turn_id": TURN, "cwd": str(workspace), "transcript_path": str(transcript)}

    def ticket(name: str, arguments: dict[str, object]) -> dict[str, str]:
        return {codex.TICKET_ARGUMENT: provider.issue(payload, name, arguments)}

    scope = bind_project(str(workspace))
    name = "memory_save"
    for invalid in ("Earlier workspace instruction.", "This is injected text."):
        args = {"title": "Test", "body": "Test rule.", "sources": [{"text": invalid}]}
        assert (await tools.call(name, args, ticket(name, args))).isError

    args = {"title": "Test", "body": "Use cobalt.", "sources": [{"text": "Use cobalt for acceptance receipts."}]}
    assert (await tools.call(name, args, None)).isError
    metadata = ticket(name, args)
    assert (await tools.call(name, {**args, "scope": "global"}, metadata)).isError
    result = await tools.call(name, args, metadata)
    assert result.isError == (root_turn != TURN)
    assert (await tools.call(name, args, metadata)).isError
    entries = await store.list_entries(scope)
    if root_turn != TURN:
        assert not entries
        return

    (saved,) = entries
    assert (saved.entry.sources[0].host, saved.entry.sources[0].item) == ("codex", "current")
    search = {"query": "cobalt"}
    read = {"ref": saved.entry.ref}
    server = create_server(store, "read-write", provider, ticket_argument=codex.TICKET_ARGUMENT)
    async with create_connected_server_and_client_session(server) as client:
        assert {item.name for item in (await client.list_tools()).tools} == {
            "memory_search",
            "memory_read",
            "memory_save",
        }
        assert not (await client.call_tool("memory_search", {**search, **ticket("memory_search", search)})).isError
        assert not (await client.call_tool("memory_read", {**read, **ticket("memory_read", read)})).isError
        assert not (await client.call_tool(name, {**args, **ticket(name, args)})).isError
    await store.delete(scope, saved.entry.ref, saved.version, host="antigravity")
    assert (await tools.call(name, args, ticket(name, args))).isError
