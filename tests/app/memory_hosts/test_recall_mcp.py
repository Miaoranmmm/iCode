# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.

"""Successful MCP reads record recalls even on read-only host connections."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from chrys.app.memory_hosts.context import Mode
from chrys.app.memory_hosts.mcp_server import MemoryTools
from chrys.service.memory.storage.file_store import FileMemoryStore
from chrys.service.memory.storage.store import MemoryEntryDraft, Quote
from chrys.service.memory.usage import UsageLog, UsageRecord
from tests.app.memory_hosts.test_mcp import PROJECT, Context, text


@pytest.mark.parametrize("mode", ["read-only", "read-write"])
async def test_mcp_reads_append_version_time_and_one_server_session(tmp_path: Path, mode: Mode) -> None:
    store = FileMemoryStore(tmp_path / "memory")
    entry = await store.create(
        PROJECT,
        MemoryEntryDraft(
            "intent",
            "Check scope",
            "Check scope.",
            "model",
            quotes=(Quote("Check scope", "message", "source-session"),),
        ),
    )
    tools = MemoryTools(store, mode, Context())
    for _ in range(2):
        result = await tools.call("memory_read", {"ref": entry.ref}, None)
        assert result.isError is False
        assert "Check scope" in text(result)
    ledger = await UsageLog(store.root).read()
    assert ledger.recalled_count == {entry.ref: 2}
    assert len(ledger.recalled_sessions[entry.ref]) == 1
    assert ledger.first_at is None
    rows = [json.loads(line) for line in (store.root / "usage.jsonl").read_text(encoding="utf-8").splitlines()]
    assert all(row["ref"] == entry.ref and row["version"] == entry.version for row in rows)
    assert all(row["verdict"] == "recalled" and row["at"] and row["source"] for row in rows)
    second = MemoryTools(store, mode, Context())
    assert (await second.call("memory_read", {"ref": entry.ref}, None)).isError is False
    assert len((await UsageLog(store.root).read()).recalled_sessions[entry.ref]) == 2


async def test_failed_recall_accounting_does_not_change_a_successful_read(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    store = FileMemoryStore(tmp_path / "memory")
    entry = await store.create(
        PROJECT,
        MemoryEntryDraft(
            "intent",
            "Check scope",
            "Check scope.",
            "model",
            quotes=(Quote("Check scope", "message", "source-session"),),
        ),
    )

    async def fail(self: UsageLog, records: list[UsageRecord]) -> None:
        raise OSError("unavailable")

    monkeypatch.setattr(UsageLog, "record", fail)
    result = await MemoryTools(store, "read-only", Context()).call("memory_read", {"ref": entry.ref}, None)
    assert result.isError is False
    assert "Check scope" in text(result)
    assert "recall could not be recorded" in caplog.text


async def test_unsuccessful_read_does_not_record_recall(tmp_path: Path) -> None:
    store = FileMemoryStore(tmp_path / "memory")
    result = await MemoryTools(store, "read-only", Context()).call("memory_read", {"ref": "project:111111111111"}, None)
    assert result.isError is True
    assert not (store.root / "usage.jsonl").exists()
