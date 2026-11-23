# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.

"""Content-writing time survives review and entry lifecycle operations."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import pytest

from chrys.service.memory.operations import MemoryWriter, SaveRequest
from chrys.service.memory.storage import file_store
from chrys.service.memory.storage.file_store import FileMemoryStore
from chrys.service.memory.storage.store import MemoryEntryDraft, MemoryOperationError, MemoryScope, Quote
from chrys.service.memory.verification import ConversationView, QuoteClaim, SourceMessage

PROJECT = MemoryScope("project", "0123456789abcdef")
ORIGINAL = "2026-11-01T00:00:00Z"
NEWEST = "2026-11-01T00:00:00.5Z"
NOW = "2026-11-17T00:00:00Z"


@pytest.mark.parametrize(
    ("operation", "expected"),
    [
        ("create", NOW),
        ("update", NOW),
        ("merge", NOW),
        ("consolidate", NEWEST),
        ("set_topic", ORIGINAL),
        ("withdraw", ORIGINAL),
        ("archive", ORIGINAL),
        ("restore", ORIGINAL),
        ("save_restore", NOW),
    ],
)
async def test_each_writer_obeys_content_update_time(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, operation: str, expected: str
) -> None:
    store = FileMemoryStore(tmp_path / "memory")
    monkeypatch.setattr(file_store, "_now", lambda: ORIGINAL)
    draft = MemoryEntryDraft(
        "intent",
        "Use local storage",
        "Use local storage.",
        "model",
        quotes=(Quote("use local storage", "message", "s"),),
    )
    kept = await store.create(PROJECT, draft)
    writer = MemoryWriter(store, PROJECT, "model")
    monkeypatch.setattr(file_store, "_now", lambda: NEWEST)
    other = await store.create(PROJECT, replace(draft, title="Preserve local storage"))
    monkeypatch.setattr(file_store, "_now", lambda: NOW)
    ref = kept.ref
    if operation == "create":
        result = await writer.save(
            SaveRequest(
                "intent",
                "Keep files local",
                "Store files locally.",
                user_quotes=(QuoteClaim("user_quotes[0]", "candidate", "keep files local"),),
            ),
            ConversationView((SourceMessage("s", 1, ("keep files local",), at=NOW),), "s"),
        )
        ref = result.ref
    elif operation == "update":
        await writer.save(
            SaveRequest("intent", "Keep storage local", draft.body, ref=ref, version=kept.version),
            ConversationView((), "s"),
        )
    elif operation == "merge":
        await writer.merge(ref, kept.version, other.ref, other.version)
    elif operation == "consolidate":
        await store.consolidate(
            PROJECT,
            ref,
            kept.version,
            ((other.ref, other.version),),
            replace(draft, title="Store files locally", body="Keep local files.", applies_when="All local work"),
        )
    elif operation == "set_topic":
        await store.update(PROJECT, ref, kept.version, replace(draft, topic="Storage"), keep_updated=True)
    elif operation == "withdraw":
        await writer.withdraw(
            ref,
            kept.version,
            QuoteClaim("user_quote", "candidate", "stop using local storage"),
            ConversationView((SourceMessage("s", 1, ("stop using local storage",), at=NOW),), "s"),
        )
    else:
        await store.archive(PROJECT, ref, kept.version)
        if operation == "restore":
            await store.restore(PROJECT, ref)
        elif operation == "save_restore":
            await writer.save(
                SaveRequest("intent", "Keep storage local", draft.body, ref=ref, version=kept.version),
                ConversationView((), "s"),
            )
    stored = await store.get(PROJECT, ref)
    assert stored.entry.updated == expected
    if operation == "consolidate":
        assert stored.entry.body == "Keep local files."
        assert stored.entry.applies_when == "All local work"


@pytest.mark.parametrize("updated", ["yesterday", "2026-11-17T00:00:00", "2026-11-17T08:00:00+08:00"])
async def test_consolidation_rejects_invalid_updated_before_writing(tmp_path: Path, updated: str) -> None:
    store = FileMemoryStore(tmp_path)
    draft = MemoryEntryDraft(
        "intent", "Keep files local", "Keep files local.", "model", quotes=(Quote("local", "cli"),)
    )
    kept = await store.create(PROJECT, draft)
    other = await store.create(PROJECT, replace(draft, title="Use local files"))
    with pytest.raises(MemoryOperationError, match="UTC timestamp"):
        await store.consolidate(PROJECT, kept.ref, kept.version, ((other.ref, other.version),), draft, updated=updated)
    assert (await store.get(PROJECT, kept.ref)).version == kept.version
    assert (await store.get(PROJECT, other.ref)).version == other.version
