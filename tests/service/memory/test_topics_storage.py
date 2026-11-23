# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.

"""Topic metadata preserves old files and the source rules for memory writes."""

from __future__ import annotations

import hashlib
from dataclasses import replace
from pathlib import Path

import pytest

from chrys.service.memory.operations import MemoryReader, MemoryWriter, SaveRequest
from chrys.service.memory.render import render_saved
from chrys.service.memory.storage import file_store
from chrys.service.memory.storage.file_store import FileMemoryStore, parse_entry, serialize_entry
from chrys.service.memory.storage.store import MemoryEntry, MemoryEntryDraft, MemoryOperationError, MemoryScope, Quote
from chrys.service.memory.topics import MAX_TOPIC_CHARS, topic_key, topic_problems
from chrys.service.memory.verification import ConversationView, QuoteClaim, SourceMessage
from tests.support.secure_files import plant_owner_only_bytes

PROJECT = MemoryScope("project", "0123456789abcdef")
EMPTY_VIEW = ConversationView((), "current")
LEGACY = (
    "---\n"
    "schema: 1\n"
    "id: abcdef012345\n"
    "type: intent\n"
    "scope: project\n"
    "title: Keep source files\n"
    "applies_when: null\n"
    "created: '2026-11-02T08:05:40Z'\n"
    "updated: '2026-11-02T08:05:40Z'\n"
    "written_by: user\n"
    "quotes: []\n"
    "context: null\n"
    "evidence: []\n"
    "---\n"
    "Keep the original source files.\n"
)


def entry() -> MemoryEntry:
    return MemoryEntry(
        "abcdef012345",
        "project",
        "2026-11-02T08:05:40Z",
        "2026-11-02T08:05:40Z",
        "intent",
        "Keep source files",
        "Keep the original source files.",
        "user",
    )


def draft(topic: str | None = None, *, title: str = "Storage rule") -> MemoryEntryDraft:
    return MemoryEntryDraft("intent", title, "Keep one file per entry.", "user", topic=topic)


async def test_legacy_bytes_and_version_survive_without_topic(tmp_path: Path) -> None:
    expected = LEGACY.encode("utf-8")
    assert serialize_entry(entry()).encode("utf-8") == expected
    assert parse_entry(expected, scope="project", name=entry().id) == entry()
    store = FileMemoryStore(tmp_path / "memory")
    path = store.root / "projects" / str(PROJECT.project_id) / f"{entry().id}.md"
    path.parent.mkdir(parents=True)
    plant_owner_only_bytes(path, expected)
    stored = await store.get(PROJECT, entry().ref)
    assert stored.entry.topic is None
    assert stored.version == hashlib.sha256(expected).hexdigest()[:16]
    assert (await store.catalog(PROJECT))[0].topic is None
    assert serialize_entry(stored.entry).encode("utf-8") == expected


async def test_topic_round_trip_updates_and_catalog(tmp_path: Path) -> None:
    store = FileMemoryStore(tmp_path / "memory")
    topic = "x" * MAX_TOPIC_CHARS
    original = draft(topic)
    saved = await store.create(PROJECT, original)
    current = await store.get(PROJECT, saved.ref)
    assert current.entry.draft() == original
    assert f"\ntopic: {topic}\n" in serialize_entry(current.entry)
    assert (await store.catalog(PROJECT))[0].topic == topic
    version = await store.update(PROJECT, saved.ref, saved.version, replace(original, topic="Files"))
    assert version != saved.version
    assert (await store.get(PROJECT, saved.ref)).entry.topic == "Files"


async def test_keep_updated_preserves_the_update_time_and_a_plain_update_moves_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    store = FileMemoryStore(tmp_path / "memory")
    monkeypatch.setattr(file_store, "_now", lambda: "2026-01-01T00:00:00Z")
    saved = await store.create(PROJECT, draft())
    monkeypatch.setattr(file_store, "_now", lambda: "2026-02-01T00:00:00Z")
    kept = await store.update(PROJECT, saved.ref, saved.version, draft("Files"), keep_updated=True)
    entry = (await store.get(PROJECT, saved.ref)).entry
    assert (entry.topic, entry.created, entry.updated) == ("Files", "2026-01-01T00:00:00Z", "2026-01-01T00:00:00Z")
    await store.update(PROJECT, saved.ref, kept, draft("Files", title="Storage rule, revised"))
    assert (await store.get(PROJECT, saved.ref)).entry.updated == "2026-02-01T00:00:00Z"


@pytest.mark.parametrize(
    ("topic", "invalid"),
    [
        (None, False),
        ("x" * MAX_TOPIC_CHARS, False),
        (" Storage ", False),
        ("", True),
        (" \t ", True),
        ("x" * (MAX_TOPIC_CHARS + 1), True),
        ("two\nlines", True),
        ("two\rlines", True),
        ("two\u2028lines", True),
    ],
)
def test_topic_validation(topic: str | None, invalid: bool) -> None:
    assert bool(topic_problems(topic)) is invalid


async def test_store_rejects_an_invalid_topic_before_write(tmp_path: Path) -> None:
    store = FileMemoryStore(tmp_path / "memory")
    with pytest.raises(MemoryOperationError) as caught:
        await store.create(PROJECT, draft("two\nlines"))
    assert caught.value.kind == "memory_invalid_input"
    assert "topic" in caught.value.message
    assert await store.list_entries(PROJECT) == []


def test_topic_identity_trims_and_casefolds() -> None:
    assert topic_key("  Straße ") == "strasse"


async def test_update_inherits_topic_and_topic_only_needs_no_new_words(tmp_path: Path) -> None:
    store = FileMemoryStore(tmp_path / "memory")
    original = replace(draft("Storage"), written_by="model", quotes=(Quote("one file", "message", "older"),))
    saved = await store.create(PROJECT, original)
    writer = MemoryWriter(store, PROJECT, "model")
    request = SaveRequest("intent", original.title, original.body, ref=saved.ref, version=saved.version, topic="Files")
    outcome = await writer.save(request, EMPTY_VIEW)
    assert outcome.topic == "Files"
    current = await store.get(PROJECT, saved.ref)
    assert current.entry.draft() == replace(original, topic="Files")
    outcome = await writer.save(replace(request, title="File rule", version=current.version, topic=None), EMPTY_VIEW)
    assert outcome.topic == "Files"
    assert (await store.get(PROJECT, saved.ref)).entry.draft() == replace(original, title="File rule", topic="Files")


async def test_merge_keeps_the_kept_entry_topic(tmp_path: Path) -> None:
    store = FileMemoryStore(tmp_path / "memory")
    keep = await store.create(PROJECT, draft("Storage"))
    drop = await store.create(PROJECT, draft("Files", title="File rule"))
    result = await MemoryWriter(store, PROJECT, "model").merge(keep.ref, keep.version, drop.ref, drop.version)
    current = await store.get(PROJECT, keep.ref)
    assert current.entry.topic == "Storage"
    assert current.version == result.version


async def test_consolidate_keeps_the_kept_entry_topic(tmp_path: Path) -> None:
    store = FileMemoryStore(tmp_path / "memory")
    keep = await store.create(PROJECT, draft("Storage"))
    drop = await store.create(PROJECT, draft("Files", title="File rule"))
    current = await store.get(PROJECT, keep.ref)
    result = await store.consolidate(
        PROJECT,
        keep.ref,
        keep.version,
        ((drop.ref, drop.version),),
        replace(current.entry.draft(), title="Combined file rules", merged_from=(drop.ref,)),
    )
    assert (await store.get(PROJECT, keep.ref)).entry.topic == "Storage"
    assert result.deleted == (drop.ref,)


async def test_deduplication_ignores_topic(tmp_path: Path) -> None:
    store = FileMemoryStore(tmp_path / "memory")
    keep = await store.create(PROJECT, draft("Storage"))
    again = await store.create(PROJECT, draft("Files"))
    assert again.created is False
    assert again.ref == keep.ref and again.version == keep.version
    assert (await store.get(PROJECT, keep.ref)).entry.topic == "Storage"


@pytest.mark.parametrize("saved_topic", [None, "Storage"])
async def test_duplicate_save_echoes_the_existing_topic_only(tmp_path: Path, saved_topic: str | None) -> None:
    store = FileMemoryStore(tmp_path / "memory")
    original = replace(draft(saved_topic), written_by="model", quotes=(Quote("one file", "message", "older"),))
    saved = await store.create(PROJECT, original)
    request = SaveRequest(
        "intent",
        original.title,
        original.body,
        user_quotes=(QuoteClaim("user_quotes[0]", "candidate", "one file"),),
        topic="Unwritten topic",
    )
    view = ConversationView((SourceMessage("older", 1, ("one file",)),), "older")
    outcome = await MemoryWriter(store, PROJECT, "model").save(request, view)
    assert outcome.status == "existing"
    assert outcome.ref == saved.ref and outcome.version == saved.version
    assert outcome.topic == saved_topic
    text = render_saved(outcome)
    assert "Unwritten topic" not in text
    assert ("Topic:" in text) is (saved_topic is not None)
    if saved_topic is not None:
        assert f"Topic: {saved_topic}" in text
    assert (await store.get(PROJECT, saved.ref)).entry.draft() == original


async def test_search_finds_a_topic_absent_from_the_entry_text(tmp_path: Path) -> None:
    store = FileMemoryStore(tmp_path / "memory")
    saved = await store.create(PROJECT, draft("Packaging"))
    await store.create(PROJECT, draft(None, title="Unrelated"))
    page = await MemoryReader(store, PROJECT).search("packaging")
    assert [stored.entry.ref for stored in page.entries] == [saved.ref]
