# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.

"""The review-only multi-entry write: one kept entry, every other entry deleted under one lock."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import pytest

from chrys.service.memory.storage import file_store
from chrys.service.memory.storage.file_store import FileMemoryStore, parse_entry, serialize_entry
from chrys.service.memory.storage.store import (
    ConsolidateResult,
    MemoryEntryDraft,
    MemoryInputRejected,
    MemoryOperationError,
    MemoryScope,
    Quote,
    ReferenceEvidence,
)
from tests.support.secure_files import plant_owner_only_bytes

PROJECT = MemoryScope("project", "0123456789abcdef")
WITHDRAWN = Quote("That rule no longer applies.", "message", "s", "2026-11-11T01:00:00Z", "withdraw")


def intent(title: str, body: str, quote: str, *, written_by: str = "extraction") -> MemoryEntryDraft:
    return MemoryEntryDraft("intent", title, body, written_by, quotes=(Quote(quote, "message", "s"),))


async def family(store: FileMemoryStore) -> tuple:
    """Three fragments of one feature, each with its own rule and source."""
    first = await store.create(
        PROJECT, intent("Storage layout", "Keep one file per entry.", "one file", written_by="user")
    )
    second = await store.create(PROJECT, intent("Storage lock", "Hold the scope lock.", "hold the lock"))
    third = await store.create(PROJECT, intent("Storage ids", "Reuse no id.", "reuse no id"))
    stored = [await store.get(PROJECT, item.ref) for item in (first, second, third)]
    keep, others = stored[0], stored[1:]
    draft = replace(
        keep.entry.draft(),
        title="Storage rules",
        body="Keep one file per entry, hold the scope lock and reuse no id.",
        quotes=tuple(quote for item in stored for quote in item.entry.quotes),
        merged_from=(others[0].entry.ref, others[1].entry.ref),
    )
    return keep, others, draft


async def test_consolidate_writes_one_entry_and_deletes_the_others(tmp_path: Path) -> None:
    store = FileMemoryStore(tmp_path)
    keep, others, draft = await family(store)
    result = await store.consolidate(
        PROJECT, keep.entry.ref, keep.version, tuple((item.entry.ref, item.version) for item in others), draft
    )
    assert result.deleted == tuple(item.entry.ref for item in others)
    assert result.remaining == ()
    current = await store.get(PROJECT, keep.entry.ref)
    assert current.version == result.version
    assert current.entry.title == "Storage rules" and current.entry.body == draft.body
    assert current.entry.quotes == draft.quotes
    assert current.entry.merged_from == draft.merged_from
    # The kept entry keeps its author; the consolidation is only visible in the change log.
    assert current.entry.written_by == "user"
    assert [item.entry.ref for item in await store.list_entries(PROJECT)] == [keep.entry.ref]
    for item in others:
        with pytest.raises(MemoryInputRejected):
            await store.get(PROJECT, item.entry.ref)


async def test_consolidate_keeps_the_stored_author_even_when_the_draft_says_otherwise(tmp_path: Path) -> None:
    store = FileMemoryStore(tmp_path)
    keep, others, draft = await family(store)
    await store.consolidate(
        PROJECT,
        keep.entry.ref,
        keep.version,
        tuple((item.entry.ref, item.version) for item in others),
        replace(draft, written_by="model"),
    )
    assert (await store.get(PROJECT, keep.entry.ref)).entry.written_by == "user"


async def test_consolidate_unions_engineering_evidence_in_order(tmp_path: Path) -> None:
    store = FileMemoryStore(tmp_path)
    drafts = [
        MemoryEntryDraft(
            "engineering", f"Finding {index}", "A conclusion.", "model", evidence=(ReferenceEvidence(f"doc {index}"),)
        )
        for index in range(3)
    ]
    created = [await store.get(PROJECT, (await store.create(PROJECT, draft)).ref) for draft in drafts]
    union = tuple(item for stored in created for item in stored.entry.evidence)
    result = await store.consolidate(
        PROJECT,
        created[0].entry.ref,
        created[0].version,
        tuple((item.entry.ref, item.version) for item in created[1:]),
        replace(
            created[0].entry.draft(),
            body="One conclusion.",
            evidence=union,
            merged_from=tuple(item.entry.ref for item in created[1:]),
        ),
    )
    assert result.remaining == ()
    assert (await store.get(PROJECT, created[0].entry.ref)).entry.evidence == union


def draft_of_withdrawn() -> MemoryEntryDraft:
    return MemoryEntryDraft(
        "intent",
        "Retired rule",
        "A retired rule.",
        "model",
        quotes=(Quote("Retire it.", "message", "s"),),
        status="withdrawn",
        status_basis=WITHDRAWN,
    )


async def snapshot(store: FileMemoryStore) -> dict:
    return {item.entry.ref: item for item in await store.list_entries(PROJECT)}


async def test_a_consolidation_needs_distinct_other_entries(tmp_path: Path) -> None:
    store = FileMemoryStore(tmp_path)
    keep, others, draft = await family(store)
    before = await snapshot(store)
    with pytest.raises(MemoryInputRejected):
        await store.consolidate(PROJECT, keep.entry.ref, keep.version, (), draft)
    with pytest.raises(MemoryInputRejected):
        await store.consolidate(PROJECT, keep.entry.ref, keep.version, ((keep.entry.ref, keep.version),), draft)
    with pytest.raises(MemoryInputRejected):
        await store.consolidate(
            PROJECT,
            keep.entry.ref,
            keep.version,
            ((others[0].entry.ref, others[0].version), (others[0].entry.ref, others[0].version)),
            draft,
        )
    assert await snapshot(store) == before


async def test_entries_of_another_type_cannot_be_consolidated(tmp_path: Path) -> None:
    store = FileMemoryStore(tmp_path)
    keep, _others, draft = await family(store)
    engineering = await store.create(
        PROJECT,
        MemoryEntryDraft("engineering", "Finding", "A conclusion.", "model", evidence=(ReferenceEvidence("doc"),)),
    )
    before = await snapshot(store)
    with pytest.raises(MemoryInputRejected):
        await store.consolidate(PROJECT, keep.entry.ref, keep.version, ((engineering.ref, engineering.version),), draft)
    assert await snapshot(store) == before


async def test_a_withdrawn_entry_cannot_be_consolidated(tmp_path: Path) -> None:
    store = FileMemoryStore(tmp_path)
    keep, _, draft = await family(store)
    withdrawn = await store.create(PROJECT, draft_of_withdrawn())
    before = await snapshot(store)
    with pytest.raises(MemoryInputRejected):
        await store.consolidate(PROJECT, keep.entry.ref, keep.version, ((withdrawn.ref, withdrawn.version),), draft)
    assert await snapshot(store) == before


@pytest.mark.parametrize("stale", ["keep", "other"])
async def test_a_stale_version_consolidates_nothing(tmp_path: Path, stale: str) -> None:
    store = FileMemoryStore(tmp_path)
    keep, others, draft = await family(store)
    keep_version = "0" * 16 if stale == "keep" else keep.version
    other_version = "0" * 16 if stale == "other" else others[0].version
    before = await snapshot(store)
    with pytest.raises(MemoryOperationError) as caught:
        await store.consolidate(PROJECT, keep.entry.ref, keep_version, ((others[0].entry.ref, other_version),), draft)
    assert caught.value.kind == "memory_version_conflict"
    assert await snapshot(store) == before


async def test_a_hand_edit_after_the_read_consolidates_nothing(tmp_path: Path) -> None:
    store = FileMemoryStore(tmp_path)
    keep, others, draft = await family(store)
    path = tmp_path / "projects" / str(PROJECT.project_id) / f"{others[0].entry.id}.md"
    entry = parse_entry(path.read_bytes(), scope="project", name=others[0].entry.id)
    path.unlink()
    plant_owner_only_bytes(path, serialize_entry(replace(entry, title="Edited by hand")).encode("utf-8"))
    with pytest.raises(MemoryOperationError) as caught:
        await store.consolidate(
            PROJECT, keep.entry.ref, keep.version, ((others[0].entry.ref, others[0].version),), draft
        )
    assert caught.value.kind == "memory_version_conflict"
    assert (await store.get(PROJECT, keep.entry.ref)).version == keep.version


async def test_a_delete_that_fails_leaves_the_remainder_for_the_next_call(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    store = FileMemoryStore(tmp_path)
    keep, others, draft = await family(store)
    directory = tmp_path / "projects" / str(PROJECT.project_id)
    blocked = directory / f"{others[0].entry.id}.md"
    unlink = Path.unlink

    def refuse(path: Path, missing_ok: bool = False) -> None:
        if path == blocked:
            raise PermissionError("synthetic delete denial")
        unlink(path, missing_ok=missing_ok)

    with monkeypatch.context() as local:
        local.setattr(Path, "unlink", refuse)
        result = await store.consolidate(
            PROJECT, keep.entry.ref, keep.version, tuple((item.entry.ref, item.version) for item in others), draft
        )
    assert isinstance(result, ConsolidateResult)
    assert result.deleted == (others[1].entry.ref,)
    assert result.remaining == (others[0].entry.ref,)
    assert (await store.get(PROJECT, keep.entry.ref)).version == result.version
    assert (await store.get(PROJECT, others[0].entry.ref)).version == others[0].version
    # The next run finishes the remainder from the kept entry's new version.
    again = await store.consolidate(
        PROJECT, keep.entry.ref, result.version, ((others[0].entry.ref, others[0].version),), draft
    )
    assert again.deleted == (others[0].entry.ref,) and again.remaining == ()
    assert [item.entry.ref for item in await store.list_entries(PROJECT)] == [keep.entry.ref]


async def test_an_other_deleted_after_keep_publication_counts_as_deleted(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    store = FileMemoryStore(tmp_path)
    keep, others, draft = await family(store)
    directory = tmp_path / "projects" / str(PROJECT.project_id)
    keep_path = directory / f"{keep.entry.id}.md"
    vanished = directory / f"{others[0].entry.id}.md"
    real_publish = file_store.atomic_write_owner_only_bytes

    def delete_after_keep(path: Path, payload: bytes, *, create_parents: bool = True) -> None:
        real_publish(path, payload, create_parents=create_parents)
        if path == keep_path:
            vanished.unlink()

    monkeypatch.setattr(file_store, "atomic_write_owner_only_bytes", delete_after_keep)
    result = await store.consolidate(
        PROJECT, keep.entry.ref, keep.version, tuple((item.entry.ref, item.version) for item in others), draft
    )
    assert result.deleted == tuple(item.entry.ref for item in others)
    assert result.remaining == ()
