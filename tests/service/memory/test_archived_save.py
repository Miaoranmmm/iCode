# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.

"""Restoring content is one store transaction, with change metadata only after commit."""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import pytest

from chrys.service.memory.operations import MemoryWriter, SaveRequest
from chrys.service.memory.storage import file_store
from chrys.service.memory.storage.file_change_log import FileChangeLog
from chrys.service.memory.storage.file_store import FileMemoryStore
from chrys.service.memory.storage.store import MemoryEntryDraft, MemoryOperationError, MemoryScope, Quote
from chrys.service.memory.verification import ConversationView
from tests.support.secure_files import plant_owner_only_bytes

PROJECT = MemoryScope("project", "0123456789abcdef")


def draft() -> MemoryEntryDraft:
    return MemoryEntryDraft(
        "intent", "Keep files local", "Keep files local.", "model", quotes=(Quote("Keep files local", "message", "s"),)
    )


def paths(root: Path, ref: str) -> tuple[Path, Path]:
    directory = root / "projects" / str(PROJECT.project_id)
    name = ref.partition(":")[2] + ".md"
    return directory / name, directory / "archive" / name


@pytest.mark.parametrize("writer_kind", ["model", "extraction"])
@pytest.mark.parametrize("failure", ["write", "archive_unlink"])
async def test_failed_archived_save_preserves_original_and_records_no_restore(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, writer_kind: str, failure: str
) -> None:
    store = FileMemoryStore(tmp_path / "memory")
    created = await store.create(PROJECT, draft())
    await store.archive(PROJECT, created.ref, created.version)
    active, archived = paths(store.root, created.ref)
    original = archived.read_bytes()
    write = file_store.atomic_write_owner_only_bytes
    unlink = Path.unlink

    def reject_write(path: Path, payload: bytes, *, create_parents: bool = True) -> None:
        if path == active:
            assert archived.read_bytes() == original
            assert not active.exists()
            raise PermissionError("synthetic content-write failure")
        write(path, payload, create_parents=create_parents)

    def reject_archive_unlink(path: Path, missing_ok: bool = False) -> None:
        if path == archived:
            assert active.is_file()
            raise PermissionError("synthetic archive deletion failure")
        unlink(path, missing_ok=missing_ok)

    if failure == "write":
        monkeypatch.setattr(file_store, "atomic_write_owner_only_bytes", reject_write)
    else:
        monkeypatch.setattr(Path, "unlink", reject_archive_unlink)
    writer = MemoryWriter(store, PROJECT, writer_kind, change_log=FileChangeLog(store.root), source="session")
    with pytest.raises(MemoryOperationError) as caught:
        await writer.save(
            SaveRequest("intent", "Always keep files local", draft().body, ref=created.ref, version=created.version),
            ConversationView((), "s"),
        )
    assert caught.value.kind == "memory_store_unavailable"
    stored = await store.get(PROJECT, created.ref)
    assert stored.archived is True
    assert stored.version == created.version
    assert stored.entry.draft() == draft()
    assert archived.read_bytes() == original
    assert not active.exists()
    assert not (archived.parent.parent / "changes.jsonl").exists()


async def test_successful_archived_save_records_one_restore_at_the_new_version(tmp_path: Path) -> None:
    store = FileMemoryStore(tmp_path / "memory")
    created = await store.create(PROJECT, draft())
    await store.archive(PROJECT, created.ref, created.version)
    writer = MemoryWriter(store, PROJECT, "model", change_log=FileChangeLog(store.root), source="session")
    outcome = await writer.save(
        SaveRequest("intent", "Always keep files local", draft().body, ref=created.ref, version=created.version),
        ConversationView((), "s"),
    )
    active, archived = paths(store.root, created.ref)
    current = await store.get(PROJECT, created.ref)
    assert outcome.restored is True and current.archived is False
    assert current.entry.title == "Always keep files local"
    assert active.is_file() and not archived.exists()
    changes = [json.loads(line) for line in (active.parent / "changes.jsonl").read_text(encoding="utf-8").splitlines()]
    assert len(changes) == 1
    assert (changes[0]["operation"], changes[0]["before_version"], changes[0]["after_version"]) == (
        "restore",
        created.version,
        current.version,
    )


async def test_restore_update_rechecks_the_archived_version(tmp_path: Path) -> None:
    store = FileMemoryStore(tmp_path / "memory")
    created = await store.create(PROJECT, draft())
    await store.archive(PROJECT, created.ref, created.version)
    with pytest.raises(MemoryOperationError) as caught:
        await store.restore_and_update(PROJECT, created.ref, "stale", replace(draft(), title="New title"))
    assert caught.value.kind == "memory_version_conflict"
    assert (await store.get(PROJECT, created.ref)).archived is True
    assert (await store.get(PROJECT, created.ref)).version == created.version


async def test_restore_update_never_overwrites_an_existing_active_entry(tmp_path: Path) -> None:
    store = FileMemoryStore(tmp_path / "memory")
    created = await store.create(PROJECT, draft())
    await store.archive(PROJECT, created.ref, created.version)
    active, archived = paths(store.root, created.ref)
    original = archived.read_bytes()
    plant_owner_only_bytes(active, original)
    with pytest.raises(MemoryOperationError, match="already active"):
        await store.restore_and_update(PROJECT, created.ref, created.version, replace(draft(), title="New title"))
    assert active.read_bytes() == archived.read_bytes() == original


async def test_a_manual_archive_edit_during_publication_is_preserved(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    store = FileMemoryStore(tmp_path / "memory")
    created = await store.create(PROJECT, draft())
    await store.archive(PROJECT, created.ref, created.version)
    active, archived = paths(store.root, created.ref)
    original = archived.read_bytes()
    edited = original.replace(b"Keep files local.", b"Keep the manually edited files local.")
    write = file_store.atomic_write_owner_only_bytes

    def edit_after_publish(path: Path, payload: bytes, *, create_parents: bool = True) -> None:
        write(path, payload, create_parents=create_parents)
        if path == active:
            write(archived, edited, create_parents=False)

    monkeypatch.setattr(file_store, "atomic_write_owner_only_bytes", edit_after_publish)
    with pytest.raises(MemoryOperationError) as caught:
        await store.restore_and_update(PROJECT, created.ref, created.version, replace(draft(), title="New title"))
    assert caught.value.kind == "memory_version_conflict"
    assert archived.read_bytes() == edited
    assert not active.exists()
