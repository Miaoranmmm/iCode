# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.

"""One file source per project path: a newer capture replaces the stored one."""

from __future__ import annotations

import asyncio
from pathlib import Path

from chrys.service.memory.file_evidence import capture_file
from chrys.service.memory.operations import MemoryReader, MemoryWriter, SaveRequest
from chrys.service.memory.storage.file_store import FileMemoryStore
from chrys.service.memory.storage.store import (
    FileEvidence,
    MemoryEntryDraft,
    MemoryScope,
    ReferenceEvidence,
)
from chrys.service.memory.verification import ConversationView, FileClaim
from tests.support.secure_files import plant_owner_only_bytes

PROJECT_ID = "0123456789abcdef"


async def project_root(tmp_path: Path, payload: bytes) -> tuple[Path, MemoryScope, FileMemoryStore]:
    root = tmp_path / "project"
    await asyncio.to_thread((root / "docs").mkdir, parents=True)
    await asyncio.to_thread(plant_owner_only_bytes, root / "docs" / "a.md", payload)
    await asyncio.to_thread(plant_owner_only_bytes, tmp_path / "outside.md", b"outside")
    return root, MemoryScope("project", PROJECT_ID, root=str(root)), FileMemoryStore(tmp_path / "memory")


def file_sources(evidence: tuple) -> list[FileEvidence]:
    return [item for item in evidence if isinstance(item, FileEvidence) and item.path == "docs/a.md"]


async def test_an_appended_capture_replaces_the_stored_hash_for_the_same_file(tmp_path: Path) -> None:
    root, project, store = await project_root(tmp_path, b"old")
    old = await asyncio.to_thread(capture_file, project, root, "docs/a.md")
    saved = await store.create(
        project,
        MemoryEntryDraft(
            "engineering",
            "The queue drains on start",
            "The worker drains the queue when it starts.",
            "model",
            evidence=(*(ReferenceEvidence(f"document {index}") for index in range(6)), old),
        ),
    )
    await asyncio.to_thread(plant_owner_only_bytes, root / "docs" / "a.md", b"new")
    new = await asyncio.to_thread(capture_file, project, root, "docs/a.md")
    writer = MemoryWriter(store, project, "extraction", project_root=root)
    await writer.save(
        SaveRequest(
            "engineering",
            "The queue drains on start",
            "The worker drains the queue when it starts, before serving.",
            evidence=(FileClaim("docs/a.md"),),
            ref=saved.ref,
            version=saved.version,
        ),
        ConversationView((), None),
    )
    stored = await store.get(project, saved.ref)
    assert file_sources(stored.entry.evidence) == [new]
    assert (await MemoryReader(store, project, project_root=root).read(saved.ref)).basis.state == "unchanged"


async def test_a_merge_keeps_the_later_capture_for_the_same_file(tmp_path: Path) -> None:
    root, project, store = await project_root(tmp_path, b"old")
    old = await asyncio.to_thread(capture_file, project, root, "docs/a.md")
    keep = await store.create(
        project,
        MemoryEntryDraft(
            "engineering", "Keep", "The first finding.", "model", evidence=(ReferenceEvidence("first"), old)
        ),
    )
    await asyncio.to_thread(plant_owner_only_bytes, root / "docs" / "a.md", b"new")
    new = await asyncio.to_thread(capture_file, project, root, "docs/a.md")
    drop = await store.create(
        project,
        MemoryEntryDraft(
            "engineering", "Drop", "The second finding.", "model", evidence=(ReferenceEvidence("second"), new)
        ),
    )
    await MemoryWriter(store, project, "extraction").merge(keep.ref, keep.version, drop.ref, drop.version)
    stored = await store.get(project, keep.ref)
    assert file_sources(stored.entry.evidence) == [new]
    assert (await MemoryReader(store, project, project_root=root).read(keep.ref)).basis.state == "unchanged"
