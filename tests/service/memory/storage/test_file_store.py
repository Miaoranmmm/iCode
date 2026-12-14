# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.

"""Schema-2 storage: bounded reads, retirement, backup and same-scope consolidation."""

from __future__ import annotations

import json
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

from chrys.service.memory.storage import file_store
from chrys.service.memory.storage.deleted import (
    REGISTRY_NAME,
    TRASH_DIR,
    backup_to_trash,
    encode_registry,
    is_retired,
    prune_trash,
    read_registry,
    registry_path,
    with_retired,
)
from chrys.service.memory.storage.file_store import FileMemoryStore, serialize_entry
from chrys.service.memory.storage.store import (
    GLOBAL_SCOPE,
    MAX_TITLE,
    MemoryEntryDraft,
    MemoryInputRejected,
    MemoryOperationError,
    MemoryScope,
    UserQuote,
)

PROJECT = MemoryScope("project", "0123456789abcdef")


def entry_id(ref: str) -> str:
    return ref.partition(":")[2]


def draft(
    title: str = "Use SQLite", *, body: str = "Use SQLite locally.", session: str = "s", words: str = "words"
) -> MemoryEntryDraft:
    return MemoryEntryDraft(title=title, body=body, written_by="user", sources=(UserQuote(words, session),))


def scope_dir(root: Path, scope: MemoryScope) -> Path:
    return root / "global" if scope.scope == "global" else root / "projects" / str(scope.project_id)


async def test_create_read_update_and_version_conflict(tmp_path: Path) -> None:
    store = FileMemoryStore(tmp_path)
    created = await store.create(PROJECT, draft())
    stored = await store.get(PROJECT, created.ref)
    assert stored.entry.id == created.ref.partition(":")[2]
    assert stored.entry.title == "Use SQLite"
    assert stored.entry.pinned is False
    assert stored.version == created.version

    version = await store.update(PROJECT, created.ref, created.version, draft("Renamed"))
    assert (await store.get(PROJECT, created.ref)).entry.title == "Renamed"
    with pytest.raises(MemoryOperationError) as failure:
        await store.update(PROJECT, created.ref, created.version, draft("Again"))
    assert failure.value.kind == "memory_version_conflict"
    assert (await store.get(PROJECT, created.ref)).version == version


async def test_identical_content_is_not_duplicated(tmp_path: Path) -> None:
    store = FileMemoryStore(tmp_path)
    first = await store.create(PROJECT, draft())
    second = await store.create(PROJECT, draft())
    assert (second.ref, second.created) == (first.ref, False)
    assert len(await store.list_entries(PROJECT)) == 1


async def test_delete_commits_the_registry_before_the_file_leaves(tmp_path: Path) -> None:
    store = FileMemoryStore(tmp_path)
    created = await store.create(PROJECT, draft())
    directory = scope_dir(tmp_path, PROJECT)
    await store.delete(PROJECT, created.ref, created.version)
    assert await store.list_entries(PROJECT) == []
    with pytest.raises(MemoryInputRejected):
        await store.get(PROJECT, created.ref)
    registry = read_registry(directory, strict=False)
    assert entry_id(created.ref) in registry.ids
    assert registry.sources[0].item is None


async def test_a_copied_back_file_never_revives_a_deleted_entry(tmp_path: Path) -> None:
    store = FileMemoryStore(tmp_path)
    created = await store.create(PROJECT, draft())
    directory = scope_dir(tmp_path, PROJECT)
    original = (directory / f"{entry_id(created.ref)}.md").read_bytes()
    await store.delete(PROJECT, created.ref, created.version)
    # A backup or sync tool restores the file; the registry still retires that id.
    (directory / f"{entry_id(created.ref)}.md").write_bytes(original)
    assert await store.list_entries(PROJECT) == []
    with pytest.raises(MemoryInputRejected):
        await store.get(PROJECT, created.ref)
    assert [item.ref for item in await store.catalog(PROJECT)] == []


async def test_a_deleted_source_cannot_be_rebuilt(tmp_path: Path) -> None:
    store = FileMemoryStore(tmp_path)
    created = await store.create(PROJECT, draft())
    await store.delete(PROJECT, created.ref, created.version)
    assert await store.create_guarded(PROJECT, draft()) is None
    with pytest.raises(MemoryOperationError):
        await store.create(PROJECT, draft())


async def test_damaged_registry_fails_closed_for_writers(tmp_path: Path) -> None:
    store = FileMemoryStore(tmp_path)
    created = await store.create(PROJECT, draft())
    directory = scope_dir(tmp_path, PROJECT)
    (directory / ".lock").touch()
    registry_path(directory).write_text("{not json", encoding="utf-8")
    with pytest.raises(MemoryOperationError) as failure:
        await store.create(PROJECT, draft())
    assert failure.value.kind == "memory_registry_unavailable"
    # Readers fail closed too: a damaged registry cannot prove a file was deleted,
    # so returning the remaining files would resurrect it.
    with pytest.raises(MemoryOperationError) as read_failure:
        await store.get(PROJECT, created.ref)
    assert read_failure.value.kind == "memory_registry_unavailable"
    with pytest.raises(MemoryOperationError) as list_failure:
        await store.list_entries(PROJECT)
    assert list_failure.value.kind == "memory_registry_unavailable"
    assert registry_path(directory).read_text(encoding="utf-8") == "{not json"


async def test_corrupt_and_oversize_entries_are_skipped_and_counted(tmp_path: Path) -> None:
    store = FileMemoryStore(tmp_path)
    await store.create(PROJECT, draft())
    directory = scope_dir(tmp_path, PROJECT)
    (directory / "aaaaaaaaaaaa.md").write_text("not frontmatter", encoding="utf-8")
    (directory / "bbbbbbbbbbbb.md").write_text(
        "---\nschema: 2\nid: bbbbbbbbbbbb\n" + "x" * (17 * 1024), encoding="utf-8"
    )
    (directory / "cccccccccccc.md").write_text("---\nvalue: " + "[" * 1500 + "]" * 1500 + "\n---\n", encoding="utf-8")
    assert [item.entry.title for item in await store.list_entries(PROJECT)] == ["Use SQLite"]
    unreadable = await store.unreadable(PROJECT)
    assert {item.ref for item in unreadable} == {"project:aaaaaaaaaaaa", "project:bbbbbbbbbbbb", "project:cccccccccccc"}
    assert (directory / "aaaaaaaaaaaa.md").exists()


async def test_same_scope_merge_unions_sources_and_retires_absorbed_ids(tmp_path: Path) -> None:
    store = FileMemoryStore(tmp_path)
    keep = await store.create(PROJECT, draft("Keep", session="one"))
    absorbed = await store.create(PROJECT, draft("Absorbed", session="two"))
    directory = scope_dir(tmp_path, PROJECT)
    kept_entry = (await store.get(PROJECT, keep.ref)).entry
    stored_absorbed = await store.get(PROJECT, absorbed.ref)
    result = await store.merge(
        PROJECT,
        keep.ref,
        keep.version,
        ((absorbed.ref, absorbed.version),),
        MemoryEntryDraft(title="Merged", body="Both rules.", written_by="user", sources=kept_entry.sources),
    )
    # A fresh ref is published together with the retirement of every input id.
    assert result.kept_ref not in {keep.ref, absorbed.ref}
    stored = await store.get(PROJECT, result.kept_ref)
    assert stored.entry.title == "Merged"
    assert [quote.text for quote in stored.entry.sources] == ["words", "words"]
    assert result.deleted == (absorbed.ref,)
    registry = read_registry(directory, strict=False)
    assert entry_id(keep.ref) in registry.ids
    assert entry_id(absorbed.ref) in registry.ids
    assert registry.hidden == frozenset()
    # Every replaced file is kept in .trash/ before the commit point lands.
    trash = sorted(path.name for path in (directory / TRASH_DIR).iterdir())
    assert len(trash) == 2
    assert all(name.endswith(".md") for name in trash)
    # Only the kept entry's file remains, and a restored absorbed file cannot come back.
    assert [path.name for path in directory.glob("*.md")] == [f"{entry_id(result.kept_ref)}.md"]
    (directory / f"{entry_id(absorbed.ref)}.md").write_bytes(serialize_entry(stored_absorbed.entry).encode("utf-8"))
    assert [item.entry.ref for item in await store.list_entries(PROJECT)] == [result.kept_ref]
    # Deleting the merged entry retires the words of every entry it absorbed.
    await store.delete(PROJECT, result.kept_ref, result.version)
    assert {source.session for source in read_registry(directory, strict=True).sources} == {"one", "two"}


async def test_merge_rejects_a_stale_other_version_before_writing(tmp_path: Path) -> None:
    store = FileMemoryStore(tmp_path)
    keep = await store.create(PROJECT, draft("Keep", session="one"))
    absorbed = await store.create(PROJECT, draft("Absorbed", session="two"))
    with pytest.raises(MemoryOperationError) as failure:
        await store.merge(
            PROJECT,
            keep.ref,
            keep.version,
            ((absorbed.ref, "stale"),),
            MemoryEntryDraft(title="Merged", body="Both.", written_by="user", sources=(UserQuote("words", "one"),)),
        )
    assert failure.value.kind == "memory_version_conflict"
    assert (await store.get(PROJECT, keep.ref)).entry.title == "Keep"
    assert (await store.get(PROJECT, absorbed.ref)).entry.title == "Absorbed"
    assert read_registry(scope_dir(tmp_path, PROJECT), strict=False).ids == frozenset()


async def test_cross_scope_guard_refuses_a_retired_source(tmp_path: Path) -> None:
    store = FileMemoryStore(tmp_path)
    project_entry = await store.create(PROJECT, draft("Project rule", session="shared", words="shared words"))
    await store.delete(PROJECT, project_entry.ref, project_entry.version)
    rebuilt = draft("Global rule", session="shared", words="shared words")
    assert await store.create_guarded(GLOBAL_SCOPE, rebuilt, (PROJECT,)) is None
    assert await store.list_entries(GLOBAL_SCOPE) == []


async def test_trash_copy_expires_after_thirty_days(tmp_path: Path) -> None:
    directory = tmp_path / "global"
    directory.mkdir()
    now = datetime(2026, 12, 7, tzinfo=UTC)
    fresh = backup_to_trash(directory, "abcdefabcdef", b"fresh", when=now)
    old = backup_to_trash(directory, "0123456789ab", b"old", when=now - timedelta(days=31))
    assert prune_trash(directory, now=now) == 1
    assert fresh.exists() and not old.exists()


async def test_a_deletion_commits_before_best_effort_file_removal(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    store = FileMemoryStore(tmp_path)
    created = await store.create(PROJECT, draft())

    def busy(path: Path) -> None:
        raise OSError("file is busy")

    monkeypatch.setattr(file_store, "_unlink", busy)
    deleted = await store.delete(PROJECT, created.ref, created.version, host="antigravity")
    assert deleted.entry.ref == created.ref
    assert entry_id(created.ref) in read_registry(scope_dir(tmp_path, PROJECT), strict=True).ids
    with pytest.raises(MemoryInputRejected):
        await store.get(PROJECT, created.ref)


async def test_update_guarded_checks_both_scopes_and_rechecks_the_version(tmp_path: Path) -> None:
    store = FileMemoryStore(tmp_path)
    project_entry = await store.create(PROJECT, draft(session="p", words="project words"))
    global_entry = await store.create(GLOBAL_SCOPE, draft(title="Global", session="g", words="global words"))
    current = await store.get(PROJECT, project_entry.ref)
    await store.delete(GLOBAL_SCOPE, global_entry.ref, global_entry.version, host="antigravity")
    blocked = await store.update_guarded(
        PROJECT,
        project_entry.ref,
        current.version,
        draft(session="g", words="global words"),
        (GLOBAL_SCOPE,),
        host="antigravity",
    )
    assert blocked is None
    # The recorded key names session g, so the same words in another session are not blocked.
    updated = await store.update_guarded(
        PROJECT,
        project_entry.ref,
        current.version,
        draft(session="p", words="global words"),
        (GLOBAL_SCOPE,),
        host="antigravity",
    )
    assert updated is not None
    with pytest.raises(MemoryOperationError) as failure:
        await store.update_guarded(
            PROJECT,
            project_entry.ref,
            current.version,
            draft(session="p", words="another"),
            (GLOBAL_SCOPE,),
            host="antigravity",
        )
    assert failure.value.kind == "memory_version_conflict"


async def test_an_update_keeps_every_source_the_entry_already_stored(tmp_path: Path) -> None:
    store = FileMemoryStore(tmp_path)
    created = await store.create(PROJECT, draft("Keep", session="one", words="first words"))
    await store.update(
        PROJECT,
        created.ref,
        created.version,
        draft("Renamed", session="two", words="second words"),
    )
    stored = await store.get(PROJECT, created.ref)
    assert [(quote.text, quote.session) for quote in stored.entry.sources] == [
        ("first words", "one"),
        ("second words", "two"),
    ]
    await store.delete(PROJECT, created.ref, stored.version)
    sources = read_registry(scope_dir(tmp_path, PROJECT), strict=True).sources
    assert {source.session for source in sources} == {"one", "two"}


async def test_a_later_write_retries_removing_a_retired_file(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    store = FileMemoryStore(tmp_path)
    created = await store.create(PROJECT, draft())
    directory = scope_dir(tmp_path, PROJECT)
    retired_path = directory / f"{entry_id(created.ref)}.md"
    real_unlink = file_store._unlink
    busy = True

    def sometimes_busy(path: Path) -> None:
        if busy:
            raise OSError("file is busy")
        real_unlink(path)

    monkeypatch.setattr(file_store, "_unlink", sometimes_busy)
    await store.delete(PROJECT, created.ref, created.version)
    assert retired_path.exists()

    busy = False
    await store.create(PROJECT, draft("Another", session="other", words="other words"))
    assert not retired_path.exists()


async def test_maintenance_sweep_removes_a_retired_file_left_behind(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    store = FileMemoryStore(tmp_path)
    created = await store.create(PROJECT, draft())
    directory = scope_dir(tmp_path, PROJECT)
    retired_path = directory / f"{entry_id(created.ref)}.md"
    real_unlink = file_store._unlink
    busy = True

    def sometimes_busy(path: Path) -> None:
        if busy:
            raise OSError("file is busy")
        real_unlink(path)

    monkeypatch.setattr(file_store, "_unlink", sometimes_busy)
    await store.delete(PROJECT, created.ref, created.version)
    busy = False
    await store.sweep_retired(PROJECT)
    assert not retired_path.exists()


async def test_merge_refuses_more_sources_than_an_entry_can_store(tmp_path: Path) -> None:
    store = FileMemoryStore(tmp_path)
    created = []
    for index in range(13):
        created.append(
            await store.create(PROJECT, draft(title=f"Rule {index}", session=f"s-{index}", words=f"words {index}"))
        )
    keep, others = created[0], created[1:]
    before = {item.entry.ref for item in await store.list_entries(PROJECT)}
    with pytest.raises(MemoryInputRejected):
        await store.merge(
            PROJECT,
            keep.ref,
            keep.version,
            tuple((item.ref, item.version) for item in others),
            MemoryEntryDraft(
                title="Everything",
                body="Too many sources.",
                written_by="user",
                sources=(UserQuote("words 0", "s-0"),),
            ),
        )
    assert {item.entry.ref for item in await store.list_entries(PROJECT)} == before
    assert read_registry(scope_dir(tmp_path, PROJECT), strict=True).ids == frozenset()


def test_registry_encoding_is_deterministic_and_validated() -> None:
    registry = with_retired(read_registry(Path("/nonexistent"), strict=False), ("abcdefabcdef",), ())
    data = encode_registry(registry)
    assert json.loads(data) == {"schema": 3, "ids": ["abcdefabcdef"], "sources": [], "hidden": []}
    directory = Path("/nonexistent")
    with pytest.raises(OSError):
        (directory / "deleted.json").write_bytes(data)
    assert is_retired(registry, "abcdefabcdef")
    with pytest.raises(MemoryOperationError):
        with_retired(registry, ("not-an-id",), ())


async def test_titles_over_the_limit_are_rejected_before_writing(tmp_path: Path) -> None:
    store = FileMemoryStore(tmp_path)
    with pytest.raises(MemoryInputRejected):
        await store.create(PROJECT, draft("x" * (MAX_TITLE + 1)))
    assert await store.list_entries(PROJECT) == []


async def test_registry_name_is_the_only_registry(tmp_path: Path) -> None:
    assert REGISTRY_NAME == "deleted.json"


async def test_deleting_shared_evidence_does_not_block_existing_entry_update(tmp_path: Path) -> None:
    store = FileMemoryStore(tmp_path)
    first = await store.create(PROJECT, draft("First"))
    second = await store.create(PROJECT, draft("Second"))
    await store.delete(PROJECT, first.ref, first.version)
    current = await store.get(PROJECT, second.ref)
    version = await store.update_guarded(PROJECT, second.ref, current.version, draft("Changed"))
    assert version is not None
    assert await store.create_guarded(PROJECT, draft("Replay")) is None


@pytest.mark.parametrize("failure", ["staged", "backup", "published", "capacity"])
async def test_merge_has_one_visible_commit_and_preflights_capacity(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, failure: str
) -> None:
    from chrys.service.memory.storage import deleted

    store = FileMemoryStore(tmp_path)
    first = await store.create(PROJECT, draft("First", session="a"))
    second = await store.create(PROJECT, draft("Second", session="b"))
    directory = scope_dir(tmp_path, PROJECT)
    original = file_store.write_registry
    snapshots = []

    def intercept(path: Path, registry: deleted.DeletedRegistry) -> None:
        original(path, registry)
        snapshots.append({item.entry.title for item in file_store._scan(path, "project")[0]})
        if (failure == "staged" and registry.hidden) or (failure == "published" and registry.ids):
            raise OSError("simulated crash")

    monkeypatch.setattr(file_store, "write_registry", intercept)
    if failure == "backup":

        def interrupt_backup(path: Path, name: str, data: bytes) -> Path:
            assert len(tuple(path.glob("*.md"))) == 3
            snapshots.append({item.entry.title for item in file_store._scan(path, "project")[0]})
            raise OSError("interrupted before publication")

        monkeypatch.setattr(file_store, "backup_to_trash", interrupt_backup)
    if failure == "capacity":
        monkeypatch.setattr(deleted, "MAX_RETIRED_IDS", 1)
    with pytest.raises((OSError, MemoryOperationError)):
        await store.merge(PROJECT, first.ref, first.version, ((second.ref, second.version),), draft("Merged"))
    visible = {item.entry.title for item in await store.list_entries(PROJECT)}
    assert visible == ({"Merged"} if failure == "published" else {"First", "Second"})
    if failure == "capacity":
        assert not (directory / TRASH_DIR).exists()
        assert not (directory / REGISTRY_NAME).exists()
    assert all(snapshot in ({"First", "Second"}, {"Merged"}) for snapshot in snapshots)


async def test_changed_content_with_same_sources_creates_a_separate_entry(tmp_path: Path) -> None:
    store = FileMemoryStore(tmp_path)
    original = MemoryEntryDraft(
        "First", "First rule", "extraction", sources=(UserQuote("some  words", "s", "u"), UserQuote("other", "s", "v"))
    )
    first = await store.create(PROJECT, original)
    replay = MemoryEntryDraft(
        "Rephrased",
        "Other phrasing",
        "extraction",
        sources=(UserQuote("other", "s", "v"), UserQuote("some words", "s", "u")),
    )
    same = await store.create(PROJECT, replay)
    assert same.ref != first.ref and same.created is True
    assert (await store.create(GLOBAL_SCOPE, replay)).created is True


async def test_commit_guard_runs_after_lock_acquisition(tmp_path: Path) -> None:
    calls = []

    def reject() -> None:
        calls.append(True)
        raise MemoryOperationError("memory_store_unavailable", "transcript changed")

    guarded = FileMemoryStore(tmp_path, before_commit=reject)
    with pytest.raises(MemoryOperationError):
        await guarded.create(PROJECT, draft())
    assert calls == [True]
    assert await FileMemoryStore(tmp_path).list_entries(PROJECT) == []


@pytest.mark.parametrize("limit", ["MAX_REGISTRY_BYTES", "MAX_RETIRED_IDS", "MAX_RETIRED_SOURCES"])
async def test_full_registry_rejects_deletion_before_entry_or_trash_changes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, limit: str
) -> None:
    from chrys.service.memory.storage import deleted

    store = FileMemoryStore(tmp_path)
    created = await store.create(PROJECT, draft())
    directory = scope_dir(tmp_path, PROJECT)
    monkeypatch.setattr(deleted, limit, 0)
    with pytest.raises(MemoryOperationError) as error:
        await store.delete(PROJECT, created.ref, created.version, keep_copy=True)
    assert error.value.kind == "memory_full"
    assert (await store.get(PROJECT, created.ref)).version == created.version
    assert not (directory / TRASH_DIR).exists()
    assert not (directory / REGISTRY_NAME).exists()


async def test_two_rules_from_one_user_sentence_are_both_created(tmp_path: Path) -> None:
    store = FileMemoryStore(tmp_path)
    quotes = (UserQuote("Use tabs and run pytest before committing.", "s", item="u1"),)
    first = await store.create(GLOBAL_SCOPE, MemoryEntryDraft("Tabs", "Use tabs.", "extraction", sources=quotes))
    second = await store.create(GLOBAL_SCOPE, MemoryEntryDraft("Tests", "Run pytest.", "extraction", sources=quotes))
    assert first.created and second.created and first.ref != second.ref
    retried = await store.create(GLOBAL_SCOPE, MemoryEntryDraft("Tests", "Run pytest.", "extraction", sources=quotes))
    assert not retried.created and retried.ref == second.ref
