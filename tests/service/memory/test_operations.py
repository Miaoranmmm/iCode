# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.

"""Explicit read/write permissions and the four front-end operations."""

from __future__ import annotations

from pathlib import Path

import pytest

from chrys.service.memory.operations import DeleteApproval, MemoryReader, MemoryWriter, SaveRequest
from chrys.service.memory.storage.deleted import quote_digest, read_registry
from chrys.service.memory.storage.file_store import FileMemoryStore
from chrys.service.memory.storage.store import (
    GLOBAL_SCOPE,
    MemoryEntryDraft,
    MemoryInputRejected,
    MemoryOperationError,
    MemoryScope,
    UserQuote,
)
from chrys.service.memory.verification import ConversationView, QuoteClaim, SourceMessage

PROJECT = MemoryScope("project", "0123456789abcdef")
VIEW = ConversationView((SourceMessage("s", 1, ("Use SQLite.",), item="u1"),), "s")


async def seed(store: FileMemoryStore, scope: MemoryScope, title: str) -> str:
    saved = await store.create(
        scope, MemoryEntryDraft(title, f"{title} body", "user", sources=(UserQuote(f"{title} words", "s"),))
    )
    return saved.ref


def request(title: str = "Use SQLite") -> SaveRequest:
    return SaveRequest(
        title=title,
        body="Use SQLite locally.",
        sources=(QuoteClaim("sources[0]", "Use SQLite.", session="s"),),
    )


async def test_an_empty_permission_set_reads_nothing(tmp_path: Path) -> None:
    store = FileMemoryStore(tmp_path)
    global_ref = await seed(store, GLOBAL_SCOPE, "Global rule")
    project_ref = await seed(store, PROJECT, "Project rule")
    reader = MemoryReader(store, ())
    page = await reader.search("")
    assert page.entries == () and page.next_cursor is None
    for ref in (global_ref, project_ref):
        with pytest.raises(MemoryInputRejected):
            await reader.read(ref)
    snapshot = await reader.catalog()
    assert snapshot.project == () and snapshot.global_ == ()


async def test_a_project_only_permission_never_sees_global(tmp_path: Path) -> None:
    store = FileMemoryStore(tmp_path)
    global_ref = await seed(store, GLOBAL_SCOPE, "Global rule")
    project_ref = await seed(store, PROJECT, "Project rule")
    reader = MemoryReader(store, (PROJECT,))
    assert [item.ref for item in (await reader.catalog()).global_] == []
    with pytest.raises(MemoryInputRejected):
        await reader.read(global_ref)
    assert [stored.entry.ref for stored in (await reader.search("")).entries] == [project_ref]
    assert (await reader.search("", "global")).entries == ()


async def test_an_empty_writable_set_cannot_save_or_delete(tmp_path: Path) -> None:
    store = FileMemoryStore(tmp_path)
    ref = await seed(store, PROJECT, "Project rule")
    writer = MemoryWriter(store, ())
    with pytest.raises(MemoryOperationError):
        await writer.save(request(), VIEW)
    stored = await store.get(PROJECT, ref)
    with pytest.raises(MemoryOperationError):
        await writer.delete(ref, stored.version, confirm=True)
    assert (await store.get(PROJECT, ref)).entry.title == "Project rule"


async def test_save_needs_sources_for_a_new_entry(tmp_path: Path) -> None:
    store = FileMemoryStore(tmp_path)
    writer = MemoryWriter(store, (PROJECT,), "model")
    with pytest.raises(MemoryInputRejected):
        await writer.save(SaveRequest(title="T", body="B"), VIEW)
    assert await store.list_entries(PROJECT) == []


async def test_update_keeps_stored_sources_and_checks_the_version(tmp_path: Path) -> None:
    store = FileMemoryStore(tmp_path)
    ref = await seed(store, PROJECT, "Project rule")
    stored = await store.get(PROJECT, ref)
    writer = MemoryWriter(store, (PROJECT,), "model")
    outcome = await writer.save(
        SaveRequest(title="Renamed", body="Body", ref=ref, version=stored.version, sources=request().sources), VIEW
    )
    assert outcome.status == "updated"
    updated = await store.get(PROJECT, ref)
    assert updated.entry.title == "Renamed"
    assert updated.entry.sources[: len(stored.entry.sources)] == stored.entry.sources
    with pytest.raises(MemoryOperationError) as failure:
        await writer.save(SaveRequest(title="Again", body="Body", ref=ref, version=stored.version), VIEW)
    assert failure.value.kind == "memory_version_conflict"


async def test_an_update_adds_new_words_without_dropping_the_stored_ones(tmp_path: Path) -> None:
    store = FileMemoryStore(tmp_path)
    ref = await seed(store, PROJECT, "Project rule")
    stored = await store.get(PROJECT, ref)
    two_messages = ConversationView(
        (
            SourceMessage("s", 1, ("Use SQLite.",), item="u1"),
            SourceMessage("s", 2, ("Prefer WAL.",), item="u2"),
        ),
        "s",
    )
    writer = MemoryWriter(store, (PROJECT,), "model")
    outcome = await writer.save(
        SaveRequest(
            title="Use SQLite",
            body="Use SQLite with WAL.",
            ref=ref,
            version=stored.version,
            sources=(QuoteClaim("sources[0]", "Prefer WAL.", session="s"),),
        ),
        two_messages,
    )
    assert outcome.status == "updated"
    assert [quote.text for quote in outcome.sources] == ["Project rule words", "Prefer WAL."]
    updated = await store.get(PROJECT, ref)
    assert [quote.text for quote in updated.entry.sources] == ["Project rule words", "Prefer WAL."]

    # Deleting the entry retires the words behind both the stored and the added source.
    await writer.delete(
        ref,
        updated.version,
        confirm=True,
        approval=DeleteApproval(ref, updated.version, "host-ticket", user_confirmed=True),
    )
    registry = read_registry(store.root / "projects" / str(PROJECT.project_id), strict=True)
    assert {source.digest for source in registry.sources} == {
        quote_digest("Project rule words"),
        quote_digest("Prefer WAL."),
    }


async def test_delete_requires_confirmation_and_a_matching_version(tmp_path: Path) -> None:
    store = FileMemoryStore(tmp_path)
    ref = await seed(store, PROJECT, "Project rule")
    stored = await store.get(PROJECT, ref)
    writer = MemoryWriter(store, (PROJECT,), "model")
    approval = DeleteApproval(ref, stored.version, "host-ticket", user_confirmed=True)
    with pytest.raises(MemoryInputRejected):
        await writer.delete(ref, stored.version, confirm=False, approval=approval)
    with pytest.raises(MemoryInputRejected):
        await writer.delete(ref, stored.version, confirm=True)
    with pytest.raises(MemoryInputRejected):
        await writer.delete(
            ref, stored.version, confirm=True, approval=DeleteApproval(ref, "other", "host-ticket", user_confirmed=True)
        )
    with pytest.raises(MemoryOperationError) as failure:
        await writer.delete(
            ref, "stale", confirm=True, approval=DeleteApproval(ref, "stale", "host-ticket", user_confirmed=True)
        )
    assert failure.value.kind == "memory_version_conflict"
    outcome = await writer.delete(ref, stored.version, confirm=True, approval=approval)
    assert outcome.title == "Project rule"
    assert await store.list_entries(PROJECT) == []


async def test_a_save_without_scope_needs_a_project_workspace(tmp_path: Path) -> None:
    store = FileMemoryStore(tmp_path)
    writer = MemoryWriter(store, (GLOBAL_SCOPE,), "model")
    with pytest.raises(MemoryInputRejected) as failure:
        await writer.save(request(), VIEW)
    assert 'scope="global"' in failure.value.message
    outcome = await writer.save(
        SaveRequest(
            title="Use SQLite",
            body="Use SQLite locally.",
            scope="global",
            sources=(QuoteClaim("sources[0]", "Use SQLite.", session="s"),),
        ),
        VIEW,
    )
    assert outcome.status == "created"


async def test_a_ref_outside_the_writable_set_is_not_found(tmp_path: Path) -> None:
    store = FileMemoryStore(tmp_path)
    ref = await seed(store, GLOBAL_SCOPE, "Global rule")
    stored = await store.get(GLOBAL_SCOPE, ref)
    writer = MemoryWriter(store, (PROJECT,), "model")
    with pytest.raises(MemoryInputRejected):
        await writer.delete(ref, stored.version, confirm=True)
    with pytest.raises(MemoryInputRejected):
        await writer.save(SaveRequest(title="T", body="B", ref=ref, version=stored.version), VIEW)


async def test_semantic_update_needs_current_evidence_but_pin_only_does_not(tmp_path: Path) -> None:
    store = FileMemoryStore(tmp_path)
    ref = await seed(store, PROJECT, "Old")
    current = await store.get(PROJECT, ref)
    writer = MemoryWriter(store, (PROJECT,))
    for sources in (None, (QuoteClaim("sources[0]", "Old words", "s"),)):
        with pytest.raises(MemoryInputRejected):
            await writer.save(SaveRequest("New", "New rule", ref=ref, version=current.version, sources=sources), VIEW)
    result = await writer.save(
        SaveRequest(current.entry.title, current.entry.body, ref=ref, version=current.version, pinned=True), VIEW
    )
    assert (await store.get(PROJECT, ref)).entry.pinned is True
    assert result.sources == current.entry.sources


async def test_ticket_without_ui_approval_needs_current_user_words(tmp_path: Path) -> None:
    store = FileMemoryStore(tmp_path)
    ref = await seed(store, PROJECT, "Old")
    current = await store.get(PROJECT, ref)
    writer = MemoryWriter(store, (PROJECT,))
    approval = DeleteApproval(ref, current.version, "ticket")
    with pytest.raises(MemoryInputRejected):
        await writer.delete(ref, current.version, confirm=True, approval=approval, view=VIEW)
    deletion = ConversationView((SourceMessage("s", 2, ("Delete the Old rule.",)),), "s")
    await writer.delete(
        ref,
        current.version,
        confirm=True,
        approval=approval,
        view=deletion,
        sources=(QuoteClaim("sources[0]", "Delete the Old rule.", "s"),),
    )
    assert await store.list_entries(PROJECT) == []


@pytest.mark.parametrize("field", ["title", "body", "applies_when"])
@pytest.mark.parametrize("excerpt", ["Use SQLite.", "SQLite", "SQLite."])
async def test_same_session_old_quote_cannot_authorize_semantic_update(
    tmp_path: Path, field: str, excerpt: str
) -> None:
    store = FileMemoryStore(tmp_path)
    writer = MemoryWriter(store, (PROJECT,))
    created = await writer.save(request(), VIEW)
    current = await store.get(PROJECT, created.ref)
    fields = {"title": current.entry.title, "body": current.entry.body, "applies_when": current.entry.applies_when}
    fields[field] = "Changed rule"
    with pytest.raises(MemoryInputRejected):
        await writer.save(
            SaveRequest(
                **fields,
                ref=created.ref,
                version=current.version,
                sources=(QuoteClaim("sources[0]", excerpt, "s", "u1"),),
            ),
            VIEW,
        )
    assert await store.get(PROJECT, created.ref) == current


@pytest.mark.parametrize("session,item", [("s", "u2"), ("other", "u1")])
async def test_repeated_words_from_another_message_can_authorize_an_update(
    tmp_path: Path, session: str, item: str
) -> None:
    store = FileMemoryStore(tmp_path)
    writer = MemoryWriter(store, (PROJECT,))
    created = await writer.save(request(), VIEW)
    current = await store.get(PROJECT, created.ref)
    new_view = ConversationView((SourceMessage(session, 2, ("Use SQLite.",), item=item),), session)
    result = await writer.save(
        SaveRequest(
            title=current.entry.title,
            body="Updated SQLite rule.",
            ref=created.ref,
            version=current.version,
            sources=(QuoteClaim("sources[0]", "SQLite", session, item),),
        ),
        new_view,
    )
    assert result.status == "updated"


async def test_normalized_old_excerpt_cannot_authorize_an_update(tmp_path: Path) -> None:
    store = FileMemoryStore(tmp_path)
    writer = MemoryWriter(store, (PROJECT,))
    saved = await store.create(
        PROJECT,
        MemoryEntryDraft(
            "Use SQLite", "Use SQLite locally.", "model", sources=(UserQuote("Use  \uff33\uff31\uff2cite.", "s", "u1"),)
        ),
    )
    current = await store.get(PROJECT, saved.ref)
    with pytest.raises(MemoryInputRejected):
        await writer.save(
            SaveRequest(
                "Changed rule",
                current.entry.body,
                ref=saved.ref,
                version=current.version,
                sources=(QuoteClaim("sources[0]", "Use SQLite", "s", "u1"),),
            ),
            VIEW,
        )
    assert await store.get(PROJECT, saved.ref) == current
