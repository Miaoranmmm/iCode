# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.

"""Stored source caps, and extraction's append rule for entries a request cannot carry back."""

from __future__ import annotations

from pathlib import Path

import pytest

from chrys.service.memory import render
from chrys.service.memory.operations import MemoryWriter, SaveRequest
from chrys.service.memory.storage.file_store import FileMemoryStore
from chrys.service.memory.storage.store import (
    MAX_EVIDENCE,
    MAX_QUOTES,
    MAX_STORED_EVIDENCE,
    MAX_STORED_QUOTES,
    MemoryEntryDraft,
    MemoryInputRejected,
    MemoryScope,
    Quote,
    ReferenceEvidence,
    UserReportEvidence,
)
from chrys.service.memory.verification import (
    ConversationView,
    QuoteClaim,
    ReferenceClaim,
    SourceMessage,
    UserReportClaim,
)

PROJECT = MemoryScope("project", "0123456789abcdef")
NEW = "a later decision"
VIEW = ConversationView((SourceMessage("current", 1, (NEW,)),), "current")
FULL_MESSAGE = "This entry's sources are full; save the new information as a new entry instead."


def quote(text: str, session: str = "s") -> Quote:
    return Quote(text, "message", session)


def claim(text: str = NEW, session: str = "current") -> QuoteClaim:
    return QuoteClaim("user_quotes[0]", "user_quotes[0].candidate", text, session=session)


def intent(quotes: int, **changes: object) -> MemoryEntryDraft:
    return MemoryEntryDraft(
        "intent",
        "Use SQLite",
        "Use the local database.",
        "model",
        quotes=tuple(quote(f"stored words {index}") for index in range(quotes)),
        **changes,
    )


def engineering(evidence: int) -> MemoryEntryDraft:
    return MemoryEntryDraft(
        "engineering",
        "The queue drains on start",
        "The queue drains when the worker starts.",
        "model",
        evidence=tuple(ReferenceEvidence(f"document {index}") for index in range(evidence)),
    )


@pytest.fixture
def store(tmp_path: Path) -> FileMemoryStore:
    return FileMemoryStore(tmp_path / "memory")


@pytest.mark.parametrize("count", [MAX_STORED_QUOTES, MAX_STORED_QUOTES + 1])
async def test_stored_quote_cap_is_twelve(store: FileMemoryStore, count: int) -> None:
    if count > MAX_STORED_QUOTES:
        with pytest.raises(MemoryInputRejected) as caught:
            await store.create(PROJECT, intent(count))
        assert f"at most {MAX_STORED_QUOTES} quotes" in caught.value.message
        assert await store.list_entries(PROJECT) == []
    else:
        saved = await store.create(PROJECT, intent(count))
        stored = await store.get(PROJECT, saved.ref)
        assert len(stored.entry.quotes) == MAX_STORED_QUOTES


@pytest.mark.parametrize("count", [MAX_STORED_EVIDENCE, MAX_STORED_EVIDENCE + 1])
async def test_stored_evidence_cap_is_sixteen(store: FileMemoryStore, count: int) -> None:
    if count > MAX_STORED_EVIDENCE:
        with pytest.raises(MemoryInputRejected) as caught:
            await store.create(PROJECT, engineering(count))
        assert f"at most {MAX_STORED_EVIDENCE} evidence items" in caught.value.message
        assert await store.list_entries(PROJECT) == []
    else:
        saved = await store.create(PROJECT, engineering(count))
        assert len((await store.get(PROJECT, saved.ref)).entry.evidence) == MAX_STORED_EVIDENCE


async def test_request_caps_stay_three_quotes_and_six_evidence(store: FileMemoryStore) -> None:
    writer = MemoryWriter(store, PROJECT, "extraction")
    too_many_quotes = SaveRequest(
        "intent",
        "Use SQLite",
        "Use the local database.",
        user_quotes=(claim(),) * (MAX_QUOTES + 1),
    )
    with pytest.raises(MemoryInputRejected) as caught:
        await writer.save(too_many_quotes, VIEW)
    assert f"user_quotes must be omitted or contain 1-{MAX_QUOTES} quotes" in caught.value.message
    too_many_sources = SaveRequest(
        "engineering",
        "Finding",
        "Conclusion.",
        evidence=(ReferenceClaim("document"),) * (MAX_EVIDENCE + 1),
    )
    with pytest.raises(MemoryInputRejected) as caught:
        await writer.save(too_many_sources, VIEW)
    assert f"evidence must be omitted or contain 1-{MAX_EVIDENCE} items" in caught.value.message
    assert await store.list_entries(PROJECT) == []


async def test_update_appends_when_stored_quotes_exceed_the_request_cap(store: FileMemoryStore) -> None:
    saved = await store.create(PROJECT, intent(5))
    outcome = await MemoryWriter(store, PROJECT, "extraction").save(
        SaveRequest(
            "intent",
            "Use SQLite",
            "Use the local database, now with a second rule.",
            user_quotes=(claim(),),
            ref=saved.ref,
            version=saved.version,
        ),
        VIEW,
    )
    stored = await store.get(PROJECT, saved.ref)
    assert outcome.version == stored.version
    assert stored.entry.quotes == (*intent(5).quotes, Quote(NEW, "message", "current", None, None))


async def test_update_appends_to_engineering_evidence_above_the_request_cap(store: FileMemoryStore) -> None:
    saved = await store.create(PROJECT, engineering(MAX_EVIDENCE + 1))
    await MemoryWriter(store, PROJECT, "extraction").save(
        SaveRequest(
            "engineering",
            "The queue drains on start",
            "The queue drains when the worker starts, at once.",
            evidence=(UserReportClaim(NEW, session="current"),),
            ref=saved.ref,
            version=saved.version,
        ),
        VIEW,
    )
    stored = await store.get(PROJECT, saved.ref)
    assert stored.entry.evidence == (
        *engineering(MAX_EVIDENCE + 1).evidence,
        UserReportEvidence(NEW, "current", None, None),
    )


async def test_update_replaces_sources_up_to_the_request_cap(store: FileMemoryStore) -> None:
    saved = await store.create(PROJECT, intent(MAX_QUOTES))
    await MemoryWriter(store, PROJECT, "extraction").save(
        SaveRequest(
            "intent",
            "Use SQLite",
            "Use the local database, corrected.",
            user_quotes=(claim(),),
            ref=saved.ref,
            version=saved.version,
        ),
        VIEW,
    )
    stored = await store.get(PROJECT, saved.ref)
    assert stored.entry.quotes == (Quote(NEW, "message", "current", None, None),)


async def test_restore_appends_when_stored_quotes_exceed_the_request_cap(store: FileMemoryStore) -> None:
    withdrawn = await store.create(
        PROJECT,
        intent(
            5,
            status="withdrawn",
            status_basis=Quote("Stop using it.", "message", "s", "2026-11-11T00:00:00Z", "withdrawal"),
        ),
    )
    view = ConversationView((SourceMessage("s", 2, (NEW,), at="2026-11-11T02:00:00Z", item="later"),), "s")
    await MemoryWriter(store, PROJECT, "extraction").save(
        SaveRequest(
            "intent",
            "Use SQLite",
            "Use the local database again.",
            user_quotes=(claim(session="s"),),
            ref=withdrawn.ref,
            version=withdrawn.version,
        ),
        view,
    )
    stored = await store.get(PROJECT, withdrawn.ref)
    assert stored.entry.status is None
    assert stored.entry.quotes == (*intent(5).quotes, Quote(NEW, "message", "s", "2026-11-11T02:00:00Z", "later"))


@pytest.mark.parametrize(
    "stored_draft",
    [intent(MAX_STORED_QUOTES), engineering(MAX_STORED_EVIDENCE)],
    ids=["quotes", "evidence"],
)
async def test_append_over_the_stored_cap_is_rejected_without_a_write(
    store: FileMemoryStore, stored_draft: MemoryEntryDraft
) -> None:
    saved = await store.create(PROJECT, stored_draft)
    before = await store.get(PROJECT, saved.ref)
    changes: dict[str, object] = (
        {"user_quotes": (claim(),)}
        if stored_draft.type == "intent"
        else {"evidence": (UserReportClaim(NEW, session="current"),)}
    )
    request = SaveRequest(
        stored_draft.type,
        stored_draft.title,
        "A body that restates the stored rules.",
        ref=saved.ref,
        version=saved.version,
        **changes,
    )
    with pytest.raises(MemoryInputRejected) as caught:
        await MemoryWriter(store, PROJECT, "extraction").save(request, VIEW)
    assert caught.value.message == FULL_MESSAGE
    assert await store.get(PROJECT, saved.ref) == before


async def test_append_that_could_not_be_read_in_one_read_is_rejected(
    store: FileMemoryStore, monkeypatch: pytest.MonkeyPatch
) -> None:
    saved = await store.create(PROJECT, intent(MAX_QUOTES + 2))
    before = await store.get(PROJECT, saved.ref)
    monkeypatch.setattr(render, "_READ_BUDGET", 100)
    with pytest.raises(MemoryInputRejected) as caught:
        await MemoryWriter(store, PROJECT, "extraction").save(
            SaveRequest(
                "intent",
                "Use SQLite",
                "Use the local database, extended.",
                user_quotes=(claim(),),
                ref=saved.ref,
                version=saved.version,
            ),
            VIEW,
        )
    assert caught.value.message == FULL_MESSAGE
    assert await store.get(PROJECT, saved.ref) == before


async def test_appended_sources_still_need_a_new_verified_item(store: FileMemoryStore) -> None:
    stored_quotes = (Quote(NEW, "message", "current"), *(quote(f"stored words {index}") for index in range(4)))
    saved = await store.create(
        PROJECT, MemoryEntryDraft("intent", "Use SQLite", "Use the local database.", "model", quotes=stored_quotes)
    )
    with pytest.raises(MemoryInputRejected) as caught:
        await MemoryWriter(store, PROJECT, "extraction").save(
            SaveRequest(
                "intent",
                "Use SQLite",
                "A reworded body with no new words.",
                user_quotes=(claim(),),
                ref=saved.ref,
                version=saved.version,
            ),
            VIEW,
        )
    assert "Nothing was updated" in caught.value.message
    assert (await store.get(PROJECT, saved.ref)).entry.quotes == stored_quotes
