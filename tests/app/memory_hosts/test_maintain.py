# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.

"""One locked maintenance run: authorization, proposals, watermarks and consolidation."""

from __future__ import annotations

import asyncio
import json
import sys
import threading
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace

import pytest

from chrys.app.memory_hosts import maintain
from chrys.app.memory_hosts.antigravity.history import (
    IDLE_SECONDS,
    AntigravityHistoryReader,
    Authorization,
    AuthorizationError,
    authorization_commit,
    authorization_route,
    load_authorizations,
    record_session,
    revoke_session,
    sessions_index_path,
    sessions_lock_path,
)
from chrys.app.memory_hosts.executor_icode import ProposalAnswer, model_route_fingerprint
from chrys.service.memory.extraction import (
    ExtractionBatch,
    ScanResult,
    SessionKey,
    SourceIndex,
    SourceRevision,
    SourceSession,
)
from chrys.service.memory.storage.deleted import quote_digest, read_registry, source_key
from chrys.service.memory.storage.file_store import FileMemoryStore
from chrys.service.memory.storage.store import (
    GLOBAL_SCOPE,
    CreateResult,
    MemoryEntryDraft,
    MemoryScope,
    UserQuote,
)
from chrys.service.memory.verification import ConversationView, SourceMessage
from chrys.service.profiles.models.schema import ModelProfile
from tests.support.secure_files import plant_owner_only_bytes
from tests.support.waiting import wait_for

PROJECT_ID = "0123456789abcdef"
SESSION = "session-1"
PROFILE = "deepseek"


def profile() -> ModelProfile:
    return ModelProfile(
        id=PROFILE,
        name=PROFILE,
        provider="deepseek-openai",
        api_style="responses",
        model_id="test",
        max_context_tokens=200_000,
        max_output_tokens=16_384,
    )


PROFILE_FINGERPRINT = model_route_fingerprint(profile())


def prepared() -> SimpleNamespace:
    return SimpleNamespace(profile=profile())


def project_scope(tmp_path: Path) -> MemoryScope:
    return MemoryScope("project", project_id=PROJECT_ID, root=str(tmp_path))


def message(text: str, *, position: int = 1, session: str = SESSION, item: str = "step-1@1") -> SourceMessage:
    return SourceMessage(session, position, (text,), item=item)


def view(*messages: SourceMessage, session: str = SESSION) -> ConversationView:
    return ConversationView(tuple(messages), session)


def source(
    *messages: SourceMessage, project: MemoryScope, session: str = SESSION, sha: str = "a" * 64
) -> SourceSession:
    return SourceSession(
        SessionKey("antigravity", session),
        project,
        SourceRevision(1, sha),
        tuple(messages),
    )


def batch(scope: MemoryScope, item: SourceSession, rendered: ConversationView) -> ExtractionBatch:
    return ExtractionBatch(scope, (item,), "<material>", SourceIndex(rendered))


def answer(document: dict[str, object]) -> ProposalAnswer:
    return ProposalAnswer(json.dumps(document), {})


async def runner_returning(document: dict[str, object]):
    async def runner(*args: object, **kwargs: object) -> ProposalAnswer:
        return answer(document)

    return runner


async def seed(
    store: FileMemoryStore,
    scope: MemoryScope,
    title: str,
    *,
    body: str | None = None,
    quote: str | None = None,
    pinned: bool = False,
) -> str:
    text = quote or f"Remember {title}."
    result = await store.create(
        scope,
        MemoryEntryDraft(
            title=title,
            body=body or f"{title} applies to future work.",
            written_by="user",
            sources=(UserQuote(text, SESSION),),
            pinned=pinned,
        ),
    )
    return result.ref


def entry_id(ref: str) -> str:
    return ref.split(":", 1)[1]


def registry_ids(store: FileMemoryStore, scope: MemoryScope) -> set[str]:
    path = store.root / ("global" if scope.scope == "global" else f"projects/{scope.project_id}") / "deleted.json"
    if not path.is_file():
        return set()
    return set(json.loads(path.read_text(encoding="utf-8")).get("ids", []))


async def entries(store: FileMemoryStore, scope: MemoryScope) -> dict[str, str]:
    return {stored.entry.title: stored.entry.ref for stored in await store.list_entries(scope)}


# ---------------------------------------------------------------------------
# Versioned authorizations
# ---------------------------------------------------------------------------


def authorization(memory_root: Path, directory: Path, transcript: Path, *, profile_name: str = PROFILE) -> None:
    record_session(
        memory_root,
        conversation_id=SESSION,
        project_id=PROJECT_ID,
        project_dir=str(directory),
        transcript_path=str(transcript),
        model_profile=profile_name,
        profile_id=profile_name,
        profile_fingerprint=PROFILE_FINGERPRINT,
    )


def test_a_legacy_line_and_a_revocation_authorize_nothing(tmp_path: Path) -> None:
    index = sessions_index_path(tmp_path)
    from chrys.app.memory_hosts.runtime_files import ensure_private_directory

    ensure_private_directory(index.parent)
    plant_owner_only_bytes(
        index,
        (json.dumps({"conversation_id": SESSION, "project_id": PROJECT_ID, "transcript_path": "x"}) + "\n").encode(),
    )
    assert load_authorizations(tmp_path) == ()

    authorization(tmp_path, tmp_path, tmp_path / "transcript.jsonl")
    assert [item.conversation_id for item in load_authorizations(tmp_path)] == [SESSION]

    revoke_session(tmp_path, conversation_id=SESSION, project_id=PROJECT_ID)
    assert load_authorizations(tmp_path) == ()


def test_a_malformed_later_line_does_not_shadow_the_good_decision(tmp_path: Path) -> None:
    authorization(tmp_path, tmp_path, tmp_path / "transcript.jsonl")
    with sessions_index_path(tmp_path).open("a", encoding="utf-8") as handle:
        handle.write(json.dumps({"schema": 2, "kind": "authorization", "conversation_id": SESSION}) + "\n")

    loaded = load_authorizations(tmp_path, project_id=PROJECT_ID)
    assert [(item.model_profile, item.project_id) for item in loaded] == [(PROFILE, PROJECT_ID)]


def test_a_route_or_profile_change_is_named_before_a_run(tmp_path: Path) -> None:
    authorization(tmp_path, tmp_path, tmp_path / "transcript.jsonl")
    loaded = load_authorizations(tmp_path)[0]
    assert authorization_route(tmp_path, loaded, project_id=PROJECT_ID, model_profile=PROFILE) is None
    assert authorization_route(tmp_path, loaded, project_id="f" * 16, model_profile=PROFILE) == "route_changed"
    assert authorization_route(tmp_path, loaded, project_id=PROJECT_ID, model_profile="other") == "profile_changed"
    revoke_session(tmp_path, conversation_id=SESSION, project_id=PROJECT_ID)
    assert (
        authorization_route(tmp_path, loaded, project_id=PROJECT_ID, model_profile=PROFILE) == "authorization_revoked"
    )


def test_only_matching_transcripts_are_read_and_recent_ones_are_not_candidates(tmp_path: Path) -> None:
    from chrys.app.memory_hosts.antigravity.history import IDLE_SECONDS, AntigravityHistoryReader

    transcript = tmp_path / "transcript.jsonl"
    transcript.write_text(
        json.dumps(
            {
                "step_index": 0,
                "source": "USER_EXPLICIT",
                "type": "USER_INPUT",
                "status": "DONE",
                "content": "<USER_REQUEST>\nUse tabs.\n</USER_REQUEST>",
            }
        )
        + "\n",
        encoding="utf-8",
    )
    item = Authorization(
        SESSION, PROJECT_ID, str(tmp_path), str(transcript), PROFILE, 1.0, profile_fingerprint=PROFILE_FINGERPRINT
    )
    project = project_scope(tmp_path)
    recent = asyncio.run(AntigravityHistoryReader((item,)).scan(project))
    assert recent.sessions == ()
    assert [diagnostic.kind for diagnostic in recent.diagnostics] == ["active_session"]

    import os
    import time

    old = time.time() - IDLE_SECONDS - 10
    os.utime(transcript, (old, old))
    scanned = asyncio.run(AntigravityHistoryReader((item,)).scan(project))
    assert [session.key.session for session in scanned.sessions] == [SESSION]


# ---------------------------------------------------------------------------
# Phase A: proposals are reviewed, then committed
# ---------------------------------------------------------------------------


async def test_a_verified_proposal_is_created_and_a_short_reply_is_skipped(tmp_path: Path) -> None:
    store = FileMemoryStore(tmp_path)
    scope = project_scope(tmp_path)
    rendered = view(message("Use tabs."), message("ok", position=2, item="step-2@1"))
    created = await maintain._commit_extraction(
        store,
        scope,
        (
            maintain.CreateProposal(
                scope="project",
                title="Use tabs",
                body="Indent with tabs.",
                applies_when=None,
                pinned=False,
                sources=(maintain.SourceClaim("Use tabs.", SESSION, "step-1@1"),),
            ),
            maintain.CreateProposal(
                scope="project",
                title="Short reply",
                body="A reply that cannot stand alone.",
                applies_when=None,
                pinned=False,
                sources=(maintain.SourceClaim("ok", SESSION, "step-2@1"),),
            ),
        ),
        rendered,
    )

    assert created.status == "completed", created.diagnostics
    assert created.counts == {"created": 1, "skipped_short_reply": 1}
    saved = await entries(store, scope)
    assert set(saved) == {"Use tabs"}


async def test_a_failed_proposal_stops_the_batch_without_losing_committed_entries(tmp_path: Path) -> None:
    store = FileMemoryStore(tmp_path)
    scope = project_scope(tmp_path)
    rendered = view(message("Use tabs."))
    report = await maintain._commit_extraction(
        store,
        scope,
        (
            maintain.CreateProposal(
                "project",
                "Use tabs",
                "Indent with tabs.",
                None,
                False,
                (maintain.SourceClaim("Use tabs.", SESSION),),
            ),
            maintain.CreateProposal(
                "project",
                "Invented",
                "Not in the transcript.",
                None,
                False,
                (maintain.SourceClaim("Never said this.", SESSION),),
            ),
            maintain.CreateProposal(
                "project",
                "Never reached",
                "The batch stopped.",
                None,
                False,
                (maintain.SourceClaim("Use tabs.", SESSION),),
            ),
        ),
        rendered,
    )

    assert report.status == "failed"
    assert report.error == "memory_quote_not_found"
    assert set(await entries(store, scope)) == {"Use tabs"}


async def test_an_update_with_a_stale_version_fails_without_a_write(tmp_path: Path) -> None:
    store = FileMemoryStore(tmp_path)
    scope = project_scope(tmp_path)
    ref = await seed(store, scope, "Use tabs")
    current = await store.get(scope, ref)
    rendered = view(message("Use spaces.", item="step-9@1"))
    report = await maintain._commit_extraction(
        store,
        scope,
        (
            maintain.UpdateProposal(
                ref=ref,
                version="stale",
                title="Use spaces",
                body="Indent with spaces.",
                applies_when=None,
                pinned=None,
                sources=(maintain.SourceClaim("Use spaces.", SESSION, "step-9@1"),),
            ),
        ),
        rendered,
    )

    assert report.status == "failed" and report.error == "memory_version_conflict"
    assert (await store.get(scope, ref)).entry.title == current.entry.title


async def test_an_update_without_a_newly_verified_quote_is_skipped(tmp_path: Path) -> None:
    store = FileMemoryStore(tmp_path)
    scope = project_scope(tmp_path)
    ref = await seed(store, scope, "Use tabs")
    current = await store.get(scope, ref)
    report = await maintain._commit_extraction(
        store,
        scope,
        (
            maintain.UpdateProposal(
                ref=ref,
                version=current.version,
                title="Rewritten from old evidence",
                body="No new words support this.",
                applies_when=None,
                pinned=None,
                sources=None,
            ),
        ),
        view(message("Use tabs.")),
    )

    assert report.counts["skipped_no_new_source"] == 1
    after = await store.get(scope, ref)
    assert (after.entry.title, after.version) == (current.entry.title, current.version)


async def test_a_source_retired_in_either_scope_never_resurrects_an_entry(tmp_path: Path) -> None:
    store = FileMemoryStore(tmp_path)
    scope = project_scope(tmp_path)
    await store.retire(GLOBAL_SCOPE, (), (source_key("Use tabs.", host="", item="step-1@1"),))
    rendered = view(message("Use tabs."))
    report = await maintain._commit_extraction(
        store,
        scope,
        (
            maintain.CreateProposal(
                "project",
                "Use tabs",
                "Indent with tabs.",
                None,
                False,
                (maintain.SourceClaim("Use tabs.", SESSION, "step-1@1"),),
            ),
        ),
        rendered,
    )

    assert report.status == "completed"
    assert report.counts == {"skipped_deleted": 1}
    assert await entries(store, scope) == {}


async def test_an_extraction_update_keeps_the_sources_the_entry_already_had(tmp_path: Path) -> None:
    store = FileMemoryStore(tmp_path)
    scope = project_scope(tmp_path)
    ref = await seed(store, scope, "Use tabs")
    current = await store.get(scope, ref)
    rendered = view(message("Remember Use tabs."), message("Use spaces.", position=2, item="step-2@1"))
    report = await maintain._commit_extraction(
        store,
        scope,
        (
            maintain.UpdateProposal(
                ref=ref,
                version=current.version,
                title="Use spaces",
                body="Indent with spaces.",
                applies_when=None,
                pinned=None,
                sources=(maintain.SourceClaim("Use spaces.", SESSION, "step-2@1"),),
            ),
        ),
        rendered,
    )

    assert report.status == "completed", report.diagnostics
    assert report.counts == {"updated": 1}
    updated = await store.get(scope, ref)
    assert [quote.text for quote in updated.entry.sources] == ["Remember Use tabs.", "Use spaces."]

    # Deleting the merged entry retires the stored and the newly added words alike.
    await store.delete(scope, ref, updated.version, host="antigravity")
    registry = read_registry(store.root / f"projects/{PROJECT_ID}", strict=True)
    assert {source.digest for source in registry.sources} == {
        quote_digest("Remember Use tabs."),
        quote_digest("Use spaces."),
    }


def _authorization_lock_is_free(memory_root: Path) -> bool:
    lock = maintain.private_file_lock(sessions_lock_path(memory_root), 0)
    try:
        lock.acquire()
    except TimeoutError:
        return False
    lock.release()
    return True


async def test_a_cancelled_commit_keeps_the_authorization_lock_until_the_write_finishes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    store = FileMemoryStore(tmp_path)
    scope = project_scope(tmp_path)
    transcript = tmp_path / "transcript.jsonl"
    transcript.write_text("", encoding="utf-8")
    authorization(tmp_path, tmp_path, transcript)
    expected = (load_authorizations(tmp_path)[0],)
    started = threading.Event()
    release = threading.Event()
    real_write = FileMemoryStore.create_guarded_sync

    def blocking_write(
        self: FileMemoryStore,
        scope: MemoryScope,
        draft: MemoryEntryDraft,
        other_scopes: Sequence[MemoryScope] = (),
        *,
        host: str = "",
    ) -> CreateResult | None:
        started.set()
        assert release.wait(5)
        return real_write(self, scope, draft, other_scopes, host=host)

    monkeypatch.setattr(FileMemoryStore, "create_guarded_sync", blocking_write)
    task = asyncio.create_task(
        maintain._commit_extraction(
            store,
            scope,
            (
                maintain.CreateProposal(
                    "project",
                    "Use tabs",
                    "Indent with tabs.",
                    None,
                    False,
                    (maintain.SourceClaim("Use tabs.", SESSION, "step-1@1"),),
                ),
            ),
            view(message("Use tabs.")),
            memory_root=tmp_path,
            authorizations=expected,
        )
    )
    await wait_for(started.is_set, timeout=5)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    # The coroutine is gone, but the worker thread still holds the authorization lock while it writes.
    assert _authorization_lock_is_free(tmp_path) is False
    release.set()
    await wait_for(lambda: _authorization_lock_is_free(tmp_path), timeout=5)
    assert set(await entries(store, scope)) == {"Use tabs"}


def test_a_watermark_covers_only_displayed_positions(tmp_path: Path) -> None:
    scope = project_scope(tmp_path)
    first, second = message("Use tabs.", position=1), message("Use spaces.", position=2, item="step-2@1")
    item = source(first, second, project=scope)
    shown = batch(scope, item, view(first))

    partial = maintain._watermark_for(shown, item, 10.0)
    assert partial is not None
    assert (partial.first_position, partial.last_position, partial.complete) == (1, 1, False)
    assert maintain._covered(partial, item) is False
    full = maintain._watermark_for(batch(scope, item, view(first, second)), item, 11.0)
    assert full is not None and full.complete is True
    assert maintain._covered(full, item) is True


@dataclass
class FakeReader:
    item: SourceSession

    async def scan(self, project: MemoryScope) -> ScanResult:
        return ScanResult((self.item,))

    async def revalidate(self, source: SourceSession, **kwargs: object) -> None:
        del source, kwargs
        return

    def authorization(self, key: SessionKey) -> Authorization:
        return Authorization(
            key.session,
            PROJECT_ID,
            str(self.item.project.root or ""),
            "synthetic-transcript",
            PROFILE,
            1.0,
            profile_fingerprint=PROFILE_FINGERPRINT,
        )


async def test_a_half_batch_failure_does_not_advance_the_watermark(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    scope = project_scope(tmp_path)
    transcript = tmp_path / "transcript.jsonl"
    transcript.write_text("", encoding="utf-8")
    item = source(message("Use tabs."), project=scope)
    monkeypatch.setattr(
        maintain,
        "load_authorizations",
        lambda root, project_id=None, *, host="antigravity": (
            Authorization(
                SESSION,
                PROJECT_ID,
                str(tmp_path),
                str(transcript),
                PROFILE,
                1.0,
                profile_fingerprint=PROFILE_FINGERPRINT,
            ),
        ),
    )
    monkeypatch.setattr(maintain, "AntigravityHistoryReader", lambda authorizations: FakeReader(item))
    from contextlib import nullcontext

    from chrys.app.memory_hosts.history import HistorySnapshot

    monkeypatch.setattr(maintain, "read_snapshot", lambda path: HistorySnapshot(item.revision, ()))
    monkeypatch.setattr(maintain, "transcript_signature", lambda path: (1, 1, 1, 1))
    monkeypatch.setattr(maintain, "authorization_commit", lambda root, authorizations: nullcontext())
    runner = await runner_returning(
        {
            "proposals": [
                {
                    "action": "create",
                    "scope": "project",
                    "title": "Use tabs",
                    "body": "Indent with tabs.",
                    "sources": [{"text": "Use tabs.", "session": SESSION}],
                },
                {
                    "action": "create",
                    "scope": "project",
                    "title": "Bad",
                    "body": "Not in the source.",
                    "sources": [{"text": "Never said.", "session": SESSION}],
                },
            ]
        }
    )

    report = await maintain._phase_extraction(
        memory_root=tmp_path,
        project=scope,
        project_dir=tmp_path,
        model_profile=PROFILE,
        prepared=prepared(),
        runner=runner,
        watermarks={},
        now=100.0,
    )

    assert report.status == "failed" and report.error == "memory_quote_not_found"
    assert report.watermarks == {}
    assert set(await entries(FileMemoryStore(tmp_path), scope)) == {"Use tabs"}


async def test_a_successful_batch_advances_the_watermark(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    scope = project_scope(tmp_path)
    transcript = tmp_path / "transcript.jsonl"
    transcript.write_text("", encoding="utf-8")
    item = source(message("Use tabs."), project=scope)
    monkeypatch.setattr(
        maintain,
        "load_authorizations",
        lambda root, project_id=None, *, host="antigravity": (
            Authorization(
                SESSION,
                PROJECT_ID,
                str(tmp_path),
                str(transcript),
                PROFILE,
                1.0,
                profile_fingerprint=PROFILE_FINGERPRINT,
            ),
        ),
    )
    monkeypatch.setattr(maintain, "AntigravityHistoryReader", lambda authorizations: FakeReader(item))
    from contextlib import contextmanager

    from chrys.app.memory_hosts.history import HistorySnapshot
    from chrys.service.memory.storage import file_store

    held = []
    parsed = []
    original = file_store.scope_locks

    def snapshot(path):
        assert not held, "Full transcript parsing must happen outside commit locks"
        parsed.append(path)
        return HistorySnapshot(item.revision, ())

    @contextmanager
    def authorization_guard(root, authorizations):
        held.append("authorization")
        try:
            yield
        finally:
            held.pop()

    @contextmanager
    def scope_guard(root, scopes):
        with original(root, scopes):
            held.append("scope")
            try:
                yield
            finally:
                held.pop()

    monkeypatch.setattr(file_store, "scope_locks", scope_guard)
    monkeypatch.setattr(maintain, "read_snapshot", snapshot)
    monkeypatch.setattr(maintain, "transcript_signature", lambda path: (1, 1, 1, 1))
    monkeypatch.setattr(maintain, "authorization_commit", authorization_guard)
    runner = await runner_returning(
        {
            "proposals": [
                {
                    "action": "create",
                    "scope": "project",
                    "title": "Use tabs",
                    "body": "Indent with tabs.",
                    "sources": [{"text": "Use tabs.", "session": SESSION}],
                }
            ]
        }
    )

    report = await maintain._phase_extraction(
        memory_root=tmp_path,
        project=scope,
        project_dir=tmp_path,
        model_profile=PROFILE,
        prepared=prepared(),
        runner=runner,
        watermarks={},
        now=100.0,
    )

    assert parsed
    assert report.status == "completed", report.diagnostics
    watermark = report.watermarks[SESSION]
    assert (watermark.first_position, watermark.last_position, watermark.complete) == (1, 1, True)
    assert watermark.sha256 == "a" * 64
    assert maintain.load_state(tmp_path).project(PROJECT_ID).extraction.watermarks[SESSION] == watermark


async def test_extraction_prompt_exposes_entry_versions_for_updates(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    store = FileMemoryStore(tmp_path)
    scope = project_scope(tmp_path)
    existing_ref = await seed(store, scope, "Use tabs", quote="Remember Use tabs.")
    existing = await store.get(scope, existing_ref)
    transcript = tmp_path / "transcript.jsonl"
    transcript.write_text("", encoding="utf-8")
    item = source(message("Use spaces instead.", item="step-9@1"), project=scope)
    monkeypatch.setattr(
        maintain,
        "load_authorizations",
        lambda root, project_id=None, *, host="antigravity": (
            Authorization(
                SESSION,
                PROJECT_ID,
                str(tmp_path),
                str(transcript),
                PROFILE,
                1.0,
                profile_fingerprint=PROFILE_FINGERPRINT,
            ),
        ),
    )
    monkeypatch.setattr(maintain, "AntigravityHistoryReader", lambda authorizations: FakeReader(item))
    from contextlib import nullcontext

    from chrys.app.memory_hosts.history import HistorySnapshot

    monkeypatch.setattr(maintain, "read_snapshot", lambda path: HistorySnapshot(item.revision, ()))
    monkeypatch.setattr(maintain, "transcript_signature", lambda path: (1, 1, 1, 1))
    monkeypatch.setattr(maintain, "authorization_commit", lambda root, authorizations: nullcontext())
    seen_prompts: list[str] = []

    async def runner(
        _prepared: maintain.PreparedProfile,
        prompt: str,
        *,
        instructions: str,
        timeout_seconds: float,
        before_send: object,
    ) -> ProposalAnswer:
        del instructions, timeout_seconds, before_send
        seen_prompts.append(prompt)
        return ProposalAnswer(
            text=json.dumps(
                {
                    "proposals": [
                        {
                            "action": "update",
                            "ref": existing_ref,
                            "version": existing.version,
                            "title": "Use spaces",
                            "body": "Indent with spaces.",
                            "sources": [{"text": "Use spaces instead.", "session": SESSION, "item": "step-9@1"}],
                        }
                    ]
                }
            ),
            usage={},
        )

    report = await maintain._phase_extraction(
        memory_root=tmp_path,
        project=scope,
        project_dir=tmp_path,
        model_profile=PROFILE,
        prepared=prepared(),
        runner=runner,
        watermarks={},
        now=100.0,
    )

    assert report.status == "completed", report.diagnostics
    assert report.counts == {"updated": 1}
    assert len(seen_prompts) == 1
    assert f"{existing_ref} (version {existing.version}" in seen_prompts[0]
    updated = await store.get(scope, existing_ref)
    assert updated.entry.title == "Use spaces"


# ---------------------------------------------------------------------------
# Phase B: consolidation
# ---------------------------------------------------------------------------


async def review(
    tmp_path: Path,
    scope: MemoryScope,
    document: dict[str, object],
) -> maintain.PhaseReport:
    runner = await runner_returning(document)
    return await maintain._phase_review(
        memory_root=tmp_path,
        project=scope,
        project_dir=tmp_path,
        prepared=prepared(),
        runner=runner,
        now=100.0,
    )


async def test_a_merge_keeps_one_entry_and_retires_the_absorbed_ones(tmp_path: Path) -> None:
    store = FileMemoryStore(tmp_path)
    scope = project_scope(tmp_path)
    keep = await seed(store, scope, "Use tabs", body="Indent with tabs, always.", quote="Use tabs.")
    absorb = await seed(store, scope, "Use tabs", body="Indent with tabs, always.", quote="Keep tabs.")
    keep_stored, absorb_stored = await store.get(scope, keep), await store.get(scope, absorb)
    report = await review(
        tmp_path,
        scope,
        {
            "proposals": [
                {
                    "action": "merge",
                    "keep": {"ref": keep, "version": keep_stored.version},
                    "absorb": [{"ref": absorb, "version": absorb_stored.version}],
                    "title": "Use tabs",
                    "body": "Indent with tabs, always.",
                    "applies_when": None,
                }
            ]
        },
    )

    assert report.status == "completed", report.diagnostics
    assert report.counts["merged"] == 1
    entries_now = await entries(store, scope)
    assert set(entries_now) == {"Use tabs"}
    kept = await store.get(scope, entries_now["Use tabs"])
    assert kept.entry.body == "Indent with tabs, always."
    assert {quote.text for quote in kept.entry.sources} == {"Use tabs.", "Keep tabs."}
    assert entry_id(absorb) in registry_ids(store, scope)
    assert list((store.root / f"projects/{PROJECT_ID}/.trash").iterdir())


async def test_a_stale_absorbed_version_leaves_the_library_untouched(tmp_path: Path) -> None:
    store = FileMemoryStore(tmp_path)
    scope = project_scope(tmp_path)
    keep = await seed(store, scope, "Use tabs")
    absorb = await seed(store, scope, "Tabs again")
    keep_stored = await store.get(scope, keep)
    before = {stored.entry.ref: stored.entry.body for stored in await store.list_entries(scope)}
    report = await review(
        tmp_path,
        scope,
        {
            "proposals": [
                {
                    "action": "merge",
                    "keep": {"ref": keep, "version": keep_stored.version},
                    "absorb": [{"ref": absorb, "version": "stale"}],
                    "title": keep_stored.entry.title,
                    "body": keep_stored.entry.body,
                    "applies_when": None,
                }
            ]
        },
    )

    assert report.status == "completed"
    assert report.counts["skipped"] == 1
    after = {stored.entry.ref: stored.entry.body for stored in await store.list_entries(scope)}
    assert after == before
    assert registry_ids(store, scope) == set()


async def test_unpin_conflict_keeps_both_entries_and_clears_only_the_project_pin(tmp_path: Path) -> None:
    store = FileMemoryStore(tmp_path)
    scope = project_scope(tmp_path)
    first = await seed(store, scope, "Prefer tabs", pinned=True)
    second = await seed(store, scope, "Prefer spaces", pinned=True)
    versions = [(ref, (await store.get(scope, ref)).version) for ref in (first, second)]
    report = await review(
        tmp_path,
        scope,
        {
            "proposals": [
                {
                    "action": "unpin_conflict",
                    "entries": [{"ref": ref, "version": version} for ref, version in versions],
                }
            ]
        },
    )

    assert report.status == "completed", report.diagnostics
    assert report.counts["unpinned"] == 2
    stored = await store.list_entries(scope)
    assert {item.entry.title for item in stored} == {"Prefer tabs", "Prefer spaces"}
    assert all(not item.entry.pinned for item in stored)


async def test_delete_to_trash_backs_up_then_retires_the_entry(tmp_path: Path) -> None:
    store = FileMemoryStore(tmp_path)
    scope = project_scope(tmp_path)
    ref = await seed(store, scope, "Duplicate")
    await seed(store, scope, "Duplicate", quote="Duplicate again.")
    version = (await store.get(scope, ref)).version
    report = await review(
        tmp_path,
        scope,
        {"proposals": [{"action": "delete_to_trash", "ref": ref, "version": version, "reason": "duplicate"}]},
    )

    assert report.status == "completed", report.diagnostics
    assert report.counts["deleted"] == 1
    assert set(await entries(store, scope)) == {"Duplicate"}
    assert entry_id(ref) in registry_ids(store, scope)
    assert list((store.root / f"projects/{PROJECT_ID}/.trash").iterdir())


async def test_a_global_duplicate_may_merge_inside_its_own_scope(tmp_path: Path) -> None:
    store = FileMemoryStore(tmp_path)
    keep = await seed(store, GLOBAL_SCOPE, "Use English", body="Write user-facing text in English.")
    absorb = await seed(
        store, GLOBAL_SCOPE, "Use English", body="Write user-facing text in English.", quote="Continue in English."
    )
    keep_stored, absorb_stored = await store.get(GLOBAL_SCOPE, keep), await store.get(GLOBAL_SCOPE, absorb)
    report = await review(
        tmp_path,
        project_scope(tmp_path),
        {
            "proposals": [
                {
                    "action": "merge",
                    "keep": {"ref": keep, "version": keep_stored.version},
                    "absorb": [{"ref": absorb, "version": absorb_stored.version}],
                    "title": "Use English",
                    "body": "Write user-facing text in English.",
                    "applies_when": None,
                }
            ]
        },
    )

    assert report.status == "completed", report.diagnostics
    assert {item.entry.title for item in await store.list_entries(GLOBAL_SCOPE)} == {"Use English"}


async def test_a_cross_scope_merge_is_rejected_before_any_write(tmp_path: Path) -> None:
    store = FileMemoryStore(tmp_path)
    scope = project_scope(tmp_path)
    project_ref = await seed(store, scope, "Project rule")
    global_ref = await seed(store, GLOBAL_SCOPE, "Global rule")
    project_stored = await store.get(scope, project_ref)
    report = await review(
        tmp_path,
        scope,
        {
            "proposals": [
                {
                    "action": "merge",
                    "keep": {"ref": project_ref, "version": project_stored.version},
                    "absorb": [{"ref": global_ref, "version": (await store.get(GLOBAL_SCOPE, global_ref)).version}],
                    "title": "Merged",
                    "body": "Merged.",
                    "applies_when": None,
                }
            ]
        },
    )

    assert report.status == "completed"
    assert report.counts["skipped"] == 1
    assert {item.entry.title for item in await store.list_entries(scope)} == {"Project rule"}
    assert {item.entry.title for item in await store.list_entries(GLOBAL_SCOPE)} == {"Global rule"}


async def test_review_prunes_trash_older_than_thirty_days(tmp_path: Path) -> None:
    scope = project_scope(tmp_path)
    trash = tmp_path / "projects" / PROJECT_ID / ".trash"
    trash.mkdir(parents=True)
    old = trash / "20200101T000000Z-abcdef123456.md"
    old.write_text("old", encoding="utf-8")
    recent = trash / "recent.md"
    recent.write_text("new", encoding="utf-8")

    report = await review(tmp_path, scope, {"proposals": []})

    assert report.status == "no_entries"
    assert not old.exists()
    assert recent.exists()


async def test_a_damaged_deletion_registry_stops_before_the_model_or_a_write(tmp_path: Path) -> None:
    store = FileMemoryStore(tmp_path)
    scope = project_scope(tmp_path)
    await seed(store, scope, "Use tabs")
    global_dir = store.root / "global"
    global_dir.mkdir(parents=True)
    plant_owner_only_bytes(global_dir / "deleted.json", b"{not json")
    calls: list[object] = []

    async def runner(*args: object, **kwargs: object) -> ProposalAnswer:
        calls.append(args)
        return answer({"proposals": []})

    report = await maintain._phase_review(
        memory_root=tmp_path,
        project=scope,
        project_dir=tmp_path,
        prepared=prepared(),
        runner=runner,
        now=100.0,
    )

    assert report.status == "failed" and report.error == "memory_registry_unavailable"
    assert calls == []
    assert set(await entries(store, scope)) == {"Use tabs"}


# ---------------------------------------------------------------------------
# Scheduling and state
# ---------------------------------------------------------------------------


def read_state(tmp_path: Path) -> maintain.MaintenanceState:
    return maintain.load_state(tmp_path)


def test_a_busy_lock_skips_without_touching_the_state(tmp_path: Path) -> None:
    state = maintain.MaintenanceState()
    state.project(PROJECT_ID).extraction.last_attempt = 5.0
    state.project(PROJECT_ID).review.last_success = 6.0
    maintain.save_state(tmp_path, state)
    lock = maintain.private_file_lock(tmp_path / maintain.LOCK_NAME, 0)
    lock.acquire()
    try:
        assert (
            maintain.maybe_start(
                tmp_path,
                project_dir=tmp_path,
                project_id=PROJECT_ID,
                model_profile=PROFILE,
                now=100.0,
            )
            == "busy"
        )
        assert (
            maintain.maybe_start(
                tmp_path,
                project_dir=tmp_path,
                project_id=PROJECT_ID,
                model_profile=PROFILE,
                active_count=200,
                now=100.0,
            )
            == "busy"
        )
    finally:
        lock.release()

    project = read_state(tmp_path).project(PROJECT_ID)
    assert project.extraction.last_attempt == 5.0
    assert project.review.last_success == 6.0


def test_a_due_run_is_claimed_and_the_detached_launcher_gets_the_contract(tmp_path: Path) -> None:
    launched: list[tuple[Path, Path, str, str, Path]] = []
    log = maintain.log_path(tmp_path, PROJECT_ID)

    def launcher(root: Path, directory: Path, project_id: str, model: str, log_path: Path) -> int:
        launched.append((root, directory, project_id, model, log_path))
        return 4242

    assert (
        maintain.maybe_start(
            tmp_path,
            project_dir=tmp_path,
            project_id=PROJECT_ID,
            model_profile=PROFILE,
            now=100.0,
            launcher=launcher,
        )
        == "launched"
    )
    assert launched == [(tmp_path, tmp_path, PROJECT_ID, PROFILE, log)]
    project = read_state(tmp_path).project(PROJECT_ID)
    assert (project.job.state, project.job.pid) == ("launched", 4242)

    # A second trigger while the child owns the claim must not spawn again.
    assert (
        maintain.maybe_start(
            tmp_path,
            project_dir=tmp_path,
            project_id=PROJECT_ID,
            model_profile=PROFILE,
            now=101.0,
            launcher=launcher,
        )
        == "not_due"
    )
    assert len(launched) == 1


def test_a_not_due_project_does_not_launch_and_a_high_entry_count_wakes_review(tmp_path: Path) -> None:
    launched: list[int] = []

    def launcher(*args: object) -> int:
        launched.append(1)
        return 1

    state = maintain.MaintenanceState()
    project = maintain._project_state(state, PROJECT_ID)
    project.extraction.last_attempt = 100.0
    project.review.last_success = 100.0
    maintain.save_state(tmp_path, state)
    assert (
        maintain.maybe_start(
            tmp_path,
            project_dir=tmp_path,
            project_id=PROJECT_ID,
            model_profile=PROFILE,
            active_count=10,
            now=110.0,
            launcher=launcher,
        )
        == "not_due"
    )
    assert launched == []

    assert (
        maintain.maybe_start(
            tmp_path,
            project_dir=tmp_path,
            project_id=PROJECT_ID,
            model_profile=PROFILE,
            active_count=151,
            now=110.0,
            launcher=launcher,
        )
        == "launched"
    )
    assert launched == [1]


def test_a_failed_launch_is_recorded_for_diagnostics(tmp_path: Path) -> None:
    def launcher(*args: object) -> int:
        raise OSError("spawn failed")

    assert (
        maintain.maybe_start(
            tmp_path,
            project_dir=tmp_path,
            project_id=PROJECT_ID,
            model_profile=PROFILE,
            now=100.0,
            launcher=launcher,
        )
        == "launch_failed"
    )
    job = read_state(tmp_path).project(PROJECT_ID).job
    assert job.state == "launch_failed"
    assert "spawn failed" not in (job.message or "")
    assert "OSError" in (job.message or "")


def test_an_abandoned_claim_is_reconciled_to_an_interrupted_diagnostic(tmp_path: Path) -> None:
    state = maintain.MaintenanceState()
    project = maintain._project_state(state, PROJECT_ID)
    project.job = maintain.JobState(state="launched", at=10.0)
    maintain.save_state(tmp_path, state)
    assert (
        maintain.maybe_start(
            tmp_path,
            project_dir=tmp_path,
            project_id=PROJECT_ID,
            model_profile=PROFILE,
            now=10.0 + maintain.LAUNCH_GRACE_SECONDS + 1,
            launcher=lambda *args: 1,
        )
        == "launched"
    )
    assert read_state(tmp_path).project(PROJECT_ID).job.state == "launched"


def test_a_due_job_is_started_detached_from_the_terminal(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    recorded: dict[str, object] = {}

    class Process:
        pid = 999

        def __init__(self, argv: list[str], **kwargs: object) -> None:
            recorded["argv"] = argv
            recorded.update(kwargs)

    monkeypatch.setattr(maintain.subprocess, "Popen", Process)
    pid = maintain._launch(tmp_path, tmp_path, PROJECT_ID, PROFILE, maintain.log_path(tmp_path, PROJECT_ID))

    assert pid == 999
    assert recorded["stdin"] is maintain.subprocess.DEVNULL
    if sys.platform == "win32":
        assert recorded["creationflags"] == (
            maintain.subprocess.DETACHED_PROCESS | maintain.subprocess.CREATE_NEW_PROCESS_GROUP
        )
    else:
        assert recorded["start_new_session"] is True
    argv = recorded["argv"]
    assert isinstance(argv, list)
    assert argv[:4] == [sys.executable, "-m", "chrys.app.memory_hosts.maintain", "--project"]
    assert "--automatic" in argv
    log = maintain.log_path(tmp_path, PROJECT_ID)
    assert log.is_file()


def test_authorization_generation_and_cursor_are_persisted(tmp_path: Path) -> None:
    transcript = tmp_path / "transcript.jsonl"
    transcript.write_text("", encoding="utf-8")
    record_session(
        tmp_path,
        conversation_id="conv-1",
        project_id=PROJECT_ID,
        project_dir=str(tmp_path),
        transcript_path=str(transcript),
        model_profile=PROFILE,
        profile_id="canonical-profile",
        profile_fingerprint=PROFILE_FINGERPRINT,
        cursor=2,
    )
    record_session(
        tmp_path,
        conversation_id="conv-1",
        project_id=PROJECT_ID,
        project_dir=str(tmp_path),
        transcript_path=str(transcript),
        model_profile=PROFILE,
        profile_id="canonical-profile",
        profile_fingerprint=PROFILE_FINGERPRINT,
        cursor=4,
    )
    latest = load_authorizations(tmp_path, project_id=PROJECT_ID)[-1]
    assert (latest.profile_id, latest.generation, latest.cursor) == ("canonical-profile", 2, 4)
    snapshot = load_authorizations(tmp_path, project_id=PROJECT_ID)
    revoke_session(tmp_path, conversation_id="conv-1", project_id=PROJECT_ID)
    with pytest.raises(AuthorizationError), authorization_commit(tmp_path, snapshot):
        pass


def test_a_reauthorization_cursor_hides_messages_from_before_the_decision(tmp_path: Path) -> None:
    import os
    import time

    transcript = tmp_path / "transcript.jsonl"
    for step, text in enumerate(("First request.", "Second request.")):
        with transcript.open("a", encoding="utf-8") as handle:
            handle.write(
                json.dumps(
                    {
                        "type": "USER_INPUT",
                        "status": "DONE",
                        "step_index": step,
                        "source": "USER_EXPLICIT",
                        "content": f"<USER_REQUEST>\n{text}\n</USER_REQUEST>",
                    }
                )
                + "\n"
            )
    old = time.time() - IDLE_SECONDS - 10
    os.utime(transcript, (old, old))
    authorization = Authorization(
        SESSION,
        PROJECT_ID,
        str(tmp_path),
        str(transcript),
        PROFILE,
        1.0,
        profile_id=PROFILE,
        profile_fingerprint=PROFILE_FINGERPRINT,
        generation=1,
        cursor=1,
    )
    scanned = asyncio.run(AntigravityHistoryReader((authorization,)).scan(project_scope(tmp_path)))
    assert [[message.position for message in session.messages] for session in scanned.sessions] == [[2]]


def test_a_truncated_message_is_resumed_from_its_covered_character_offset(tmp_path: Path) -> None:
    scope = project_scope(tmp_path)
    item = source(message("x" * 5000), project=scope)
    shown = batch(scope, item, view(SourceMessage(SESSION, 1, ("x" * 2000,), item="step-1@1")))
    partial = maintain._watermark_for(shown, item, 10.0)
    assert partial is not None
    assert (partial.complete, partial.last_chars) == (False, 2000)
    assert len(partial.prefix_sha256) == 64
    resumed = maintain._resume_source(item, partial)
    assert resumed is not None
    assert [len(fragment) for fragment in resumed.messages[0].fragments] == [3000]
    assert maintain._covered(partial, item) is False
    rest = batch(scope, resumed, view(SourceMessage(SESSION, 1, ("x" * 3000,), item="step-1@1")))
    full = maintain._watermark_for(rest, resumed, 11.0, previous=partial, original=item)
    assert full is not None
    assert (full.complete, full.last_chars) == (True, 5000)
    assert maintain._covered(full, item) is True


def test_an_appended_message_resumes_from_the_covered_offset(tmp_path: Path) -> None:
    scope = project_scope(tmp_path)
    first = message("Use tabs.", position=1)
    second = message("Keep tabs.", position=2, item="step-2@1")
    item = source(first, second, project=scope)
    watermark = maintain._watermark_for(batch(scope, item, view(first, second)), item, 10.0)
    assert watermark is not None and watermark.complete is True

    third = message("Always tabs.", position=3, item="step-3@1")
    appended = SourceSession(item.key, scope, SourceRevision(2, "b" * 64), (first, second, third))
    resumed = maintain._resume_source(appended, watermark)

    assert resumed is not None
    assert [each.position for each in resumed.messages] == [3]
    assert maintain._covered(watermark, appended) is False
    extended = maintain._watermark_for(batch(scope, resumed, view(third)), resumed, 11.0, watermark, original=appended)
    assert extended is not None and extended.complete is True
    assert (extended.last_position, extended.last_chars) == (3, len("Always tabs."))


def test_a_changed_covered_prefix_restarts_the_session(tmp_path: Path) -> None:
    scope = project_scope(tmp_path)
    first = message("Use tabs.", position=1)
    second = message("Keep tabs.", position=2, item="step-2@1")
    item = source(first, second, project=scope)
    watermark = maintain._watermark_for(batch(scope, item, view(first, second)), item, 10.0)
    assert watermark is not None

    changed = message("Use spaces.", position=1)
    rewritten = SourceSession(item.key, scope, SourceRevision(2, "c" * 64), (changed, second))
    resumed = maintain._resume_source(rewritten, watermark)

    assert resumed is not None
    assert [each.position for each in resumed.messages] == [1, 2]


def test_a_long_session_watermark_stays_compact(tmp_path: Path) -> None:
    scope = project_scope(tmp_path)
    messages = tuple(message(f"Rule {index}.", position=index, item=f"step-{index}@1") for index in range(1, 501))
    item = source(*messages, project=scope)
    watermark = maintain._watermark_for(batch(scope, item, view(*messages)), item, 10.0)
    assert watermark is not None and watermark.complete is True

    state = maintain.MaintenanceState()
    state.project(PROJECT_ID).extraction.watermarks[SESSION] = watermark
    document = json.loads(maintain._encode_state(state))
    row = document["projects"][PROJECT_ID]["extraction"]["watermarks"][SESSION]

    assert "covered" not in row
    assert len(json.dumps(row)) < 1024


def test_a_legacy_per_message_watermark_still_loads_and_resumes(tmp_path: Path) -> None:
    scope = project_scope(tmp_path)
    item = source(message("Use tabs."), project=scope)
    legacy = {
        "schema": 1,
        "projects": {
            PROJECT_ID: {
                "extraction": {
                    "watermarks": {
                        SESSION: {
                            "sha256": item.revision.sha256,
                            "first_position": 1,
                            "last_position": 1,
                            "complete": True,
                            "at": 5.0,
                            "covered": [[1, 0, len("Use tabs.")]],
                        }
                    }
                }
            }
        },
    }
    maintain.state_path(tmp_path).write_text(json.dumps(legacy), encoding="utf-8")

    loaded = maintain.load_state(tmp_path).project(PROJECT_ID).extraction.watermarks[SESSION]
    assert (loaded.last_position, loaded.last_part, loaded.last_chars) == (1, 0, len("Use tabs."))
    assert loaded.prefix_sha256 == ""
    assert maintain._resume_source(item, loaded) is None


def test_a_state_over_the_read_limit_is_never_written(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(maintain, "STATE_MAX_BYTES", 64)
    state = maintain.MaintenanceState()
    state.project(PROJECT_ID).last_run = {"diagnostics": ["x" * 200]}

    with pytest.raises(maintain.MaintenanceError) as failure:
        maintain.save_state(tmp_path, state)

    assert failure.value.kind == "state_full"
    assert not maintain.state_path(tmp_path).exists()


async def test_a_busy_scope_lock_does_not_consume_the_failure_backoff(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(maintain, "prepare_profile", lambda profile, cap: prepared())

    async def busy(*args: object, **kwargs: object) -> maintain.PhaseReport:
        return maintain.PhaseReport("extraction", status="busy", error="memory_store_busy")

    monkeypatch.setattr(maintain, "_phase_extraction", busy)
    report = await maintain.maintain(
        tmp_path,
        project_dir=tmp_path,
        model_profile=PROFILE,
        phases=("extraction",),
        profile_resolver=lambda selector: profile(),
        now=100.0,
    )

    assert (report.status, report.exit_code) == ("busy", 0)
    phase = read_state(tmp_path).project(report.project_id).extraction
    assert (phase.failures, phase.backoff_until, phase.last_attempt, phase.last_status) == (0, 0.0, 0.0, "busy")


async def test_an_oversized_library_runs_review_before_extraction(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(maintain, "prepare_profile", lambda profile, cap: prepared())
    calls: list[str] = []

    async def phase(name: str) -> maintain.PhaseReport:
        calls.append(name)
        return maintain.PhaseReport(name, status="completed")

    monkeypatch.setattr(maintain, "_phase_extraction", lambda **kwargs: phase("extraction"))
    monkeypatch.setattr(maintain, "_phase_review", lambda **kwargs: phase("review"))
    await maintain.maintain(
        tmp_path,
        project_dir=tmp_path,
        model_profile=PROFILE,
        profile_resolver=lambda selector: profile(),
        active_count=200,
        now=100.0,
    )

    assert calls == ["review", "extraction"]


async def test_a_duplicate_is_not_deleted_when_its_sibling_applies_only_elsewhere(tmp_path: Path) -> None:
    store = FileMemoryStore(tmp_path)
    scope = project_scope(tmp_path)
    first = await store.create(
        scope,
        MemoryEntryDraft(
            title="Use tabs",
            body="Indent with tabs.",
            written_by="user",
            sources=(UserQuote("Use tabs in Python.", SESSION),),
            applies_when="Python files",
        ),
    )
    await store.create(
        scope,
        MemoryEntryDraft(
            title="Use tabs",
            body="Indent with tabs.",
            written_by="user",
            sources=(UserQuote("Use tabs in Rust.", SESSION),),
            applies_when="Rust files",
        ),
    )
    report = await review(
        tmp_path,
        scope,
        {
            "proposals": [
                {"action": "delete_to_trash", "ref": first.ref, "version": first.version, "reason": "duplicate"}
            ]
        },
    )

    assert report.status == "completed"
    assert report.counts["skipped"] == 1
    assert len(await store.list_entries(scope)) == 2


async def test_a_static_deletion_needs_a_verifiable_excerpt_of_the_right_specification(tmp_path: Path) -> None:
    store = FileMemoryStore(tmp_path)
    scope = project_scope(tmp_path)
    (tmp_path / "GEMINI.md").write_text("# Rules\n\nDo not Always use tabs.\n", encoding="utf-8")
    ref = await seed(store, scope, "Use tabs", body="Always use tabs.")
    version = (await store.get(scope, ref)).version
    missing = await review(
        tmp_path,
        scope,
        {
            "proposals": [
                {
                    "action": "delete_to_trash",
                    "ref": ref,
                    "version": version,
                    "reason": "static_specification",
                    "evidence": "Always use tabs.",
                }
            ]
        },
    )
    assert (missing.counts["skipped"], missing.diagnostics[-1]) == (1, "static_evidence_unverified")
    assert set(await entries(store, scope)) == {"Use tabs"}
    (tmp_path / "GEMINI.md").write_text("# Rules\n\nAlways use tabs.\n", encoding="utf-8")
    verified = await review(
        tmp_path,
        scope,
        {
            "proposals": [
                {
                    "action": "delete_to_trash",
                    "ref": ref,
                    "version": version,
                    "reason": "static_specification",
                    "evidence": "Always use tabs.",
                }
            ]
        },
    )
    assert (verified.counts["deleted"], set(await entries(store, scope))) == (1, set())

    global_store = FileMemoryStore(tmp_path)
    global_ref = await seed(global_store, GLOBAL_SCOPE, "Global legacy", body="A project-only rule.")
    global_version = (await global_store.get(GLOBAL_SCOPE, global_ref)).version
    project_only = await review(
        tmp_path,
        scope,
        {
            "proposals": [
                {
                    "action": "delete_to_trash",
                    "ref": global_ref,
                    "version": global_version,
                    "reason": "static_specification",
                    "evidence": "Always use tabs.",
                }
            ]
        },
    )
    # A project file cannot justify retiring a rule that outlives the project.
    assert (project_only.counts["skipped"], project_only.diagnostics[-1]) == (1, "static_evidence_unverified")
    assert global_ref in {item.entry.ref for item in await global_store.list_entries(GLOBAL_SCOPE)}


async def test_a_manual_run_under_a_busy_lock_reports_busy(tmp_path: Path) -> None:
    lock = maintain.private_file_lock(tmp_path / maintain.LOCK_NAME, 0)
    lock.acquire()
    try:
        report = await maintain.maintain(
            tmp_path,
            project_dir=tmp_path,
            project_id=PROJECT_ID,
            model_profile=PROFILE,
            profile_resolver=lambda selector: profile(),
        )
    finally:
        lock.release()
    assert (report.status, report.phases) == ("busy", [])


async def test_a_failed_phase_is_recorded_in_maintain_state(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(maintain, "prepare_profile", lambda profile, cap: prepared())

    async def failed(*args: object, **kwargs: object) -> maintain.PhaseReport:
        return maintain.PhaseReport("extraction", status="failed", error="model_call_failed")

    async def skipped(*args: object, **kwargs: object) -> maintain.PhaseReport:
        return maintain.PhaseReport("review", status="no_entries")

    monkeypatch.setattr(maintain, "_phase_extraction", failed)
    monkeypatch.setattr(maintain, "_phase_review", skipped)
    report = await maintain.maintain(
        tmp_path,
        project_dir=tmp_path,
        project_id=None,
        model_profile=PROFILE,
        profile_resolver=lambda selector: profile(),
        now=100.0,
    )

    assert report.exit_code == 1
    project = read_state(tmp_path).project(report.project_id)
    assert project.job.state == "failed"
    assert project.extraction.last_status == "failed"
    assert project.extraction.last_error == "model_call_failed"
    assert project.extraction.failures == 1
    assert project.extraction.backoff_until > 100.0
    assert project.last_run["phase"] == "review"


async def test_review_still_runs_after_extraction_fails(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(maintain, "prepare_profile", lambda profile, cap: prepared())
    calls: list[str] = []

    async def failed(*args: object, **kwargs: object) -> maintain.PhaseReport:
        calls.append("extraction")
        return maintain.PhaseReport("extraction", status="failed", error="model_call_failed")

    async def completed(*args: object, **kwargs: object) -> maintain.PhaseReport:
        calls.append("review")
        return maintain.PhaseReport("review", status="completed")

    monkeypatch.setattr(maintain, "_phase_extraction", failed)
    monkeypatch.setattr(maintain, "_phase_review", completed)
    report = await maintain.maintain(
        tmp_path,
        project_dir=tmp_path,
        model_profile=PROFILE,
        profile_resolver=lambda selector: profile(),
        now=100.0,
    )

    assert calls == ["extraction", "review"]
    assert [phase.phase for phase in report.phases] == ["extraction", "review"]
    assert report.status == "failed"


async def test_an_unconfigured_model_profile_skips_without_burning_the_cooldown(tmp_path: Path) -> None:
    state = maintain.MaintenanceState()
    maintain.save_state(tmp_path, state)
    report = await maintain.maintain(
        tmp_path,
        project_dir=tmp_path,
        model_profile=None,
        profile_resolver=lambda selector: None,
        now=100.0,
    )
    assert report.status == "no_authorization"
    assert maintain.load_state(tmp_path).project(report.project_id).extraction.last_attempt == 0.0


async def test_a_route_change_stops_before_writing(tmp_path: Path) -> None:
    report = await maintain.maintain(
        tmp_path,
        project_dir=tmp_path,
        project_id="f" * 16,
        model_profile=PROFILE,
        profile_resolver=lambda selector: profile(),
        now=100.0,
    )
    assert report.status == "route_changed"
    assert report.exit_code == 1


def test_only_an_allowed_deletion_reason_parses() -> None:
    assert maintain.parse_json_object('```json\n{"proposals": []}\n```') == {"proposals": []}
    with pytest.raises(maintain.ProposalError):
        maintain.parse_json_object("no object")
    with pytest.raises(maintain.ProposalError):
        maintain.parse_review_proposals(
            {"proposals": [{"action": "delete_to_trash", "ref": "project:abc", "version": "v", "reason": "old"}]}
        )


@pytest.mark.parametrize("target", ["../outside.md", "/tmp/outside.md", "~/outside.md", "link.md"])
def test_repository_instruction_pointer_stays_bounded_and_inside_project(tmp_path: Path, target: str) -> None:
    project = tmp_path / "project"
    project.mkdir()
    outside = tmp_path / "outside.md"
    outside.write_text("private", encoding="utf-8")
    instruction = project / "GEMINI.md"
    instruction.write_text(f"@[rules]({target})", encoding="utf-8")
    if target == "link.md":
        (project / "link.md").symlink_to(outside)
    with pytest.raises((ValueError, OSError)):
        maintain._read_instruction_text(instruction, project_dir=project)
    instruction.write_text("x" * (64 * 1024 + 1), encoding="utf-8")
    with pytest.raises(ValueError):
        maintain._read_instruction_text(instruction, project_dir=project)
    instruction.write_text("@[rules](rules.md)", encoding="utf-8")
    (project / "rules.md").write_text("safe rules", encoding="utf-8")
    assert maintain._read_instruction_text(instruction, project_dir=project) == "safe rules"


async def test_unpin_validates_all_versions_before_changing_any_pin(tmp_path: Path) -> None:
    store = FileMemoryStore(tmp_path)
    scope = project_scope(tmp_path)
    first = await seed(store, scope, "First", pinned=True)
    second = await seed(store, scope, "Second", pinned=True)
    current = await store.get(scope, first)
    report = await review(
        tmp_path,
        scope,
        {
            "proposals": [
                {
                    "action": "unpin_conflict",
                    "entries": [{"ref": first, "version": current.version}, {"ref": second, "version": "stale"}],
                }
            ]
        },
    )
    assert "memory_version_conflict" in report.diagnostics
    assert all(item.entry.pinned for item in await store.list_entries(scope))
    with pytest.raises(maintain.ProposalError):
        maintain.parse_review_proposals(
            {"proposals": [{"action": "unpin_conflict", "entries": [{"ref": first, "version": current.version}]}]}
        )


def test_truncated_message_does_not_skip_its_tail_for_a_later_message(tmp_path: Path) -> None:
    from chrys.service.memory.extraction import render_batch

    scope = project_scope(tmp_path)
    item = source(message("x" * 5000), message("later", position=2, item="next"), project=scope)
    rendered = render_batch(scope, (item,), 100_000)
    shown = rendered.batch
    mark = maintain._watermark_for(shown, item, 1.0)
    assert mark is not None
    assert (mark.last_position, mark.last_chars, mark.complete) == (1, 2000, False)
    resumed = maintain._resume_source(item, mark)
    assert resumed is not None
    assert resumed.messages[0].fragments == ("x" * 3000,)
    assert resumed.messages[1].fragments == ("later",)


def test_session_decisions_compact_and_cli_revocation_is_reachable(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    for _ in range(5):
        record_session(
            tmp_path,
            conversation_id=SESSION,
            project_id=PROJECT_ID,
            project_dir=str(tmp_path),
            transcript_path=str(tmp_path / "transcript"),
            model_profile=PROFILE,
            profile_id=PROFILE,
            profile_fingerprint=PROFILE_FINGERPRINT,
        )
    assert len(sessions_index_path(tmp_path).read_text(encoding="utf-8").splitlines()) == 1
    assert load_authorizations(tmp_path)[0].generation == 5
    monkeypatch.setattr(maintain, "bootstrap_runtime", lambda project_root, apply_patches, setup_telemetry: None)
    assert maintain.main(["--memory-dir", str(tmp_path), "--revoke-session", SESSION]) == 0
    assert load_authorizations(tmp_path) == ()
    assert len(sessions_index_path(tmp_path).read_text(encoding="utf-8").splitlines()) == 1


def test_state_capacity_prunes_only_obsolete_session_watermarks(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    state = maintain.MaintenanceState()
    phase = state.project(PROJECT_ID).extraction
    mark = maintain.Watermark("antigravity", "a" * 64, 1, 1, True, 1.0)
    phase.watermarks["revoked"] = mark
    empty_size = len(maintain._encode_state(maintain.MaintenanceState(projects={PROJECT_ID: maintain.ProjectState()})))
    monkeypatch.setattr(maintain, "STATE_MAX_BYTES", empty_size + 20)
    maintain.save_state(tmp_path, state)
    assert maintain.load_state(tmp_path).project(PROJECT_ID).extraction.watermarks == {}


def test_full_session_snapshot_leaves_the_previous_decision_readable(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from chrys.app.memory_hosts.antigravity import history

    record_session(
        tmp_path,
        conversation_id=SESSION,
        project_id=PROJECT_ID,
        project_dir=str(tmp_path),
        transcript_path=str(tmp_path / "transcript"),
        model_profile=PROFILE,
        profile_id=PROFILE,
        profile_fingerprint=PROFILE_FINGERPRINT,
    )
    before = sessions_index_path(tmp_path).read_bytes()
    monkeypatch.setattr(history, "MAX_INDEX_BYTES", len(before) + 1)
    with pytest.raises(AuthorizationError):
        record_session(
            tmp_path,
            conversation_id="new",
            project_id=PROJECT_ID,
            project_dir=str(tmp_path),
            transcript_path=str(tmp_path / "transcript"),
            model_profile=PROFILE,
            profile_id=PROFILE,
            profile_fingerprint=PROFILE_FINGERPRINT,
        )
    assert sessions_index_path(tmp_path).read_bytes() == before
    assert load_authorizations(tmp_path)[0].conversation_id == SESSION


@pytest.mark.parametrize("failure", ["later_batch", "unexpected_later_batch", "state_full", "rewind"])
async def test_extraction_commit_boundaries_preserve_entries_and_watermarks(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, failure: str
) -> None:
    from contextlib import contextmanager, nullcontext

    from chrys.app.memory_hosts.history import HistorySnapshot
    from chrys.service.memory.storage import file_store

    scope = project_scope(tmp_path)
    first_message = message("Use tabs.")
    second_message = message("Use spaces.", position=2, item="step-2")
    item = source(first_message, second_message, project=scope)
    auth = FakeReader(item).authorization(item.key)
    monkeypatch.setattr(maintain, "load_authorizations", lambda root, project_id=None, *, host="antigravity": (auth,))
    monkeypatch.setattr(maintain, "AntigravityHistoryReader", lambda authorizations: FakeReader(item))
    monkeypatch.setattr(maintain, "authorization_commit", lambda root, authorizations: nullcontext())
    changed = []
    monkeypatch.setattr(
        maintain,
        "read_snapshot",
        lambda path: HistorySnapshot(SourceRevision(2, "b" * 64) if changed else item.revision, ()),
    )
    monkeypatch.setattr(maintain, "transcript_signature", lambda path: (1, 1, 1, 2 if changed else 1))
    batches = (batch(scope, item, view(first_message)), batch(scope, item, view(second_message)))
    monkeypatch.setattr(
        maintain, "build_batches", lambda project, sources, budget, *, profile, max_batches, oversize_selection: batches
    )
    calls = []

    async def runner(prepared, prompt, *, instructions, timeout_seconds, before_send):
        calls.append(prompt)
        if len(calls) == 2:
            # The earlier batch's progress must already survive process exit.
            assert maintain.load_state(tmp_path).project(PROJECT_ID).extraction.watermarks[SESSION].last_position == 1
            if failure == "unexpected_later_batch":
                raise RuntimeError("unexpected failure")
            raise maintain.ProposalError("invalid_proposal", "later batch failed")
        return ProposalAnswer(
            text=json.dumps(
                {
                    "proposals": [
                        {
                            "action": "create",
                            "scope": "project",
                            "title": "Tabs",
                            "body": "Use tabs.",
                            "sources": [{"text": "Use tabs.", "session": SESSION}],
                        }
                    ]
                }
            ),
            usage={},
        )

    if failure == "state_full":
        monkeypatch.setattr(maintain, "STATE_MAX_BYTES", 1)
    if failure == "rewind":
        original = file_store.scope_locks

        @contextmanager
        def rewind(root, scopes):
            with original(root, scopes):
                changed.append(True)
                yield

        monkeypatch.setattr(file_store, "scope_locks", rewind)
    kwargs = {
        "memory_root": tmp_path,
        "project": scope,
        "project_dir": tmp_path,
        "model_profile": PROFILE,
        "prepared": prepared(),
        "runner": runner,
        "watermarks": {},
        "now": 100.0,
    }
    if failure == "unexpected_later_batch":
        monkeypatch.setattr(maintain, "bind_project", lambda path: scope)
        monkeypatch.setattr(maintain, "prepare_profile", lambda model, tokens: prepared())
        report = await maintain.maintain(
            tmp_path,
            project_dir=tmp_path,
            project_id=PROJECT_ID,
            model_profile=PROFILE,
            phases=("extraction",),
            now=100.0,
            runner=runner,
            profile_resolver=lambda selector: profile(),
        )
        assert report.status == "failed"
        assert maintain.load_state(tmp_path).project(PROJECT_ID).extraction.watermarks[SESSION].last_position == 1
    elif failure == "state_full":
        with pytest.raises(maintain.MaintenanceError, match="read limit"):
            await maintain._phase_extraction(**kwargs)
    else:
        report = await maintain._phase_extraction(**kwargs)
        assert report.status == "failed"
    active = await FileMemoryStore(tmp_path).list_entries(scope)
    assert len(active) == (1 if failure in {"later_batch", "unexpected_later_batch"} else 0)
    if failure not in {"later_batch", "unexpected_later_batch"}:
        assert not maintain.state_path(tmp_path).exists()


@pytest.mark.parametrize("change", ["authorization_changed", "transcript_changed"])
async def test_batch_change_during_later_source_preparation_prevents_model_send(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, change: str
) -> None:
    import os
    import time

    def prepare_sources() -> None:
        old = time.time() - IDLE_SECONDS - 10
        for session in ("first", "second"):
            transcript = tmp_path / f"{session}.jsonl"
            plant_owner_only_bytes(
                transcript,
                (
                    json.dumps(
                        {
                            "type": "USER_INPUT",
                            "status": "DONE",
                            "step_index": 1,
                            "source": "USER_EXPLICIT",
                            "content": "<USER_REQUEST>Use SQLite.</USER_REQUEST>",
                        }
                    )
                    + "\n"
                ).encode("utf-8"),
            )
            modified = old + (1 if session == "first" else 0)
            os.utime(transcript, (modified, modified))
            record_session(
                tmp_path,
                conversation_id=session,
                project_id=PROJECT_ID,
                project_dir=str(tmp_path),
                transcript_path=str(transcript),
                model_profile=PROFILE,
                profile_id=PROFILE,
                profile_fingerprint=PROFILE_FINGERPRINT,
            )

    await asyncio.to_thread(prepare_sources)
    checked: list[str] = []
    original = AntigravityHistoryReader.revalidate

    async def revalidate(
        self: AntigravityHistoryReader,
        source: SourceSession,
        *,
        require_idle: bool,
        memory_root: Path | None = None,
        model_profile: str | None = None,
    ) -> str | None:
        reason = await original(
            self, source, require_idle=require_idle, memory_root=memory_root, model_profile=model_profile
        )
        if not require_idle:
            return reason
        assert reason is None
        checked.append(source.key.session)
        if source.key.session == "second":
            assert checked == ["first", "second"]
            if change == "authorization_changed":
                await asyncio.to_thread(revoke_session, tmp_path, conversation_id="first", project_id=PROJECT_ID)
            else:
                (tmp_path / "first.jsonl").write_text("", encoding="utf-8")
        return reason

    monkeypatch.setattr(AntigravityHistoryReader, "revalidate", revalidate)
    sent: list[str] = []

    async def runner(prepared, prompt, *, instructions, timeout_seconds, before_send):
        sent.append(prompt)
        return answer({"proposals": []})

    report = await maintain._phase_extraction(
        memory_root=tmp_path,
        project=project_scope(tmp_path),
        project_dir=tmp_path,
        model_profile=PROFILE,
        prepared=prepared(),
        runner=runner,
        watermarks={},
        now=100.0,
    )
    assert checked == ["first", "second"]
    assert sent == []
    assert report.status == "skipped"
    assert change in report.diagnostics
    assert report.watermarks == {}
    assert not maintain.state_path(tmp_path).exists()


def test_state_capacity_never_prunes_migrated_baselines(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    state = maintain.MaintenanceState()
    mark = maintain.Watermark(
        sha256="a" * 64, first_position=0, last_position=2**63 - 1, complete=True, at=1.0, baseline=True
    )
    state.project(PROJECT_ID).extraction.watermarks["old-v1"] = mark
    maintain.save_state(tmp_path, state)
    before = maintain.state_path(tmp_path).read_bytes()
    state.project(PROJECT_ID).extraction.watermarks["revoked"] = maintain.Watermark(
        sha256="b" * 64, first_position=1, last_position=1, complete=True, at=2.0
    )
    monkeypatch.setattr(maintain, "STATE_MAX_BYTES", len(before))
    maintain.save_state(tmp_path, state)
    assert maintain.load_state(tmp_path).project(PROJECT_ID).extraction.watermarks == {"old-v1": mark}
    monkeypatch.setattr(maintain, "STATE_MAX_BYTES", len(before) - 1)
    with pytest.raises(maintain.MaintenanceError):
        maintain.save_state(tmp_path, state)
    assert state.project(PROJECT_ID).extraction.watermarks["old-v1"] == mark
    assert maintain.state_path(tmp_path).read_bytes() == before
