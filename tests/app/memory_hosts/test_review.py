# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.

"""Whole-library review v2 contracts using private real stores and offline executors."""

from __future__ import annotations

import asyncio
import json
import os
import stat
import sys
import time
from collections.abc import Sequence
from dataclasses import dataclass, field, replace
from datetime import UTC, datetime
from pathlib import Path

import pytest

from chrys.app.memory_hosts import executor_icode, review
from chrys.app.memory_hosts.extract import ExtractionOptions, run_extraction
from chrys.app.memory_hosts.review import (
    REVIEW_POLICY,
    ReviewWriter,
    run_review,
    window_text,
)
from chrys.app.memory_hosts.review_state import (
    REVIEW_VERSION,
    ReviewRecord,
    ReviewState,
    load_state,
    save_state,
)
from chrys.app.memory_hosts.schemas import (
    ConsolidateRequest,
    ConsolidateTarget,
    MarkReviewedItem,
    MarkReviewedRequest,
)
from chrys.foundation.text.tokenizer import MixedLanguageTokenizer
from chrys.foundation.util.lock import FileLock
from chrys.service.memory.extraction import (
    ExtractionResult,
    ProjectRunLock,
    SessionKey,
    SourceRevision,
    SourceSession,
)
from chrys.service.memory.operations import MemoryReader, SaveRequest
from chrys.service.memory.project import bind_project
from chrys.service.memory.render import render_entry_with_completeness
from chrys.service.memory.storage import file_store
from chrys.service.memory.storage.file_store import FileMemoryStore
from chrys.service.memory.storage.layout import scope_directory
from chrys.service.memory.storage.store import (
    GLOBAL_SCOPE,
    Context,
    FileEvidence,
    MemoryEntryDraft,
    MemoryInputRejected,
    MemoryOperationError,
    MemoryScope,
    Quote,
    ReferenceEvidence,
    StoredMemory,
    ToolResultEvidence,
    utc_text,
)
from chrys.service.memory.usage import UsageLog, UsageRecord
from chrys.service.memory.verification import ConversationView, QuoteClaim, SourceMessage
from tests.app.memory_hosts.executor_fakes import ClientFactory, ScriptedWire, call, response
from tests.app.memory_hosts.test_extract import PROFILE, Executor, Reader, result
from tests.support.secure_files import plant_owner_only_bytes
from tests.support.waiting import ENGINE_TURN_TIMEOUT, wait_for


@dataclass
class Library:
    project: Path
    root: Path
    scope: MemoryScope
    store: FileMemoryStore
    refs: list[str] = field(default_factory=list)

    async def seed(
        self,
        *,
        scope: MemoryScope | None = None,
        type: str = "intent",
        quotes: int = 1,
        quote_sessions: Sequence[str | None] | None = None,
        sessionless: bool = False,
        body: str = "Keep rules precise.",
        title: str | None = None,
        written_by: str = "extraction",
        context: Context | None = None,
        evidence: tuple = (),
        applies_when: str | None = None,
        quote_at: str | None = None,
        topic: str | None = None,
    ) -> str:
        index = len(self.refs)
        if type == "intent":
            items = []
            for position in range(quotes):
                session = (
                    quote_sessions[position]
                    if quote_sessions is not None
                    else (None if sessionless else f"session-{index}-{position}")
                )
                items.append(
                    Quote(f"Words {index} {position}", "message" if session is not None else "cli", session, quote_at)
                )
            quote_field, evidence_field = tuple(items), ()
        else:
            quote_field, evidence_field = (), evidence or (ReferenceEvidence(f"https://example.invalid/{index}"),)
        saved = await self.store.create(
            scope or self.scope,
            MemoryEntryDraft(
                type,
                title or f"Rule {index}",
                body,
                written_by,
                applies_when=applies_when,
                quotes=quote_field,
                context=context,
                evidence=evidence_field,
                topic=topic,
            ),
        )
        self.refs.append(saved.ref)
        return saved.ref

    async def entry(self, ref: str, scope: MemoryScope | None = None) -> StoredMemory:
        if scope is None:
            scope = GLOBAL_SCOPE if ref.startswith("global:") else self.scope
        return await self.store.get(scope, ref)


@pytest.fixture
async def library(tmp_path: Path) -> Library:
    project = tmp_path / "project"
    await asyncio.to_thread(project.mkdir)
    return Library(
        project,
        tmp_path / "memory",
        await asyncio.to_thread(bind_project, str(project)),
        FileMemoryStore(tmp_path / "memory"),
    )


async def consolidate(
    reader: MemoryReader,
    writer: ReviewWriter,
    items: Sequence[StoredMemory],
    *,
    title: str = "Combined rule",
):
    for item in items:
        await writer.read(reader, item.entry.ref)
    return await writer.consolidate(
        ConsolidateRequest(
            keep_ref=items[0].entry.ref,
            keep_version=items[0].version,
            others=tuple(ConsolidateTarget(item.entry.ref, item.version) for item in items[1:]),
            title=title,
            body="Rewritten rule.",
            applies_when="All original scenarios.",
        )
    )


@dataclass
class Offline:
    action: str = "none"
    calls: int = 0
    prompts: list[str] = field(default_factory=list)

    async def entries(self, reader: MemoryReader) -> list[StoredMemory]:
        return (await reader.search("", "all")).entries

    async def run(self, prompt: str, reader: MemoryReader, writer: ReviewWriter, policy) -> ExtractionResult:
        self.calls += 1
        self.prompts.append(prompt)
        entries = await self.entries(reader)
        if self.action == "failure":
            return result("failed")
        if self.action == "limited":
            await writer.mark_reviewed(
                MarkReviewedRequest(
                    tuple(
                        MarkReviewedItem(item.entry.ref, item.version, "Checked before the limit") for item in entries
                    )
                )
            )
            return result("turn_limited")
        if self.action == "mark_all":
            await writer.mark_reviewed(
                MarkReviewedRequest(
                    tuple(MarkReviewedItem(item.entry.ref, item.version, "Checked") for item in entries)
                )
            )
        elif self.action == "mark_then_fail":
            item = entries[0]
            await writer.mark_reviewed(
                MarkReviewedRequest((MarkReviewedItem(item.entry.ref, item.version, "Checked"),))
            )
            return result("failed")
        elif self.action == "consolidate":
            await consolidate(reader, writer, sorted(entries[:3], key=lambda item: item.entry.ref))
        elif self.action == "conflict":
            first, second = entries
            await writer.read(reader, first.entry.ref)
            await writer.read(reader, second.entry.ref)
            await writer.note_conflict(
                first.entry.ref, first.version, second.entry.ref, second.version, "Suspected duplicate"
            )
        return result()


async def run(library: Library, executor: Offline, **options):
    return await run_review(library.project, library.root, PROFILE, executor=executor, **options)


def reports_dir(library: Library) -> Path:
    return library.root / "review" / "reports" / str(library.scope.project_id)


def report_file(library: Library, report) -> Path:
    return reports_dir(library) / f"{report.run_id}.json"


def originals_file(library: Library, report) -> Path:
    return review.originals_path(library.root, str(library.scope.project_id))


def window_refs(prompt: str) -> list[str]:
    body = prompt.split("<review_window>\n")[1].split("\n</review_window>")[0]
    return [line.split(" · ", 1)[0] for line in body.splitlines() if " · version " in line]


def stamp(days_ago: float = 0, seconds_ahead: float = 0) -> str:
    return utc_text(datetime.fromtimestamp(time.time() - days_ago * 86_400 + seconds_ahead, UTC))


async def test_empty_and_single_entry_with_topic_never_start_model(library):
    runner = Offline()
    first = await run(library, runner)
    assert first.status == "nothing_to_review"
    assert load_state(library.root, first.project_id).pending_count == 0
    await library.seed(topic="Rules")
    second = await run(library, runner)
    assert second.status == "nothing_to_review"
    assert load_state(library.root, second.project_id).pending_count == 1
    assert runner.calls == 0


async def test_idle_runs_count_only_windowed_runs_that_record_nothing(library):
    first = await library.seed(topic="Rules")
    second = await library.seed(topic="Rules")
    runner = Offline()
    report = await run(library, runner)
    assert report.status == "completed"
    assert load_state(library.root, report.project_id).idle_runs == 1
    assert (await run(library, Offline())).status == "completed"
    assert load_state(library.root, report.project_id).idle_runs == 2
    marked = Offline("mark_all")
    report = await run(library, marked)
    state = load_state(library.root, report.project_id)
    assert state.reviewed == {
        ref: ReviewRecord((await library.entry(ref)).version, state.reviewed[ref].at) for ref in (first, second)
    }
    assert state.pending_count == 0 and state.idle_runs == 0
    assert {item["ref"] for item in report.reviewed} == {first, second}
    for _ in range(2):
        assert (await run(library, Offline())).status == "nothing_to_review"
        assert load_state(library.root, report.project_id).idle_runs == 0
    assert marked.calls == 1


async def test_catalog_is_compact_and_omits_body_and_applies_when(library):
    await library.seed(title="First rule", body="Body marker stays out of the catalog.")
    ref = await library.seed(title="第二规则", body="Another body.", context=Context("Proposal", "session-context"))
    item = await library.entry(ref)
    version = await library.store.update(
        library.scope, ref, item.version, replace(item.entry.draft(), title="先查找再读取", applies_when="搜索代码时")
    )
    assert version
    runner = Offline()
    await run(library, runner)
    catalog = runner.prompts[0].split("<review_catalog>\n")[1].split("\n</review_catalog>")[0]
    rows = [json.loads(line) for line in catalog.splitlines()]
    assert len(rows) == 2
    assert all(
        set(row)
        == {
            "ref",
            "type",
            "scope",
            "title",
            "version",
            "topic",
        }
        for row in rows
    )
    assert all(row["topic"] is None for row in rows)
    assert next(row for row in rows if row["ref"] == ref)["version"] == version
    assert "先查找再读取" in catalog and "\\u5148" not in catalog
    assert "搜索代码时" not in catalog and "Body marker" not in catalog


async def test_window_orders_entries_by_first_source_session(library, monkeypatch):
    stamps = iter(
        [
            "2026-11-11T00:00:00Z",
            "2026-11-12T00:00:00Z",
            "2026-11-13T00:00:00Z",
            "2026-11-09T00:00:00Z",
            "2026-11-10T00:00:00Z",
        ]
    )
    monkeypatch.setattr(file_store, "_now", lambda: next(stamps))
    first = await library.seed(quote_sessions=("s2",))
    second = await library.seed(quote_sessions=("s1",))
    third = await library.seed(quote_sessions=("s2",))
    sessionless_newer = await library.seed(sessionless=True)
    sessionless_older = await library.seed(sessionless=True)
    entries = await library.store.list_entries(library.scope)
    window = window_text(entries, MixedLanguageTokenizer(), 30_000)
    assert [ref for ref, *_ in window.reads] == [
        first,
        third,
        second,
        sessionless_newer,
        sessionless_older,
    ]


async def test_window_budget_stops_before_the_next_entry(library):
    for index in range(3):
        await library.seed(body=f"Rule {index} body.")
    entries = tuple(await library.store.list_entries(library.scope))
    tokenizer = MixedLanguageTokenizer()
    full = window_text(entries, tokenizer, 30_000)
    ordered = [item for item in entries if item.entry.ref in {ref for ref, *_ in full.reads}]
    ordered.sort(key=lambda item: [ref for ref, *_ in full.reads].index(item.entry.ref))
    costs = [tokenizer.count_tokens(render_entry_with_completeness(item)[0] + "\n\n") for item in ordered]
    base = tokenizer.count_tokens(review._WINDOW_OPEN + review._WINDOW_CLOSE)
    window = window_text(entries, tokenizer, base + costs[0] + costs[1])
    assert [ref for ref, *_ in window.reads] == [ordered[0].entry.ref, ordered[1].entry.ref]


async def test_incomplete_entries_are_reported_and_never_windowed(library, monkeypatch):
    from chrys.service.memory import render

    monkeypatch.setattr(render, "_READ_BUDGET", 20_000)
    await library.seed()
    await library.seed()
    quotes = tuple(Quote(f"{'x' * 400}{index:02d}", "message", "session-huge") for index in range(12))
    huge = await library.store.create(
        library.scope, MemoryEntryDraft("intent", "Huge rule", "y" * 500, "extraction", quotes=quotes)
    )
    runner = Offline()
    report = await run(library, runner)
    assert report.status == "completed"
    assert report.entry_count == 3 and report.incomplete_refs == (huge.ref,)
    window = runner.prompts[0].split("<review_window>\n")[1].split("\n</review_window>")[0]
    assert huge.ref not in window and huge.ref in runner.prompts[0]


async def test_a_quarantined_entry_makes_the_run_completed_with_gaps(library):
    await library.seed()
    await library.seed()
    quarantined = "project:badc0ffee001"
    plant_owner_only_bytes(
        scope_directory(library.root, library.scope) / "badc0ffee001.md",
        b"---\nnot: [valid yaml\n---\nBody text.\n",
    )
    report = await run(library, Offline())
    assert report.status == "completed_with_gaps"
    assert [item["ref"] for item in report.unreadable] == [quarantined]
    assert report.unreadable[0]["reason"]


async def test_mark_reviewed_rejects_an_incomplete_read_of_an_already_reviewed_entry(library, monkeypatch):
    from chrys.service.memory import render

    monkeypatch.setattr(render, "_READ_BUDGET", 20_000)
    first = await library.seed()
    await library.seed()
    quotes = tuple(Quote(f"{'x' * 400}{index:02d}", "message", "session-huge") for index in range(12))
    huge = await library.store.create(
        library.scope, MemoryEntryDraft("intent", "Huge rule", "y" * 500, "extraction", quotes=quotes)
    )
    save_state(
        library.root,
        str(library.scope.project_id),
        ReviewState(policy=REVIEW_VERSION, reviewed={huge.ref: ReviewRecord(huge.version, time.time())}),
    )

    class Checked(Offline):
        async def run(self, prompt, reader, writer, policy):
            self.calls += 1
            await writer.read(reader, huge.ref)
            with pytest.raises(MemoryInputRejected) as error:
                await writer.mark_reviewed(
                    MarkReviewedRequest(
                        (
                            MarkReviewedItem(first, (await reader.read(first)).version, "Checked"),
                            MarkReviewedItem(huge.ref, huge.version, "Checked"),
                        )
                    )
                )
            assert huge.ref in str(error.value) and "completely" in str(error.value)
            return result()

    report = await run(library, Checked())
    assert report.status == "completed" and report.reviewed == []
    state = load_state(library.root, report.project_id)
    assert set(state.reviewed) == {huge.ref}


async def test_mark_reviewed_rejects_unread_and_stale_versions_as_one_call(library):
    first = await library.seed()
    second = await library.seed()
    third = await library.seed()

    class Unread(Offline):
        async def run(self, prompt, reader, writer, policy):
            self.calls += 1
            entries = await self.entries(reader)
            windowed = window_refs(prompt)[0]
            with pytest.raises(MemoryInputRejected) as error:
                await writer.mark_reviewed(
                    MarkReviewedRequest(
                        tuple(
                            MarkReviewedItem(item.entry.ref, item.version, "Checked")
                            for item in entries
                            if item.entry.ref != windowed
                        )
                    )
                )
            assert "was not read in this run" in str(error.value)
            return result()

    report = await run(library, Unread(), policy=replace(REVIEW_POLICY, window_tokens=1))
    assert report.status == "completed"
    assert load_state(library.root, report.project_id).reviewed == {}

    class Stale(Offline):
        async def run(self, prompt, reader, writer, policy):
            self.calls += 1
            item = (await self.entries(reader))[0]
            await writer.read(reader, item.entry.ref)
            await library.store.update(
                library.scope, item.entry.ref, item.version, replace(item.entry.draft(), title="Changed elsewhere")
            )
            with pytest.raises(MemoryInputRejected) as error:
                await writer.mark_reviewed(
                    MarkReviewedRequest((MarkReviewedItem(item.entry.ref, item.version, "Checked"),))
                )
            assert item.entry.ref in str(error.value) and "now version" in str(error.value)
            return result()

    report = await run(library, Stale())
    assert report.status == "completed"
    assert load_state(library.root, report.project_id).reviewed == {}
    assert {first, second, third} <= set(library.refs)


async def test_records_expire_after_thirty_days_and_the_entry_is_pending_again(library):
    first = await library.seed()
    second = await library.seed()
    runner = Offline("mark_all")
    report = await run(library, runner)
    state = load_state(library.root, report.project_id)
    assert set(state.reviewed) == {first, second}
    stale = {ref: ReviewRecord(record.version, time.time() - 31 * 86_400) for ref, record in state.reviewed.items()}
    save_state(library.root, report.project_id, replace(state, reviewed=stale))
    report = await run(library, runner)
    assert report.status == "completed" and runner.calls == 2
    assert set(window_refs(runner.prompts[1])) == {first, second}


async def test_a_version_change_makes_a_reviewed_entry_pending_again(library):
    first = await library.seed()
    await library.seed()
    report = await run(library, Offline("mark_all"))
    assert load_state(library.root, report.project_id).pending_count == 0
    item = await library.entry(first)
    await library.store.update(
        library.scope, first, item.version, replace(item.entry.draft(), title="Changed by another writer")
    )
    runner = Offline()
    report = await run(library, runner)
    assert report.status == "completed"
    assert window_refs(runner.prompts[0]) == [first]
    state = load_state(library.root, report.project_id)
    assert state.pending_count == 1 and state.reviewed[first].version == item.version


@pytest.mark.parametrize(("action", "recorded"), [("mark_then_fail", 1), ("limited", 2)])
async def test_mark_reviewed_records_survive_a_run_that_does_not_complete(library, action, recorded):
    first = await library.seed()
    second = await library.seed()
    for _ in range(2):
        assert (await run(library, Offline("failure"), automatic=True)).status == "failed"
    assert load_state(library.root, str(library.scope.project_id)).failures == 2
    report = await run(library, Offline(action), automatic=True)
    assert report.status == "failed"
    state = load_state(library.root, report.project_id)
    assert len(state.reviewed) == recorded
    assert set(state.reviewed) <= {first, second}
    # Recorded reviews are progress: the count restarts instead of reaching the pause.
    assert state.failures == 0 and not state.paused and state.success_at == 0
    assert state.failed_snapshot == {} and state.failed_writes == {}


async def test_v1_state_file_keeps_failure_fields_and_starts_without_records(library):
    path = library.root / "review" / "states" / f"{library.scope.project_id}.json"
    await asyncio.to_thread(path.parent.mkdir, parents=True)
    plant_owner_only_bytes(
        path,
        json.dumps(
            {
                "snapshot": {"project:aaaaaaaaaaaa": "v1"},
                "policy": "review-v1",
                "success_at": 5.0,
                "failures": 2,
                "failed_snapshot": {"project:bbbbbbbbbbbb": "v2"},
                "failed_policy": "review-v1",
                "paused": False,
                "failed_writes": {"project:cccccccccccc": ""},
            }
        ).encode("utf-8"),
    )
    state = load_state(library.root, str(library.scope.project_id))
    assert state.reviewed == {} and state.pending_count == 0 and state.idle_runs == 0
    assert state.failures == 2 and state.failed_snapshot == {"project:bbbbbbbbbbbb": "v2"}
    assert state.policy == "review-v1" and state.success_at == 5.0


async def test_catalog_too_large_is_a_failure_without_a_model_call(library):
    await library.seed()
    await library.seed()
    runner = Offline()
    report = await run(library, runner, policy=replace(REVIEW_POLICY, max_output_tokens=90_000))
    assert report.status == "catalog_too_large" and runner.calls == 0
    state = load_state(library.root, report.project_id)
    assert state.failures == 1 and state.success_at == 0


async def test_consolidation_merges_three_entries_into_one(library):
    first = await library.seed(body="Keep rules precise.", written_by="user")
    second = await library.seed(body="Use SQLite for storage.", written_by="user")
    third = await library.seed(body="Ask before deleting files.", written_by="user")
    before = {ref: await library.entry(ref) for ref in (first, second, third)}
    report = await run(library, Offline("consolidate"))
    assert report.status == "completed"
    record = report.consolidations[0]
    assert record.status == "completed" and record.remaining == ()
    assert record.keep == min(first, second, third)
    assert record.others == tuple(sorted({first, second, third} - {record.keep}))
    assert set(record.deleted) == set(record.others)
    active = await library.store.list_entries(library.scope)
    assert len(active) == 1
    kept = active[0]
    assert kept.entry.ref == record.keep and kept.version == record.new_version
    assert kept.entry.written_by == "user" and kept.entry.title == "Combined rule"
    assert {quote.text for quote in kept.entry.quotes} == {
        quote.text for item in before.values() for quote in item.entry.quotes
    }
    assert kept.entry.merged_from == record.others
    records = [
        json.loads(line)
        for line in (scope_directory(library.root, library.scope) / "changes.jsonl")
        .read_text(encoding="utf-8")
        .splitlines()
    ]
    assert [record["operation"] for record in records] == ["merge", "delete", "delete"]
    assert {record["source"] for record in records} == {report.run_id}
    originals = [json.loads(line) for line in originals_file(library, report).read_text(encoding="utf-8").splitlines()]
    assert {(item["ref"], item["version"]) for item in originals} == {
        (ref, item.version) for ref, item in before.items()
    }
    assert len(originals) == 3
    by_ref = {item["ref"]: item["text"] for item in originals}
    assert all(before[ref].entry.body in by_ref[ref] for ref in before)
    payload = report_file(library, report).read_text(encoding="utf-8")
    assert "Keep rules precise." not in payload and "Use SQLite for storage." not in payload
    disk = json.loads(payload)
    assert set(disk["consolidations"][0]) == {
        "keep",
        "keep_version",
        "others",
        "status",
        "new_version",
        "deleted",
        "remaining",
    }
    state = load_state(library.root, report.project_id)
    assert set(state.reviewed) == {record.keep}
    assert state.reviewed[record.keep].version == record.new_version
    if sys.platform != "win32":
        for path in (
            report_file(library, report),
            originals_file(library, report),
            library.root / "review" / "states" / f"{library.scope.project_id}.json",
        ):
            assert stat.S_IMODE(path.stat().st_mode) == 0o600


async def test_originals_are_written_before_the_store_consolidation(library, monkeypatch):
    refs = [await library.seed(body=f"Rule {index} stays unchanged.") for index in range(3)]
    before = {ref: await library.entry(ref) for ref in refs}

    async def refuse(store, scope, keep_ref, keep_version, others, keep_draft, *, updated=None):
        raise MemoryOperationError("memory_store_unavailable", "Synthetic store failure")

    monkeypatch.setattr(FileMemoryStore, "consolidate", refuse)
    report = await run(library, Offline("consolidate"))
    assert report.status == "failed"
    originals = [json.loads(line) for line in originals_file(library, report).read_text(encoding="utf-8").splitlines()]
    assert {(item["ref"], item["version"]) for item in originals} == {
        (ref, item.version) for ref, item in before.items()
    }
    assert all(before[item["ref"]].entry.body in item["text"] for item in originals)
    assert {ref: (await library.entry(ref)).version for ref in refs} == {
        ref: item.version for ref, item in before.items()
    }
    assert len(await library.store.list_entries(library.scope)) == 3


async def test_pending_count_after_consolidation_counts_the_kept_entry_reviewed(library):
    for index in range(3):
        await library.seed(body=f"Rule {index}.", topic="Rules")
    report = await run(library, Offline("consolidate"))
    record = report.consolidations[0]
    state = load_state(library.root, report.project_id)
    assert state.pending_count == 0
    assert set(state.reviewed) == {record.keep}
    assert state.reviewed[record.keep].version == record.new_version
    assert (await run(library, Offline())).status == "nothing_to_review"


async def test_consolidation_unions_shared_sources_once(library):
    first = await library.seed(written_by="user")
    shared = (await library.entry(first)).entry.quotes[0]
    second = await library.store.create(
        library.scope,
        MemoryEntryDraft("intent", "Rule 1", "Other rule.", "user", quotes=(shared,)),
    )
    report = await run(library, Offline("consolidate"))
    assert report.status == "completed"
    kept = (await library.store.list_entries(library.scope))[0]
    assert len(kept.entry.quotes) == 1 and kept.entry.quotes[0] == shared
    record = report.consolidations[0]
    assert set(record.others) == {first, second.ref} - {record.keep}


async def test_consolidation_keeps_one_file_source_per_path(library):
    project_id = str(library.scope.project_id)
    old = FileEvidence(project_id, "docs/a.md", "0" * 64, 10)
    new = FileEvidence(project_id, "docs/a.md", "1" * 64, 20)
    earlier = await library.seed(
        type="engineering",
        evidence=(old, ToolResultEvidence("read_file", "docs/a.md", "old", "s1", "2026-11-10T00:00:00Z")),
    )
    later = await library.seed(
        type="engineering",
        evidence=(new, ToolResultEvidence("read_file", "docs/a.md", "new", "s2", "2026-11-11T00:00:00Z")),
    )

    class Checked(Offline):
        async def run(self, prompt, reader, writer, policy):
            # The request names the later entry first; source time, not the
            # request, decides which hash survives.
            items = [await library.entry(ref) for ref in (later, earlier)]
            for item in items:
                await writer.read(reader, item.entry.ref)
            await writer.consolidate(
                ConsolidateRequest(
                    items[0].entry.ref,
                    items[0].version,
                    (ConsolidateTarget(items[1].entry.ref, items[1].version),),
                    "Queue draining",
                    body="Rewritten rule.",
                    applies_when="All original scenarios.",
                )
            )
            return result()

    report = await run(library, Checked())
    assert report.status == "completed"
    kept = await library.entry(report.consolidations[0].keep)
    assert [item for item in kept.entry.evidence if isinstance(item, FileEvidence)] == [new]


async def test_consolidation_rejects_more_file_sources_than_an_entry_keeps(library):
    project_id = str(library.scope.project_id)
    refs = [
        await library.seed(
            type="engineering",
            evidence=tuple(FileEvidence(project_id, f"docs/{group}-{index}.md", "0" * 64, 10) for index in range(3)),
        )
        for group in range(3)
    ]
    before = {ref: (await library.entry(ref)).version for ref in refs}

    class Checked(Offline):
        async def run(self, prompt, reader, writer, policy):
            items = [await library.entry(ref) for ref in refs]
            for item in items:
                await writer.read(reader, item.entry.ref)
            with pytest.raises(MemoryInputRejected) as error:
                await writer.consolidate(
                    ConsolidateRequest(
                        items[0].entry.ref,
                        items[0].version,
                        tuple(ConsolidateTarget(item.entry.ref, item.version) for item in items[1:]),
                        "Every file",
                        body="Rewritten rule.",
                        applies_when="All original scenarios.",
                    )
                )
            assert "file sources" in str(error.value)
            return result()

    report = await run(library, Checked())
    assert report.status == "completed" and report.consolidations == []
    assert {ref: (await library.entry(ref)).version for ref in refs} == before


async def test_consolidation_uses_model_text_and_orders_sources_by_time(library):
    # Seeded as untimed, latest, earliest, tied; requested as untimed, latest, tied,
    # earliest. Source order: tied and earliest (a tie, in request order), latest, untimed.
    untimed = await library.seed(body="Untimed rule.")
    latest = await library.seed(body="Latest rule.", applies_when="latest condition", quote_at="2026-11-12T00:00:00Z")
    earliest = await library.seed(
        body="Earliest rule.", applies_when="earliest condition", quote_at="2026-11-10T00:00:00Z"
    )
    tied = await library.seed(body="Tied rule.", quote_at="2026-11-10T00:00:00Z")
    requested = (untimed, latest, tied, earliest)

    class Checked(Offline):
        async def run(self, prompt, reader, writer, policy):
            items = [await library.entry(ref) for ref in requested]
            for item in items:
                await writer.read(reader, item.entry.ref)
            await writer.consolidate(
                ConsolidateRequest(
                    untimed,
                    items[0].version,
                    tuple(ConsolidateTarget(item.entry.ref, item.version) for item in items[1:]),
                    "All rules",
                    body="Rewritten rule.",
                    applies_when="All original scenarios.",
                )
            )
            return result()

    report = await run(library, Checked())
    assert report.status == "completed"
    kept = await library.store.list_entries(library.scope)
    assert [item.entry.ref for item in kept] == [untimed]
    assert kept[0].entry.body == "Rewritten rule."
    assert kept[0].entry.applies_when == "All original scenarios."
    # Sources retain their original chronology: seed index 3 (tied), 2, 1, 0.
    assert [quote.text for quote in kept[0].entry.quotes] == ["Words 3 0", "Words 2 0", "Words 1 0", "Words 0 0"]
    assert set(report.consolidations[0].deleted) == {latest, tied, earliest}


async def test_model_rewrite_can_compress_long_originals(library):
    refs = [await library.seed(body=letter * 800, applies_when=letter * 120) for letter in ("a", "b")]
    report = await run(library, Offline("consolidate"))
    assert report.status == "completed"
    kept = (await library.store.list_entries(library.scope))[0]
    assert kept.entry.body == "Rewritten rule."
    assert kept.entry.applies_when == "All original scenarios."
    assert len(kept.entry.quotes) == len(refs)


@pytest.mark.parametrize(
    "case",
    [
        "unread",
        "stale",
        "cross_scope",
        "type",
        "context",
        "caps",
        "unreadable",
    ],
)
async def test_consolidation_refusals_change_nothing(library, monkeypatch, case):
    if case == "cross_scope":
        first = await library.entry(await library.seed())
        second = await library.entry(await library.seed(scope=GLOBAL_SCOPE))
    elif case == "type":
        first = await library.entry(await library.seed())
        second = await library.entry(await library.seed(type="engineering"))
    elif case == "context":
        first = await library.entry(await library.seed(context=Context("Proposal A", "session-a")))
        second = await library.entry(await library.seed(context=Context("Proposal B", "session-b")))
    elif case == "caps":
        first = await library.entry(await library.seed(quotes=7))
        second = await library.entry(await library.seed(quotes=6))
    else:
        first = await library.entry(await library.seed())
        second = await library.entry(await library.seed())
    if case == "unreadable":
        monkeypatch.setattr(review, "update_fits", lambda entry, draft: False)
    checked: dict[str, list[tuple[str, str]]] = {}

    class Checked(Offline):
        async def run(self, prompt, reader, writer, policy):
            self.calls += 1
            if case != "unread":
                await writer.read(reader, first.entry.ref)
                await writer.read(reader, second.entry.ref)
                if case == "stale":
                    await library.store.update(
                        library.scope,
                        second.entry.ref,
                        second.version,
                        replace(second.entry.draft(), title="Changed elsewhere"),
                    )
            checked["before"] = sorted((item.entry.ref, item.version) for item in await self.entries(reader))
            with pytest.raises(MemoryInputRejected):
                await writer.consolidate(
                    ConsolidateRequest(
                        first.entry.ref,
                        first.version,
                        (ConsolidateTarget(second.entry.ref, second.version),),
                        "Combined rule",
                        body="Rewritten rule.",
                        applies_when="All original scenarios.",
                    )
                )
            checked["after"] = sorted((item.entry.ref, item.version) for item in await self.entries(reader))
            return result()

    report = await run(
        library,
        Checked(),
        policy=replace(REVIEW_POLICY, window_tokens=1) if case == "unread" else REVIEW_POLICY,
    )
    assert report.status == "completed" and report.consolidations == []
    assert checked["before"] == checked["after"]
    assert (
        len(await library.store.list_entries(library.scope)) + len(await library.store.list_entries(GLOBAL_SCOPE)) == 2
    )


async def test_consolidation_rejects_a_duplicate_target(library):
    first = await library.entry(await library.seed())
    second = await library.entry(await library.seed())

    class Checked(Offline):
        async def run(self, prompt, reader, writer, policy):
            for item in (first, second):
                await writer.read(reader, item.entry.ref)
            with pytest.raises(MemoryInputRejected) as error:
                await writer.consolidate(
                    ConsolidateRequest(
                        first.entry.ref,
                        first.version,
                        (ConsolidateTarget(first.entry.ref, first.version),),
                        "Combined rule",
                        body="Rewritten rule.",
                        applies_when="All original scenarios.",
                    )
                )
            assert "distinct" in str(error.value)
            return result()

    assert (await run(library, Checked())).status == "completed"
    assert len(await library.store.list_entries(library.scope)) == 2


async def test_partial_consolidation_fails_and_the_next_run_finishes_it(library, monkeypatch):
    first = await library.seed(body="Keep rules precise.")
    second = await library.seed(body="Use SQLite for storage.")
    third = await library.seed(body="Ask before deleting files.")
    blocking = {"on": True}
    real_unlink = Path.unlink
    blocked_ref = sorted((first, second, third))[1]
    blocked_name = blocked_ref.split(":")[1] + ".md"

    def guarded_unlink(path: Path, missing_ok: bool = False) -> None:
        if blocking["on"] and path.name == blocked_name:
            raise PermissionError("Synthetic deletion refusal")
        real_unlink(path, missing_ok=missing_ok)

    monkeypatch.setattr(Path, "unlink", guarded_unlink)
    report = await run(library, Offline("consolidate"))
    record = report.consolidations[0]
    assert report.status == "failed" and record.status == "partial"
    assert record.keep == min(first, second, third)
    assert record.remaining == (blocked_ref,)
    assert set(record.deleted) == {first, second, third} - {record.keep, blocked_ref}
    state = load_state(library.root, report.project_id)
    assert state.failures == 1 and state.reviewed[record.keep].version == record.new_version
    assert blocked_ref not in state.reviewed
    blocking["on"] = False
    report = await run(library, Offline("consolidate"))
    assert report.status == "completed" and report.consolidations[0].status == "completed"
    final = await library.store.list_entries(library.scope)
    assert [item.entry.body for item in final] == ["Rewritten rule."]


async def test_review_writer_rejects_save_withdraw_forget_and_merge(library):
    await library.seed()
    await library.seed()

    class Checked(Offline):
        async def run(self, prompt, reader, writer, policy):
            item = (await self.entries(reader))[0]
            claim = QuoteClaim("user_quote", "candidate", "Authorize new rule", session="s")
            view = ConversationView((SourceMessage("s", 1, (claim.text,), at="2026-11-13T12:00:00Z"),), None)
            with pytest.raises(MemoryInputRejected):
                await writer.save(SaveRequest("intent", "New rule", "New body", user_quotes=(claim,)), view)
            with pytest.raises(MemoryInputRejected):
                await writer.withdraw(item.entry.ref, item.version, claim, view)
            with pytest.raises(MemoryInputRejected):
                await writer.forget(item.entry.ref, item.version, claim, view)
            with pytest.raises(MemoryInputRejected) as error:
                await writer.merge(item.entry.ref, item.version, item.entry.ref, item.version)
            assert "consolidates" in str(error.value)
            return result()

    report = await run(library, Checked())
    assert report.status == "completed" and len(await library.store.list_entries(library.scope)) == 2


async def test_conflicts_use_only_versions_the_review_saw(library):
    for _ in range(3):
        await library.seed()

    class Checked(Offline):
        async def run(self, prompt, reader, writer, policy):
            unread = [item for item in (await self.entries(reader)) if item.entry.ref not in window_refs(prompt)]
            assert len(unread) == 2
            first, second = unread
            with pytest.raises(MemoryInputRejected):
                await writer.note_conflict(first.entry.ref, first.version, second.entry.ref, second.version, "Unseen")
            for item in unread:
                await writer.read(reader, item.entry.ref)
            with pytest.raises(MemoryInputRejected):
                await writer.note_conflict(first.entry.ref, "0" * 16, second.entry.ref, second.version, "Stale")
            await writer.note_conflict(first.entry.ref, first.version, second.entry.ref, second.version, "Uncertain")
            return result()

    report = await run(library, Checked(), policy=replace(REVIEW_POLICY, window_tokens=1))
    assert report.status == "completed" and len(report.conflicts) == 1


async def test_a_newer_conflict_enters_the_window_first_despite_a_recent_review(library):
    first = await library.seed(title="First rule", topic="Rules")
    second = await library.seed(title="Second rule", topic="Rules")
    assert (await run(library, Offline("mark_all"))).status == "completed"
    assert (await run(library, Offline())).status == "nothing_to_review"
    current = await library.entry(second)
    await UsageLog(library.root).record(
        [UsageRecord(second, current.version, "conflict", stamp(seconds_ahead=60), "test")]
    )
    executor = Offline()
    report = await run(library, executor)
    assert report.status == "completed"
    assert window_refs(executor.prompts[0]) == [second]
    assert first not in window_refs(executor.prompts[0])


async def test_cross_scope_conflicts_are_report_only(library):
    await library.seed()
    await library.seed(scope=GLOBAL_SCOPE)
    report = await run(library, Offline("conflict"))
    assert report.status == "completed" and len(report.conflicts) == len(report.cross_scope) == 1
    assert (
        len(await library.store.list_entries(library.scope)) == len(await library.store.list_entries(GLOBAL_SCOPE)) == 1
    )


async def test_review_holds_both_locks_and_refuses_running_extraction(library):
    await library.seed()
    await library.seed()
    project_lock = ProjectRunLock(library.root, library.scope)
    assert await project_lock.try_acquire()
    try:
        assert (await run(library, Offline())).status == "already_running"
    finally:
        await project_lock.release()
    entered, release = asyncio.Event(), asyncio.Event()

    class Gated(Offline):
        async def run(self, prompt, reader, writer, policy):
            entered.set()
            await release.wait()
            return result()

    task = asyncio.create_task(run(library, Gated()))
    try:
        await wait_for(lambda: entered.is_set() or task.done(), timeout=ENGINE_TURN_TIMEOUT)
        assert entered.is_set()
        contender = ProjectRunLock(library.root, library.scope)
        assert not await contender.try_acquire()
        source = SourceSession(
            SessionKey("claude-code", "offline-session"),
            library.scope,
            SourceRevision(1, "0" * 64),
            (SourceMessage("offline-session", 1, ("Keep rules precise.",)),),
        )
        extraction = Executor(result())
        blocked = await run_extraction(
            ExtractionOptions(library.project, library.root),
            PROFILE,
            readers={"claude-code": Reader((source,))},
            executor=extraction,
        )
        assert blocked.status == "already_running" and extraction.batches == []
        with pytest.raises(TimeoutError):
            await asyncio.to_thread(FileLock(library.root / "auto-extract" / "run.lock", timeout=0).acquire)
    finally:
        release.set()
        await task


async def test_native_runner_allows_zero_calls_and_owns_client(library, monkeypatch):
    await library.seed()
    await library.seed()
    wire = ScriptedWire([response(text="Done")])
    factory = ClientFactory(wire)
    monkeypatch.setattr(executor_icode, "create_client", factory)
    report = await run_review(library.project, library.root, PROFILE)
    assert report.status == "completed" and report.counts["call_count"] == 0
    assert wire.closed == 1


async def test_native_review_tools_read_mark_and_conflict(library, monkeypatch):
    await library.seed()
    await library.seed()
    first, second = await library.store.list_entries(library.scope)
    wire = ScriptedWire(
        [
            response(call("memory_read", {"ref": first.entry.ref})),
            response(call("memory_read", {"ref": second.entry.ref})),
            response(
                call(
                    "memory_mark_reviewed",
                    {
                        "items": [
                            {"ref": first.entry.ref, "version": first.version, "disposition": "Keep as is"},
                            {"ref": second.entry.ref, "version": second.version, "disposition": "Overlaps first"},
                        ]
                    },
                )
            ),
            response(
                call(
                    "memory_note_conflict",
                    {
                        "ref_a": first.entry.ref,
                        "version_a": first.version,
                        "ref_b": second.entry.ref,
                        "version_b": second.version,
                        "reason": "Could be distinct",
                    },
                )
            ),
            response(text="Done"),
        ]
    )
    monkeypatch.setattr(executor_icode, "create_client", ClientFactory(wire))
    report = await run_review(library.project, library.root, PROFILE)
    assert report.status == "completed" and report.counts["call_count"] == 4
    assert {item["ref"] for item in report.reviewed} == {first.entry.ref, second.entry.ref}
    assert len(report.conflicts) == 1
    assert set((await UsageLog(library.root).read()).latest_conflict) == {first.entry.ref, second.entry.ref}


async def test_native_consolidate_tool_merges_entries(library, monkeypatch):
    await library.seed(body="Keep rules precise.")
    await library.seed(body="Use SQLite for storage.")
    first, second = await library.store.list_entries(library.scope)
    used_at = stamp(seconds_ahead=-120)
    await UsageLog(library.root).record([UsageRecord(second.entry.ref, second.version, "used", used_at, "test")])
    wire = ScriptedWire(
        [
            response(call("memory_read", {"ref": first.entry.ref})),
            response(call("memory_read", {"ref": second.entry.ref})),
            response(
                call(
                    "memory_consolidate",
                    {
                        "keep_ref": first.entry.ref,
                        "keep_version": first.version,
                        "others": [{"ref": second.entry.ref, "version": second.version}],
                        "title": "Storage rules",
                        "body": "Rewritten rule.",
                        "applies_when": "All original scenarios.",
                    },
                )
            ),
            response(text="Done"),
        ]
    )
    monkeypatch.setattr(executor_icode, "create_client", ClientFactory(wire))
    report = await run_review(library.project, library.root, PROFILE)
    assert report.status == "completed" and report.consolidations[0].status == "completed"
    active = await library.store.list_entries(library.scope)
    assert len(active) == 1 and active[0].entry.title == "Storage rules"
    assert active[0].entry.body == "Rewritten rule."
    assert active[0].entry.merged_from == (second.entry.ref,)
    assert set(report.consolidations[0].deleted) == {second.entry.ref}
    assert (await UsageLog(library.root).read()).latest_used[first.entry.ref] == used_at


async def test_native_review_rejects_a_consolidation_changed_before_the_store_write(library, monkeypatch):
    # Another writer lands between the writer's version check and the store's locked
    # recheck: the call is rejected, the library keeps that write and the run succeeds.
    await library.seed(body="Keep rules precise.")
    await library.seed(body="Use SQLite for storage.")
    first, second = await library.store.list_entries(library.scope)
    real_write_originals = ReviewWriter._write_originals

    async def write_then_edit(writer, scope, targets):
        await real_write_originals(writer, scope, targets)
        edited = replace(first.entry.draft(), body="Edited elsewhere.")
        await library.store.update(scope, first.entry.ref, first.version, edited)

    monkeypatch.setattr(ReviewWriter, "_write_originals", write_then_edit)
    wire = ScriptedWire(
        [
            response(call("memory_read", {"ref": first.entry.ref})),
            response(call("memory_read", {"ref": second.entry.ref})),
            response(
                call(
                    "memory_consolidate",
                    {
                        "keep_ref": first.entry.ref,
                        "keep_version": first.version,
                        "others": [{"ref": second.entry.ref, "version": second.version}],
                        "title": "Storage rules",
                        "body": "Rewritten rule.",
                        "applies_when": "All original scenarios.",
                    },
                )
            ),
            response(text="Done"),
        ]
    )
    monkeypatch.setattr(executor_icode, "create_client", ClientFactory(wire))
    report = await run_review(library.project, library.root, PROFILE)
    assert report.status == "completed" and len(wire.requests) == 4
    assert report.consolidations[0].status == "rejected"
    assert (report.counts["failure_count"], report.counts["rejection_count"]) == (0, 1)
    assert load_state(library.root, report.project_id).failures == 0
    active = {item.entry.ref: item.entry.body for item in await library.store.list_entries(library.scope)}
    assert active == {first.entry.ref: "Edited elsewhere.", second.entry.ref: second.entry.body}


@pytest.mark.parametrize("rejected", [False, True])
async def test_native_runner_handles_timeout_and_safe_rejections(library, monkeypatch, rejected):
    await library.seed()
    await library.seed()
    first, second = await library.store.list_entries(library.scope)
    if rejected:
        script = [
            response(call("memory_read", {"ref": first.entry.ref})),
            response(call("memory_read", {"ref": second.entry.ref})),
            response(
                call(
                    "memory_consolidate",
                    {
                        "keep_ref": first.entry.ref,
                        "keep_version": first.version,
                        "others": [{"ref": second.entry.ref, "version": second.version}],
                        "title": "Combined",
                        "body": "Keep rules precise.",
                    },
                )
            ),
            response(text="Done"),
        ]
    else:

        async def stalled(messages):
            await asyncio.Event().wait()
            return response(text="unreachable")

        script = [stalled]
    wire = ScriptedWire(script)
    monkeypatch.setattr(executor_icode, "create_client", ClientFactory(wire))
    policy = REVIEW_POLICY if rejected else replace(REVIEW_POLICY, timeout_seconds=0.02)
    report = await run_review(library.project, library.root, PROFILE, policy=policy)
    assert report.status == ("completed" if rejected else "failed")
    assert len(await library.store.list_entries(library.scope)) == 2 and wire.closed == 1
    if rejected:
        assert report.counts["rejection_count"] == 1


async def test_native_review_treats_kernel_argument_errors_as_rejections(library, monkeypatch):
    await library.seed()
    await library.seed()
    wire = ScriptedWire([response(call("memory_read", {"ref": 7})), response(text="Done")])
    monkeypatch.setattr(executor_icode, "create_client", ClientFactory(wire))
    report = await run_review(library.project, library.root, PROFILE, policy=REVIEW_POLICY)
    assert report.status == "completed" and len(wire.requests) == 2
    assert (report.counts["failure_count"], report.counts["rejection_count"]) == (0, 1)


async def test_report_cleanup_removes_only_reports_past_retention(library):
    await library.seed(topic="Rules")
    directory = reports_dir(library)
    await asyncio.to_thread(directory.mkdir, parents=True)
    now = time.time()
    old_json = directory / "old.json"
    old_originals = directory / "old.originals.jsonl"
    recent = directory / "recent.json"
    for path in (old_json, old_originals, recent):
        await asyncio.to_thread(path.write_text, "{}", encoding="utf-8")
    for path, age_days in ((old_json, 31), (old_originals, 31), (recent, 1)):
        stamp = now - age_days * 86_400
        await asyncio.to_thread(os.utime, path, (stamp, stamp))
    report = await run(library, Offline())
    assert report.status == "nothing_to_review"
    remaining = {path.name for path in directory.iterdir()}
    assert remaining == {"old.originals.jsonl", "recent.json", f"{report.run_id}.json"}


async def test_old_policy_version_drops_review_records(library):
    first = await library.seed()
    second = await library.seed()
    versions = {ref: (await library.entry(ref)).version for ref in (first, second)}
    save_state(
        library.root,
        str(library.scope.project_id),
        ReviewState(
            policy="review-v1",
            success_at=time.time(),
            reviewed={ref: ReviewRecord(version, time.time()) for ref, version in versions.items()},
        ),
    )
    runner = Offline("mark_all")
    report = await run(library, runner)
    assert report.status == "completed" and runner.calls == 1
    state = load_state(library.root, report.project_id)
    assert state.policy == REVIEW_VERSION and set(state.reviewed) == {first, second}


async def test_reviewed_records_are_pruned_to_active_entries(library):
    first = await library.seed(topic="Rules")
    second = await library.seed(topic="Rules")
    report = await run(library, Offline("mark_all"))
    assert set(load_state(library.root, report.project_id).reviewed) == {first, second}
    await library.store.delete(library.scope, first, (await library.entry(first)).version)
    report = await run(library, Offline())
    assert report.status == "nothing_to_review"
    assert set(load_state(library.root, report.project_id).reviewed) == {second}


async def test_consolidation_keeps_the_single_context(library):
    context = Context("Proposal the user agreed to", "session-context", "2026-11-11T00:00:00Z")
    await library.seed(context=context)
    await library.seed()
    report = await run(library, Offline("consolidate"))
    assert report.status == "completed"
    kept = (await library.store.list_entries(library.scope))[0]
    assert kept.entry.context == context
