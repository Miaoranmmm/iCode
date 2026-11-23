# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.

"""Topics cross versioned extraction and review boundaries with offline executors."""

from __future__ import annotations

import asyncio
import json
import time
from dataclasses import replace

import pytest

from chrys.app.memory_hosts import executor_icode, review, schemas
from chrys.app.memory_hosts.executor_icode import ICodeExecutor, extraction_tool_schemas
from chrys.app.memory_hosts.review_state import ReviewRecord, ReviewState, load_state, save_state
from chrys.app.memory_hosts.schemas import (
    EXTRACTION_ONLY_TOOL_NAMES,
    AttachFileRequest,
    CatalogRequest,
    ConsolidateTarget,
    MarkReviewedItem,
    MarkReviewedRequest,
    SetTopicRequest,
    decode_request,
    tool_definitions,
)
from chrys.service.memory import extraction as core
from chrys.service.memory.names import MEMORY_TOOL_NAMES
from chrys.service.memory.storage import file_store
from chrys.service.memory.storage.file_store import FileMemoryStore
from chrys.service.memory.storage.layout import scope_directory
from chrys.service.memory.storage.store import MemoryEntryDraft, MemoryInputRejected, MemoryOperationError, Quote
from tests.app.memory_hosts.executor_fakes import (
    PROJECT,
    RUN_ID,
    SESSION,
    WORDS,
    ClientFactory,
    RecordingLog,
    ScriptedWire,
    batch,
    call,
    prepared,
    profile,
    response,
)
from tests.app.memory_hosts.test_extract import result
from tests.app.memory_hosts.test_review import Library, Offline, consolidate, run
from tests.app.memory_hosts.test_review import library as library
from tests.app.memory_hosts.test_review_project_files import plant


def test_v6_topics_are_opt_in_and_old_profiles_keep_their_schema() -> None:
    assert core.DEFAULT_MATERIAL_PROFILE is core.FULL_V7
    assert core.material_profile_for_versions("3", "6") is core.FULL_V7
    assert core.material_profile_for_versions("3", "5") is core.FULL_V6
    assert "reuse a name from the catalog's topic table" in core.FULL_V6.prompt
    assert "On update, omit topic" in core.FULL_V6.prompt
    assert "using only memory_catalog," in core.FULL_V6.instructions
    catalog = next(item for item in extraction_tool_schemas(core.FULL_V6) if item["name"] == "memory_catalog")
    assert catalog["parameters"]["properties"]["topic"]["type"] == "string"
    schema = next(item for item in extraction_tool_schemas(core.FULL_V6) if item["name"] == "memory_save")
    topic = schema["parameters"]["properties"]["topic"]
    assert topic["maxLength"] == 24
    assert "Required when creating an entry" in topic["description"]
    assert "topic" not in schema["parameters"]["required"]
    for enabled in (False, True):
        schemas = {item.name: item.inputSchema for item in tool_definitions(writable=True, topic=enabled)}
        assert ("topic" in schemas["memory_save"]["properties"]) is enabled
        assert ("topic" in schemas["memory_catalog"]["properties"]) is enabled


def test_topic_requests_are_globally_decodable_and_set_topic_is_review_only() -> None:
    assert decode_request("memory_catalog", {}) == CatalogRequest()
    assert decode_request("memory_catalog", {"topic": "Storage"}) == CatalogRequest("Storage")
    for invalid in (None, 42, []):
        with pytest.raises(MemoryOperationError):
            decode_request("memory_catalog", {"topic": invalid})
    arguments = {"type": "intent", "title": "Small changes", "body": WORDS}
    assert decode_request("memory_save", arguments).topic is None
    assert decode_request("memory_save", {**arguments, "topic": "Workflow"}).topic == "Workflow"
    name = "memory_set_topic"
    assert name in MEMORY_TOOL_NAMES & EXTRACTION_ONLY_TOOL_NAMES & executor_icode._TOOL_NAMES
    assert name in review.REVIEW_POLICY.tool_names
    assert name not in {tool.name for tool in tool_definitions(writable=True, topic=True)}
    assert name not in {tool["name"] for tool in extraction_tool_schemas(core.FULL_V6)}
    schema = next(tool for tool in tool_definitions(writable=True, review=True) if tool.name == name).inputSchema
    assert schema["properties"]["entries"]["minItems"] == 1
    assert schema["properties"]["entries"]["maxItems"] == 50


def test_set_topic_decoder_uses_shared_topic_validation(monkeypatch: pytest.MonkeyPatch) -> None:
    validated = []

    def reject(topic: str | None) -> list[str]:
        validated.append(topic)
        return ["topic rejected"]

    monkeypatch.setattr(schemas, "topic_problems", reject)
    with pytest.raises(MemoryOperationError) as error:
        decode_request(
            "memory_set_topic", {"entries": [{"ref": "project:aaaaaaaaaaaa", "version": "v"}], "topic": "Storage"}
        )
    assert error.value.kind == "memory_invalid_input"
    assert validated == ["Storage"]


@pytest.mark.parametrize("count", [0, 51])
def test_set_topic_rejects_empty_and_oversized_batches(count: int) -> None:
    with pytest.raises(MemoryOperationError):
        decode_request(
            "memory_set_topic",
            {"entries": [{"ref": "project:aaaaaaaaaaaa", "version": "v"}] * count, "topic": "Storage"},
        )


async def test_topic_assignment_logs_changes_and_keeps_unreviewed_entries_pending(
    library: Library, monkeypatch: pytest.MonkeyPatch
) -> None:
    await library.seed()
    await library.seed()
    before = [await library.entry(ref) for ref in library.refs]
    # A topic is no content change: the catalog orders entries by when their content last changed.
    monkeypatch.setattr(file_store, "_now", lambda: "2099-01-01T00:00:00Z")

    class Assign(Offline):
        async def run(self, prompt, reader, writer, policy):
            assert "Give every entry in the window a topic with memory_set_topic" in policy.instructions
            rows = [
                json.loads(line)
                for line in prompt.split("<review_catalog>\n")[1].split("\n</review_catalog>")[0].splitlines()
            ]
            assert {row["ref"]: row["version"] for row in rows} == {item.entry.ref: item.version for item in before}
            assert all(row["topic"] is None for row in rows)
            message = await writer.set_topic(
                SetTopicRequest(tuple(ConsolidateTarget(item.entry.ref, item.version) for item in before), "Workflow")
            )
            assert "Review status preserved" in message
            assert writer.new_records == 0 and writer.reviewed == []
            return result()

    report = await run(library, Assign())
    assert report.status == "completed"
    after = [await library.entry(ref) for ref in library.refs]
    assert [item.entry.topic for item in after] == ["Workflow", "Workflow"]
    for old, new in zip(before, after, strict=True):
        assert old.version != new.version
        assert replace(new.entry.draft(), topic=None) == old.entry.draft()
        assert new.entry.updated == old.entry.updated != "2099-01-01T00:00:00Z"
    state = await asyncio.to_thread(load_state, library.root, report.project_id)
    assert state.reviewed == {} and report.reviewed == []
    assert state.pending_count == 2 and state.idle_runs == 1
    assert {item.ref: item.new_version for item in report.topic_assignments} == {
        item.entry.ref: item.version for item in after
    }
    path = scope_directory(library.root, library.scope) / "changes.jsonl"
    changes = [json.loads(line) for line in (await asyncio.to_thread(path.read_text, encoding="utf-8")).splitlines()]
    assert [(row["operation"], row["ref"], row["before_version"], row["after_version"]) for row in changes] == [
        ("update", old.entry.ref, old.version, new.version) for old, new in zip(before, after, strict=True)
    ]


async def test_topic_assignment_preserves_existing_review_and_read_validity(library: Library) -> None:
    refs = [await library.seed() for _ in range(4)]
    before = [await library.entry(ref) for ref in refs]
    at = time.time() - 1000
    stale_review = ReviewRecord("stale-version", at - 100)
    initial = ReviewState(
        policy=review.REVIEW_POLICY.version,
        reviewed={refs[0]: ReviewRecord(before[0].version, at), refs[1]: stale_review},
    )
    await asyncio.to_thread(save_state, library.root, str(library.scope.project_id), initial)
    policy = replace(review.REVIEW_POLICY, window_tokens=1)

    class Preserve(Offline):
        async def run(self, prompt, reader, writer, policy):
            assert refs[3] not in writer.reads
            await writer.read(reader, refs[0])
            writer.reads[refs[1]] = (before[1].version, False)
            await writer.read(reader, refs[2])
            external_version = await library.store.update(
                library.scope,
                refs[2],
                before[2].version,
                replace(before[2].entry.draft(), body="The source text changed after the read."),
            )
            targets = tuple(
                ConsolidateTarget(item.entry.ref, external_version if index == 2 else item.version)
                for index, item in enumerate(before)
            )
            await writer.set_topic(SetTopicRequest(targets, "Workflow"))
            after = [await library.entry(ref) for ref in refs]
            assert writer.state.reviewed == {refs[0]: ReviewRecord(after[0].version, at), refs[1]: stale_review}
            assert writer.reads == {
                refs[0]: (after[0].version, True),
                refs[1]: (after[1].version, False),
                refs[2]: (before[2].version, True),
            }
            assert writer.new_records == 0 and writer.reviewed == []
            for index in (1, 2, 3):
                with pytest.raises(MemoryInputRejected):
                    await writer.mark_reviewed(
                        MarkReviewedRequest(
                            (MarkReviewedItem(refs[index], after[index].version, "Must not be recorded"),)
                        )
                    )
            return result()

    report = await run(library, Preserve(), policy=policy)
    state = await asyncio.to_thread(load_state, library.root, report.project_id)
    assert report.status == "completed" and report.reviewed == []
    assert state.reviewed == {
        refs[0]: ReviewRecord((await library.entry(refs[0])).version, at),
        refs[1]: stale_review,
    }
    assert state.pending_count == 3 and state.idle_runs == 1


@pytest.mark.parametrize("count", [1, 3])
async def test_catalog_only_review_assigns_missing_topics_to_already_reviewed_entries(
    library: Library, count: int
) -> None:
    refs = [await library.seed(title=f"Queue policy {index}") for index in range(count)]
    before = {ref: await library.entry(ref) for ref in refs}
    at = time.time() - 60
    initial = ReviewState(
        policy=review.REVIEW_POLICY.version,
        reviewed={ref: ReviewRecord(stored.version, at) for ref, stored in before.items()},
    )
    await asyncio.to_thread(save_state, library.root, str(library.scope.project_id), initial)

    class Backfill(Offline):
        async def run(self, prompt, reader, writer, policy):
            self.calls += 1
            assert "every active entry in the catalog whose topic is null" in policy.instructions
            assert "memory_read is not required just to assign a topic" in policy.instructions
            assert "at most 50 entries each" in policy.instructions
            rows = [
                json.loads(line)
                for line in prompt.split("<review_catalog>\n")[1].split("\n</review_catalog>")[0].splitlines()
            ]
            assert len(rows) == count and all(
                row["title"].startswith("Queue policy") and row["topic"] is None for row in rows
            )
            assert prompt.split("<review_window>\n")[1].split("\n</review_window>")[0] == ""
            assert writer.reads == {}
            await writer.set_topic(
                SetTopicRequest(tuple(ConsolidateTarget(row["ref"], row["version"]) for row in rows), "Queues")
            )
            assert writer.reads == {} and writer.new_records == 0
            return result()

    executor = Backfill()
    report = await run(library, executor)
    after = {ref: await library.entry(ref) for ref in refs}
    state = await asyncio.to_thread(load_state, library.root, report.project_id)
    assert executor.calls == 1 and report.status == "completed" and report.reviewed == []
    assert all(item.entry.topic == "Queues" and item.version != before[ref].version for ref, item in after.items())
    assert state.reviewed == {ref: ReviewRecord(stored.version, at) for ref, stored in after.items()}
    assert state.pending_count == 0 and state.idle_runs == 0
    next_executor = Offline()
    next_report = await run(library, next_executor)
    assert next_report.status == "nothing_to_review" and next_executor.calls == 0
    assert (await asyncio.to_thread(load_state, library.root, report.project_id)).pending_count == 0


@pytest.mark.parametrize("topics", [review.TOPIC_REVIEW_LIMIT, review.TOPIC_REVIEW_LIMIT + 1])
async def test_too_many_topics_start_a_review_with_nothing_pending(library: Library, topics: int) -> None:
    refs = [await library.seed(title=f"Rule {index}", topic=f"Area {index}") for index in range(topics)]
    at = time.time() - 60
    reviewed = {ref: ReviewRecord((await library.entry(ref)).version, at) for ref in refs}
    initial = ReviewState(policy=review.REVIEW_POLICY.version, reviewed=reviewed)
    await asyncio.to_thread(save_state, library.root, str(library.scope.project_id), initial)

    class Merge(Offline):
        async def run(self, prompt, reader, writer, policy):
            self.calls += 1
            assert f"above {review.TOPIC_REVIEW_LIMIT}, merge topics" in policy.instructions
            assert f'<review_topics count="{topics}">\n' in prompt
            assert prompt.split("<review_window>\n")[1].split("\n</review_window>")[0] == ""
            rows = [
                json.loads(line)
                for line in prompt.split("<review_catalog>\n")[1].split("\n</review_catalog>")[0].splitlines()
            ]
            await writer.set_topic(
                SetTopicRequest(tuple(ConsolidateTarget(row["ref"], row["version"]) for row in rows), "Rules")
            )
            return result()

    executor = Merge()
    report = await run(library, executor)
    assert report.topic_count == topics
    if topics > review.TOPIC_REVIEW_LIMIT:
        assert executor.calls == 1 and report.status == "completed"
        assert {(await library.entry(ref)).entry.topic for ref in refs} == {"Rules"}
        assert (await run(library, Offline())).topic_count == 1
    else:
        assert executor.calls == 0 and report.status == "nothing_to_review"


async def test_topic_version_mismatch_refuses_the_entire_selection(library: Library) -> None:
    await library.seed()
    await library.seed()
    before = [await library.entry(ref) for ref in library.refs]

    class Reject(Offline):
        async def run(self, prompt, reader, writer, policy):
            targets = (
                ConsolidateTarget(before[0].entry.ref, before[0].version),
                ConsolidateTarget(before[1].entry.ref, "stale"),
            )
            with pytest.raises(MemoryInputRejected):
                await writer.set_topic(SetTopicRequest(targets, "Storage"))
            assert writer.topic_assignments == [] and writer.state.reviewed == {}
            return result()

    report = await run(library, Reject())
    assert report.status == "completed" and report.topic_assignments == []
    assert [await library.entry(ref) for ref in library.refs] == before
    assert not await asyncio.to_thread((scope_directory(library.root, library.scope) / "changes.jsonl").exists)


@pytest.mark.parametrize("inactive", ["withdrawn", "archived"])
async def test_inactive_topic_target_refuses_other_active_targets(library: Library, inactive: str) -> None:
    await library.seed()
    await library.seed()
    ref = await library.seed()
    entry = await library.entry(ref)
    if inactive == "withdrawn":
        await library.store.update(
            library.scope,
            ref,
            entry.version,
            replace(
                entry.entry.draft(),
                status="withdrawn",
                status_basis=Quote("Withdraw it", "message", "session", at="2026-11-13T00:00:00Z"),
            ),
        )
    else:
        await library.store.archive(library.scope, ref, entry.version)
    inactive_entry = await library.entry(ref)
    active = await library.entry(library.refs[0])

    class Reject(Offline):
        async def run(self, prompt, reader, writer, policy):
            with pytest.raises(MemoryInputRejected):
                await writer.set_topic(
                    SetTopicRequest(
                        (
                            ConsolidateTarget(active.entry.ref, active.version),
                            ConsolidateTarget(ref, inactive_entry.version),
                        ),
                        "Workflow",
                    )
                )
            return result()

    report = await run(library, Reject())
    assert report.status == "completed" and report.topic_assignments == []
    assert (await library.entry(active.entry.ref)).version == active.version


async def test_consolidation_keeps_the_kept_topic_and_review_lists_all_topics(library: Library) -> None:
    refs = [await library.seed() for _ in range(2)]
    for ref, name in zip(refs, ("Workflow", "Conventions"), strict=True):
        stored = await library.entry(ref)
        await library.store.update(library.scope, ref, stored.version, replace(stored.entry.draft(), topic=name))

    class Combine(Offline):
        async def run(self, prompt, reader, writer, policy):
            assert '<review_topics count="2">\n' in prompt
            topics = [
                json.loads(line)
                for line in prompt.split('<review_topics count="2">\n')[1].split("\n</review_topics>")[0].splitlines()
            ]
            assert {row["topic"]: row["entries"] for row in topics} == {"Workflow": 1, "Conventions": 1}
            entries = [await library.entry(ref) for ref in refs]
            await consolidate(reader, writer, entries)
            return result()

    report = await run(library, Combine())
    assert report.status == "completed"
    assert (await library.entry(refs[0])).entry.topic == "Workflow"


@pytest.mark.parametrize("assign_topic", [False, True])
@pytest.mark.parametrize("outcome", ["completed", "failed", "cancelled", "cancel_after_run"])
async def test_consecutive_writes_use_the_latest_version_for_review_bookkeeping(
    library: Library, assign_topic: bool, outcome: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    keep = await library.seed(type="engineering", body="The worker drains its input queue.")
    drop = await library.seed(type="engineering", body="The worker drains its output queue.")
    await plant(library.project, "evidence.py", b"def drain(queue):\n    queue.clear()\n")
    versions: dict[str, str] = {}
    real_succeed = review.succeed

    def cancel_after_run(state, policy, new_records, now):
        real_succeed(state, policy, new_records, now)
        raise asyncio.CancelledError()

    if outcome == "cancel_after_run":
        monkeypatch.setattr(review, "succeed", cancel_after_run)

    class ConsecutiveWrites(Offline):
        async def run(self, prompt, reader, writer, policy):
            if assign_topic:
                current = await library.entry(keep)
                await writer.set_topic(SetTopicRequest((ConsolidateTarget(keep, current.version),), "Queue draining"))

            async def attach() -> None:
                current = await library.entry(keep)
                await writer.read(reader, keep)
                await writer.attach_file(AttachFileRequest(keep, current.version, ("evidence.py",)))
                versions["attached"] = (await library.entry(keep)).version

            async def join() -> None:
                await consolidate(reader, writer, [await library.entry(keep), await library.entry(drop)])
                versions["consolidated"] = (await library.entry(keep)).version

            if outcome != "completed":
                await attach()
                await join()
                if outcome == "cancelled":
                    raise asyncio.CancelledError()
                return result() if outcome == "cancel_after_run" else result("failed")
            await join()
            await attach()
            return result()

    if outcome == "cancel_after_run":
        with pytest.raises(asyncio.CancelledError):
            await run(library, ConsecutiveWrites())
        path = next((library.root / "review" / "reports").rglob("*.json"))
        report = review.ReviewReport(**json.loads(path.read_text(encoding="utf-8")))
    else:
        report = await run(library, ConsecutiveWrites())
    state = await asyncio.to_thread(load_state, library.root, report.project_id)
    current = await library.entry(keep)
    assert current.version == versions["attached" if outcome == "completed" else "consolidated"]
    assert state.reviewed[keep].version == current.version
    assert drop not in state.reviewed
    if outcome != "completed":
        # Every way of stopping after recorded reviews is progress, so no failure is counted.
        assert report.status == "failed" and state.failures == 0 and not state.paused
        assert state.failed_snapshot == {} and state.failed_writes == {}
        assert state.pending_count == 0
        if outcome in ("cancelled", "cancel_after_run"):
            assert report.counts["cancel_requested"] is True
    else:
        assert report.status == "completed" and state.failed_writes == {}
        assert state.pending_count == 0


async def test_native_topic_assignment_keeps_the_complete_read_for_explicit_review(
    library: Library, monkeypatch: pytest.MonkeyPatch
) -> None:
    await library.seed()
    await library.seed()
    item = await library.entry(library.refs[0])

    async def mark_after_assignment(messages):
        current = await library.entry(item.entry.ref)
        return response(
            call(
                "memory_mark_reviewed",
                {
                    "items": [
                        {
                            "ref": item.entry.ref,
                            "version": current.version,
                            "disposition": "Checked after topic assignment",
                        }
                    ]
                },
            )
        )

    wire = ScriptedWire(
        [
            response(
                call(
                    "memory_set_topic",
                    {"entries": [{"ref": item.entry.ref, "version": item.version}], "topic": "Workflow"},
                )
            ),
            mark_after_assignment,
            response(text="Done"),
        ]
    )
    monkeypatch.setattr(executor_icode, "create_client", ClientFactory(wire))
    report = await review.run_review(library.project, library.root, profile())
    assert report.status == "completed" and report.counts["failure_count"] == 0
    assert (await library.entry(item.entry.ref)).entry.topic == "Workflow"
    assert len(report.topic_assignments) == 1
    current = await library.entry(item.entry.ref)
    assert report.reviewed == [
        {
            "ref": item.entry.ref,
            "version": current.version,
            "disposition": "Checked after topic assignment",
        }
    ]
    state = await asyncio.to_thread(load_state, library.root, report.project_id)
    assert state.reviewed[item.entry.ref].version == current.version
    assert state.pending_count == 1 and state.idle_runs == 0


async def test_v6_saves_a_topic_with_the_fake_extraction_executor(tmp_path, monkeypatch: pytest.MonkeyPatch) -> None:
    store = FileMemoryStore(tmp_path / "memory")

    async def read_saved(messages):
        item = (await store.list_entries(PROJECT))[0]
        return response(call("memory_read", {"ref": item.entry.ref}))

    wire = ScriptedWire(
        [
            response(call("memory_search", {"query": ""})),
            response(
                call(
                    "memory_save",
                    {
                        "type": "intent",
                        "title": "Small changes",
                        "body": WORDS,
                        "topic": "Workflow",
                        "user_quotes": [{"text": WORDS, "session": SESSION}],
                    },
                )
            ),
            read_saved,
            response(text="Done"),
        ]
    )
    monkeypatch.setattr(executor_icode, "create_client", ClientFactory(wire))
    outcome = await ICodeExecutor(prepared(), store, RecordingLog(), RUN_ID, material_profile=core.FULL_V6).run(batch())
    assert (outcome.failure_count, outcome.created_count) == (0, 1)
    assert (await store.list_entries(PROJECT))[0].entry.topic == "Workflow"


async def test_v6_expands_a_topic_then_reads_its_entry_with_the_fake_wire(
    tmp_path, monkeypatch: pytest.MonkeyPatch
) -> None:
    store = FileMemoryStore(tmp_path / "memory")
    saved = []
    for title, topic in (("Small changes", "Workflow"), ("Explain scope", "workflow"), ("Provider choice", "Models")):
        saved.append(
            await store.create(
                PROJECT, MemoryEntryDraft("intent", title, WORDS, "model", quotes=(Quote(WORDS, "cli"),), topic=topic)
            )
        )
    wire = ScriptedWire(
        [
            response(call("memory_catalog", {"topic": " Workflow "})),
            response(call("memory_read", {"ref": saved[0].ref})),
            response(text="Done"),
        ]
    )
    monkeypatch.setattr(executor_icode, "create_client", ClientFactory(wire))
    outcome = await ICodeExecutor(prepared(), store, RecordingLog(), RUN_ID, material_profile=core.FULL_V6).run(batch())
    assert (outcome.call_count, outcome.failure_count, outcome.unsettled_count) == (2, 0, 0)
    tools = {tool.name for tool in wire.requests[0][1]["tools"]}
    assert "memory_catalog" in tools
    results = [
        content for message in wire.requests[-1][0] for content in message.contents if content.type == "function_result"
    ]
    expanded = str(results[0].result)
    assert "2 entries" in expanded and saved[0].ref in expanded and saved[1].ref in expanded
    assert saved[2].ref not in expanded
    assert "Topic: Workflow" in str(results[1].result)
