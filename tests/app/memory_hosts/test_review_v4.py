# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.

"""Content pruning, rules and recall feedback in the approved review-v4 design."""

from __future__ import annotations

import asyncio
import json
import os
import stat
import sys
import time
from dataclasses import replace
from pathlib import Path

import pytest

from chrys.app.memory_hosts import executor_icode, review
from chrys.app.memory_hosts.review_state import REVIEW_VERSION, ReviewRecord, ReviewState, save_state
from chrys.app.memory_hosts.schemas import (
    ArchiveRequest,
    AttachFileRequest,
    ConsolidateTarget,
    SetRulesRequest,
    SetTopicRequest,
    decode_request,
    tool_definitions,
)
from chrys.foundation.text.tokenizer import MixedLanguageTokenizer
from chrys.service.memory.change_log import MemoryChange
from chrys.service.memory.limits import ACTIVE_ENTRY_TARGET
from chrys.service.memory.operations import MemoryWriter, SaveRequest
from chrys.service.memory.rules import RuleList
from chrys.service.memory.storage import append_log
from chrys.service.memory.storage.file_change_log import FileChangeLog
from chrys.service.memory.storage.file_store import FileMemoryStore
from chrys.service.memory.storage.layout import scope_directory
from chrys.service.memory.storage.store import (
    GLOBAL_SCOPE,
    MemoryEntry,
    MemoryInputRejected,
    MemoryOperationError,
    ReferenceEvidence,
    StoredMemory,
)
from chrys.service.memory.usage import UsageLedger, UsageLog, UsageRecord
from chrys.service.memory.verification import ConversationView
from tests.app.memory_hosts.executor_fakes import ClientFactory, ScriptedWire, batch, call, prepared, response
from tests.app.memory_hosts.test_extract import PROFILE, result
from tests.app.memory_hosts.test_review import Library, Offline, consolidate, originals_file, run
from tests.app.memory_hosts.test_review import library as library
from tests.support.secure_files import plant_owner_only_bytes


def test_catalog_230_entries_sparse_feedback_token_counts(record_property) -> None:
    entries = tuple(
        StoredMemory(
            MemoryEntry(
                f"{index:012x}",
                "project" if index < 180 else "global",
                "2026-11-01T00:00:00Z",
                "2026-11-17T00:00:00Z",
                "intent" if index < 120 else "engineering",
                f"Check source evidence before changing component {index:03d}",
                "A synthetic body that is absent from the review catalog.",
                "extraction",
                topic=f"Component {index % 20:02d}",
            ),
            f"{index:016x}",
        )
        for index in range(230)
    )
    v3_rows = [
        {
            "ref": stored.entry.ref,
            "type": stored.entry.type,
            "scope": stored.entry.scope,
            "title": stored.entry.title,
            "version": stored.version,
            "topic": stored.entry.topic,
        }
        for stored in entries
    ]
    v3_text = (
        "<review_catalog>\n" + "\n".join(json.dumps(row, ensure_ascii=False) for row in v3_rows) + "\n</review_catalog>"
    )
    # This is the previous dense representation, including its old marker name.
    dense_rows = [
        {
            **row,
            "recalled": 0,
            "sessions": 0,
            "last_recalled": None,
            "used": 0,
            "unused": 0,
            "restored_after_use": False,
        }
        for row in v3_rows
    ]
    dense_text = (
        "<review_catalog>\n"
        + "\n".join(json.dumps(row, ensure_ascii=False) for row in dense_rows)
        + "\n</review_catalog>"
    )
    sparse_text = review.catalog_text(entries, UsageLedger())
    assert sparse_text.encode("utf-8") == v3_text.encode("utf-8")
    tokenizer = MixedLanguageTokenizer()
    v3_tokens = tokenizer.count_tokens(v3_text)
    dense_tokens = tokenizer.count_tokens(dense_text)
    sparse_tokens = tokenizer.count_tokens(sparse_text)
    assert sparse_tokens == v3_tokens < dense_tokens

    recalled, unused, restored = (entry.entry.ref for entry in entries[:3])
    ledger = UsageLedger(
        recalled_count={recalled: 4},
        recalled_sessions={recalled: {"server-a", "server-b"}},
        latest_recalled={recalled: "2026-11-17T00:00:00Z"},
        used_count={recalled: 1, unused: 0},
        unused_count={unused: 2},
    )
    with_feedback = review.catalog_text(entries, ledger, frozenset({restored}))
    sparse_rows = [json.loads(line) for line in with_feedback.splitlines()[1:-1]]
    assert sparse_rows[0] == {
        **v3_rows[0],
        "recalled": 4,
        "sessions": 2,
        "last_recalled": "2026-11-17T00:00:00Z",
        "used": 1,
    }
    assert sparse_rows[1] == {**v3_rows[1], "unused": 2}
    assert sparse_rows[2] == {**v3_rows[2], "restored_after_archive": True}
    assert with_feedback.splitlines()[4:-1] == v3_text.splitlines()[4:-1]
    feedback_tokens = tokenizer.count_tokens(with_feedback)
    assert sparse_tokens < feedback_tokens < dense_tokens
    for name, count in (
        ("entry_count", len(entries)),
        ("v3_tokens", v3_tokens),
        ("previous_dense_tokens", dense_tokens),
        ("sparse_empty_tokens", sparse_tokens),
        ("sparse_three_populated_rows_tokens", feedback_tokens),
    ):
        record_property(name, count)


async def test_original_log_failed_append_keeps_torn_tail_and_next_record_parseable(
    library: Library, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = review.originals_path(library.root, str(library.scope.project_id))
    await asyncio.to_thread(path.parent.mkdir, parents=True)
    original = b'{"ref":"project:aaaaaaaaaaaa","text":"old"}\n{"ref":"torn'
    await asyncio.to_thread(plant_owner_only_bytes, path, original)
    real_write = append_log._write_all

    def partial_then_fail(fd: int, payload: bytes) -> None:
        real_write(fd, payload[:8])
        raise OSError("Synthetic interrupted original-log write.")

    with monkeypatch.context() as patch:
        patch.setattr(append_log, "_write_all", partial_then_fail)
        with pytest.raises(OSError):
            await asyncio.to_thread(review._append_originals, path, b'{"ref":"failed"}\n')
    assert await asyncio.to_thread(path.read_bytes) == original
    await asyncio.to_thread(review._append_originals, path, b'{"ref":"project:bbbbbbbbbbbb","text":"new"}\n')
    lines = (await asyncio.to_thread(path.read_bytes)).splitlines()
    assert lines[1] == b'{"ref":"torn'
    assert json.loads(lines[0]) == {"ref": "project:aaaaaaaaaaaa", "text": "old"}
    assert json.loads(lines[2]) == {"ref": "project:bbbbbbbbbbbb", "text": "new"}


@pytest.mark.parametrize("entry_type", ["intent", "engineering"])
async def test_archive_keeps_reason_original_and_content_updated(library: Library, entry_type: str) -> None:
    ref = await library.seed(type=entry_type)
    before = await library.entry(ref)

    class Archive(Offline):
        async def run(self, prompt, reader, writer, policy):
            await writer.archive(ArchiveRequest(ref, before.version, "This completed migration was superseded."))
            return result()

    report = await run(library, Archive())
    assert report.status == "completed"
    assert report.archived == [{"ref": ref, "reason": "This completed migration was superseded."}]
    after = await library.entry(ref)
    assert after.archived is True and after.entry.updated == before.entry.updated
    originals = [json.loads(line) for line in originals_file(library, report).read_text(encoding="utf-8").splitlines()]
    assert originals == [
        {"ref": ref, "version": before.version, "text": originals[0]["text"], "reason": report.archived[0]["reason"]}
    ]
    assert before.entry.body in originals[0]["text"]
    changes = [
        json.loads(line)
        for line in (scope_directory(library.root, library.scope) / "changes.jsonl")
        .read_text(encoding="utf-8")
        .splitlines()
    ]
    assert changes[-1]["operation"] == "archive" and changes[-1]["before_version"] == before.version
    log = originals_file(library, report)
    await asyncio.to_thread(os.utime, log, (0, 0))
    reports = library.root / "review" / "reports" / report.project_id
    expired_report = reports / "expired.json"
    await asyncio.to_thread(plant_owner_only_bytes, expired_report, b"{}")
    await asyncio.to_thread(os.utime, expired_report, (0, 0))
    await asyncio.to_thread(review.prune_reports, reports, 30, time.time())
    assert expired_report.exists() is False
    assert log.exists()
    if sys.platform != "win32":
        assert stat.S_IMODE(log.stat().st_mode) == 0o600


async def test_archive_version_mismatch_is_rejected(library: Library) -> None:
    ref = await library.seed()
    before = await library.entry(ref)

    class Archive(Offline):
        async def run(self, prompt, reader, writer, policy):
            writer.reads[ref] = ("stale", True)
            with pytest.raises(MemoryInputRejected):
                await writer.archive(ArchiveRequest(ref, "stale", "Superseded."))
            return result()

    report = await run(library, Archive())
    assert report.archived == [] and (await library.entry(ref)).version == before.version


async def test_archive_failure_only_enters_report(library: Library, monkeypatch: pytest.MonkeyPatch) -> None:
    ref = await library.seed()
    before = await library.entry(ref)

    async def refuse(store, scope, ref, version):
        raise MemoryOperationError("memory_store_unavailable", "Synthetic archive failure.")

    monkeypatch.setattr(FileMemoryStore, "archive", refuse)

    class Archive(Offline):
        async def run(self, prompt, reader, writer, policy):
            text = await writer.archive(ArchiveRequest(ref, before.version, "Superseded."))
            assert "failed" in text
            return result()

    report = await run(library, Archive())
    assert report.status == "completed" and report.archived == []
    assert report.archive_failures == [{"ref": ref, "reason": "memory_store_unavailable"}]
    assert (await library.entry(ref)).archived is False


def test_rules_and_archive_are_review_only() -> None:
    names = {"memory_set_rules", "memory_archive"}
    assert names <= {tool.name for tool in tool_definitions(writable=True, review=True)}
    assert not names & {tool.name for tool in tool_definitions(writable=True)}
    assert not names & {tool.name for tool in tool_definitions(writable=False)}
    assert decode_request("memory_set_rules", {"refs": []}) == SetRulesRequest(())
    assert decode_request(
        "memory_archive", {"ref": "project:aaaaaaaaaaaa", "version": "v", "reason": "Gone."}
    ) == ArchiveRequest("project:aaaaaaaaaaaa", "v", "Gone.")
    assert REVIEW_VERSION == "review-v4"


async def test_native_review_can_archive_through_the_invocation_guard(
    library: Library, monkeypatch: pytest.MonkeyPatch
) -> None:
    ref = await library.seed()
    before = await library.entry(ref)
    wire = ScriptedWire(
        [
            response(call("memory_archive", {"ref": ref, "version": before.version, "reason": "Superseded."})),
            response(text="Done"),
        ]
    )
    monkeypatch.setattr(executor_icode, "create_client", ClientFactory(wire))
    report = await review.run_review(library.project, library.root, PROFILE)
    assert report.status == "completed" and report.counts["failure_count"] == 0
    assert report.archived == [{"ref": ref, "reason": "Superseded."}]
    assert (await library.entry(ref)).archived is True


async def test_set_rules_replaces_whole_list_and_reports_it_without_content_update(library: Library) -> None:
    first = await library.seed()
    second = await library.seed(scope=GLOBAL_SCOPE)
    before = {ref: await library.entry(ref) for ref in (first, second)}

    class Rules(Offline):
        async def run(self, prompt, reader, writer, policy):
            await writer.set_rules(SetRulesRequest((first, second)))
            await writer.set_rules(SetRulesRequest((second,)))
            return result()

    report = await run(library, Rules())
    assert report.rule_changes == [
        {"before": (), "after": (first, second)},
        {"before": (first, second), "after": (second,)},
    ]
    rules = RuleList(library.root, library.scope)
    assert await rules.read() == (second,)
    for ref, stored in before.items():
        assert (await library.entry(ref)).entry.updated == stored.entry.updated
    if sys.platform != "win32":
        assert stat.S_IMODE(rules.path.stat().st_mode) == 0o600


@pytest.mark.parametrize("inactive", ["archived", "missing", "withdrawn", "too_many"])
async def test_set_rules_rejects_whole_selection(library: Library, inactive: str) -> None:
    first = await library.seed()
    second = await library.seed()
    current = await library.entry(second)
    if inactive == "archived":
        await library.store.archive(library.scope, second, current.version)
    elif inactive == "withdrawn":
        await library.store.update(
            library.scope,
            second,
            current.version,
            replace(current.entry.draft(), status="withdrawn", status_basis=current.entry.quotes[0]),
        )
    elif inactive == "missing":
        second = "project:ffffffffffff"
    rules = RuleList(library.root, library.scope)
    await rules.replace((first,), {first})

    class Rules(Offline):
        async def run(self, prompt, reader, writer, policy):
            with pytest.raises(MemoryInputRejected):
                await writer.set_rules(SetRulesRequest((first,) * 26 if inactive == "too_many" else (first, second)))
            return result()

    report = await run(library, Rules())
    assert report.rule_changes == [] and await rules.read() == (first,)


@pytest.mark.parametrize("count", [ACTIVE_ENTRY_TARGET, ACTIVE_ENTRY_TARGET + 1])
async def test_size_target_runs_even_without_pending_entries(library: Library, count: int) -> None:
    for _ in range(count):
        await library.seed(topic="Rules")
    entries = await library.store.list_entries(library.scope)
    await asyncio.to_thread(
        save_state,
        library.root,
        str(library.scope.project_id),
        ReviewState(
            policy=REVIEW_VERSION,
            reviewed={item.entry.ref: ReviewRecord(item.version, time.time()) for item in entries},
        ),
    )
    executor = Offline()
    report = await run(library, executor)
    assert executor.calls == int(count > ACTIVE_ENTRY_TARGET)
    assert report.status == ("completed" if count > ACTIVE_ENTRY_TARGET else "nothing_to_review")
    if executor.prompts:
        assert f'active_entries="{count}" target="160"' in executor.prompts[0]


async def test_review_catalog_contains_usage_and_archive_restore_marker(library: Library) -> None:
    ref = await library.seed()
    current = await library.entry(ref)
    usage = UsageLog(library.root)
    await usage.record(
        (
            UsageRecord(ref, current.version, "recalled", "2026-11-01T00:00:00Z", "server-a"),
            UsageRecord(ref, current.version, "used", "2026-11-02T00:00:00Z", "session-a"),
            UsageRecord(ref, current.version, "unused", "2026-11-03T00:00:00Z", "session-b"),
        )
    )
    log = FileChangeLog(library.root)
    for operation, at, source in (
        ("archive", "2026-11-01T12:00:00Z", "review"),
        ("restore", "2026-11-02T00:00:00Z", "memory_feedback:extract"),
    ):
        await log.append(
            MemoryChange(
                at, library.scope, ref, "intent", operation, "extraction", source, current.version, current.version
            )
        )
    executor = Offline()
    await run(library, executor)
    prompt = executor.prompts[0]
    row = json.loads(prompt.split("<review_catalog>\n")[1].split("\n</review_catalog>")[0])
    assert {
        key: row[key] for key in ("recalled", "sessions", "last_recalled", "used", "unused", "restored_after_archive")
    } == {
        "recalled": 1,
        "sessions": 1,
        "last_recalled": "2026-11-01T00:00:00Z",
        "used": 1,
        "unused": 1,
        "restored_after_archive": True,
    }
    assert 'recall_recording_since="2026-11-01T00:00:00Z"' in prompt
    assert "Earlier reads" in prompt


async def test_archive_restore_marker_survives_log_rollover_in_the_same_second(library: Library) -> None:
    ref = await library.seed()
    current = await library.entry(ref)
    log = FileChangeLog(library.root, max_bytes=1)
    for operation, source in (("archive", "review"), ("restore", "main-session")):
        await log.append(
            MemoryChange(
                "2026-11-02T00:00:00Z",
                library.scope,
                ref,
                "intent",
                operation,
                "extraction",
                source,
                current.version,
                current.version,
            )
        )
    assert (scope_directory(library.root, library.scope) / "changes.1.jsonl").exists()
    assert await asyncio.to_thread(review._restored_after_archive, library.root, library.scope) == frozenset({ref})


@pytest.mark.parametrize("restorer", ["main_save", "extraction_save", "extraction_used"])
async def test_review_marks_every_restore_after_archiving(
    library: Library, restorer: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    ref = await library.seed()
    before = await library.entry(ref)

    class Archive(Offline):
        async def run(self, prompt, reader, writer, policy):
            await writer.archive(ArchiveRequest(ref, before.version, "The migration was complete."))
            return result()

    assert (await run(library, Archive())).status == "completed"
    assert (await library.entry(ref)).archived is True
    if restorer == "main_save":
        await MemoryWriter(
            library.store, library.scope, "model", change_log=FileChangeLog(library.root), source="main-session"
        ).save(
            SaveRequest("intent", "Keep the restored rule", before.entry.body, ref=ref, version=before.version),
            ConversationView((), "main-session"),
        )
    else:
        arguments = (
            {"items": [{"ref": ref, "verdict": "used"}]}
            if restorer == "extraction_used"
            else {
                "type": "intent",
                "title": "Keep the restored rule",
                "body": before.entry.body,
                "ref": ref,
                "version": before.version,
            }
        )
        tool = "memory_feedback" if restorer == "extraction_used" else "memory_save"
        wire = ScriptedWire([response(call(tool, arguments)), response(text="Done")])
        monkeypatch.setattr(executor_icode, "create_client", ClientFactory(wire))
        material = batch(read_refs=(ref,))
        material = replace(
            material,
            project=library.scope,
            sources=tuple(replace(source, project=library.scope) for source in material.sources),
        )
        outcome = await executor_icode.ICodeExecutor(
            prepared(), library.store, FileChangeLog(library.root), "extraction-run"
        ).run(material)
        assert outcome.termination == "completed" and outcome.failure_count == 0
    assert (await library.entry(ref)).archived is False
    executor = Offline()
    await run(library, executor)
    row = json.loads(executor.prompts[0].split("<review_catalog>\n")[1].split("\n</review_catalog>")[0])
    assert row["restored_after_archive"] is True
    assert "restored_after_use" not in executor.prompts[0]
    assert "do not archive it again without a new reason" in review.REVIEW_INSTRUCTIONS


@pytest.mark.parametrize("source", ["ordinary-session", None, "missing"])
async def test_archive_restore_detection_does_not_require_a_source(library: Library, source: str | None) -> None:
    ref = await library.seed()
    events = [
        {"ref": ref, "operation": operation, "time": "2026-11-17T00:00:00Z"} for operation in ("archive", "restore")
    ]
    if source != "missing":
        for event in events:
            event["source"] = source
    path = scope_directory(library.root, library.scope) / "changes.jsonl"
    payload = ("\n".join(json.dumps(event) for event in events) + "\n").encode("utf-8")
    await asyncio.to_thread(plant_owner_only_bytes, path, payload)
    assert await asyncio.to_thread(review._restored_after_archive, library.root, library.scope) == frozenset({ref})


@pytest.mark.parametrize("source_kind", ["quotes", "evidence"])
async def test_consolidation_source_cap_rejections_are_counted(library: Library, source_kind: str) -> None:
    if source_kind == "quotes":
        refs = [await library.seed(quotes=count) for count in (7, 6)]
    else:
        refs = [
            await library.seed(
                type="engineering",
                evidence=tuple(ReferenceEvidence(f"group:{group}:{index}") for index in range(count)),
            )
            for group, count in enumerate((9, 8))
        ]

    class Combine(Offline):
        async def run(self, prompt, reader, writer, policy):
            with pytest.raises(MemoryInputRejected):
                await consolidate(reader, writer, [await library.entry(ref) for ref in refs])
            return result()

    report = await run(library, Combine())
    assert report.consolidation_limit_rejections == 1
    assert len(await library.store.list_entries(library.scope)) == 2


@pytest.mark.parametrize("operation", ["attach_file", "set_topic"])
async def test_review_metadata_writes_preserve_updated(library: Library, operation: str) -> None:
    ref = await library.seed(type="engineering")
    before = await library.entry(ref)
    await asyncio.to_thread(plant_owner_only_bytes, library.project / "evidence.py", b"confirmed = True\n")

    class Metadata(Offline):
        async def run(self, prompt, reader, writer, policy):
            if operation == "attach_file":
                await writer.attach_file(AttachFileRequest(ref, before.version, ("evidence.py",)))
            else:
                await writer.set_topic(SetTopicRequest((ConsolidateTarget(ref, before.version),), "Storage"))
            return result()

    await run(library, Metadata())
    assert (await library.entry(ref)).entry.updated == before.entry.updated


def review_rules(prompt: str) -> list[str]:
    block = prompt.split("<review_rules>\n")[1].split("\n</review_rules>")[0]
    return block.split("\n") if block else []


async def test_rules_follow_chained_consolidations_and_the_prompt_shows_the_current_list(library: Library) -> None:
    listed, first_partner, second_partner, other = [await library.seed(body=f"Rule {index}.") for index in range(4)]
    rules = RuleList(library.root, library.scope)
    await rules.replace((listed, other), {listed, other})

    class Chain(Offline):
        def __init__(self, keep: str, drop: str) -> None:
            super().__init__()
            self.keep, self.drop = keep, drop

        async def run(self, prompt, reader, writer, policy):
            self.prompts.append(prompt)
            items = [await library.entry(ref) for ref in (self.keep, self.drop)]
            await consolidate(reader, writer, items)
            return result()

    # The listed rule is absorbed, then its survivor is absorbed in turn.
    await run(library, Chain(first_partner, listed))
    second = Chain(second_partner, first_partner)
    await run(library, second)
    assert review_rules(second.prompts[0]) == [first_partner, other]
    survivor = await library.entry(second_partner)
    assert set(survivor.entry.merged_from) == {listed, first_partner}
    # Nothing rewrote the list; reading resolves it.
    assert await rules.read() == (listed, other)
    third = Offline()
    await run(library, third)
    assert review_rules(third.prompts[0]) == [second_partner, other]
    active = await library.store.catalog(library.scope)
    assert await rules.read(active) == (second_partner, other)


async def test_review_prompt_shows_an_empty_rules_list(library: Library) -> None:
    await library.seed()
    await library.seed()
    executor = Offline()
    await run(library, executor)
    assert review_rules(executor.prompts[0]) == []
    assert "Keep the list stable" in review.REVIEW_POLICY.instructions


def test_claude_instruction_files_are_the_user_and_project_files(tmp_path: Path) -> None:
    home, project = tmp_path / "home", tmp_path / "project"
    assert review.claude_instruction_files(project, home) == (
        ("~/.claude/CLAUDE.md", home / ".claude" / "CLAUDE.md"),
        ("CLAUDE.md", project / "CLAUDE.md"),
        (".claude/CLAUDE.md", project / ".claude" / "CLAUDE.md"),
        ("CLAUDE.local.md", project / "CLAUDE.local.md"),
    )


def test_instruction_files_are_whole_and_a_file_past_the_cap_is_named_not_cut(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    tokenizer = MixedLanguageTokenizer()
    small, large, later, folder = (tmp_path / name for name in ("small.md", "large.md", "later.md", "folder"))
    small.write_text("Never push without asking.\n", encoding="utf-8")
    large.write_text("word " * 400, encoding="utf-8")
    later.write_text("Run the smart tests.\n", encoding="utf-8")
    folder.mkdir()
    monkeypatch.setattr(review, "INSTRUCTION_FILES_TOKEN_CAP", tokenizer.count_tokens(small.read_text("utf-8")) + 50)
    text = review.instruction_files_text(
        (
            ("missing.md", tmp_path / "missing.md"),
            ("small.md", small),
            ("large.md", large),
            ("folder", folder),
            ("later.md", later),
        ),
        tokenizer,
    )
    assert text == (
        "<instruction_files>\n"
        '<instruction_file path="small.md">\nNever push without asking.\n\n</instruction_file>\n'
        '<omitted path="large.md" reason="too large"/>\n'
        '<omitted path="folder" reason="unreadable"/>\n'
        '<instruction_file path="later.md">\nRun the smart tests.\n\n</instruction_file>\n'
        "</instruction_files>"
    )
    assert review.instruction_files_text((), tokenizer) == "<instruction_files>\n\n</instruction_files>"


async def test_review_prompt_carries_the_instruction_files(library: Library, tmp_path: Path) -> None:
    await library.seed()
    await library.seed()
    local = tmp_path / "CLAUDE.local.md"
    local.write_text("Ask before committing.\n", encoding="utf-8")
    executor = Offline()
    await run(library, executor, instruction_files=(("CLAUDE.local.md", local),))
    block = executor.prompts[0].split("<instruction_files>\n")[1].split("\n</instruction_files>")[0]
    assert block == '<instruction_file path="CLAUDE.local.md">\nAsk before committing.\n\n</instruction_file>'
    assert "instruction_files holds the instruction files" in review.REVIEW_POLICY.instructions
