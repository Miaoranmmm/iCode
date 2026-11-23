# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.

"""Review project files: read-only tools, attach_file and their admission."""

from __future__ import annotations

import asyncio
import json
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, replace
from pathlib import Path

import pytest

from chrys.app.memory_hosts import executor_icode, project_files, review
from chrys.app.memory_hosts.executor_icode import ICodeExecutor
from chrys.app.memory_hosts.project_files import (
    MAX_GREP_MATCHES,
    MAX_OUTPUT_BYTES,
    MAX_READ_LINES,
    call_project_tool,
)
from chrys.app.memory_hosts.review import REVIEW_POLICY, ReviewWriter
from chrys.app.memory_hosts.review_state import load_state
from chrys.app.memory_hosts.schemas import AttachFileRequest, tool_definitions
from chrys.service.memory.file_evidence import MAX_FILE_BYTES, capture_file
from chrys.service.memory.operations import MemoryReader
from chrys.service.memory.project import bind_project
from chrys.service.memory.storage.file_store import FileMemoryStore
from chrys.service.memory.storage.layout import scope_directory
from chrys.service.memory.storage.store import (
    GLOBAL_SCOPE,
    FileEvidence,
    MemoryEntryDraft,
    MemoryInputRejected,
    MemoryScope,
    Quote,
    ReferenceEvidence,
)
from tests.app.memory_hosts.executor_fakes import (
    RUN_ID,
    ClientFactory,
    RecordingLog,
    ScriptedWire,
    batch,
    call,
    prepared,
    response,
)
from tests.app.memory_hosts.test_extract import PROFILE, result
from tests.app.memory_hosts.test_review import Library, Offline, originals_file, report_file, run
from tests.support.secure_files import plant_owner_only_bytes
from tests.support.symlinks import symlink_or_skip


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


@pytest.fixture
async def repo(tmp_path: Path, git_repo_factory: Callable[[Path], Path]) -> Path:
    return await asyncio.to_thread(git_repo_factory, tmp_path / "project")


@pytest.fixture
async def git_library(repo: Path, tmp_path: Path) -> Library:
    return Library(
        repo,
        tmp_path / "memory",
        await asyncio.to_thread(bind_project, str(repo)),
        FileMemoryStore(tmp_path / "memory"),
    )


@dataclass
class Checked:
    """An offline executor that runs one library step and then completes normally."""

    action: Callable[[MemoryReader, ReviewWriter], Awaitable[None]]
    calls: int = 0

    async def run(self, prompt, reader, writer, policy):
        self.calls += 1
        await self.action(reader, writer)
        return result()


async def plant(root: Path, relative: str, payload: bytes) -> Path:
    path = root / relative
    await asyncio.to_thread(path.parent.mkdir, parents=True, exist_ok=True)
    await asyncio.to_thread(plant_owner_only_bytes, path, payload)
    return path


async def snapshot(library: Library) -> dict[str, str]:
    entries = [
        *await library.store.list_entries(library.scope),
        *await library.store.list_entries(GLOBAL_SCOPE),
    ]
    return {item.entry.ref: item.version for item in entries}


def file_sources(evidence: tuple) -> list[FileEvidence]:
    return [item for item in evidence if isinstance(item, FileEvidence)]


async def run_attach(
    library: Library,
    prepare: Callable[[MemoryReader, ReviewWriter], Awaitable[tuple[str, str, tuple[str, ...]]]],
    *,
    policy=REVIEW_POLICY,
) -> tuple[object, list[MemoryInputRejected]]:
    """Attempt one attach_file call and keep any rejection instead of failing the run."""
    errors: list[MemoryInputRejected] = []

    async def action(reader: MemoryReader, writer: ReviewWriter) -> None:
        ref, version, paths = await prepare(reader, writer)
        try:
            await writer.attach_file(AttachFileRequest(ref, version, paths))
        except MemoryInputRejected as error:
            errors.append(error)

    report = await run(library, Checked(action), policy=policy)
    return report, errors


async def test_attach_file_replaces_a_hash_appends_a_file_and_keeps_the_text(library: Library) -> None:
    await library.seed()
    ref = await library.seed(
        type="engineering",
        title="Queue draining",
        body="The worker drains the queue when it starts.",
        applies_when="when starting the worker",
    )
    before = await library.entry(ref)
    await plant(library.project, "docs/a.md", b"old")
    old = await asyncio.to_thread(capture_file, library.scope, library.project, "docs/a.md")

    async def first(reader: MemoryReader, writer: ReviewWriter) -> None:
        item = await library.entry(ref)
        await writer.read(reader, ref)
        await writer.attach_file(AttachFileRequest(ref, item.version, ("docs/a.md",)))

    first_report = await run(library, Checked(first))
    assert first_report.status == "completed" and [item.status for item in first_report.attachments] == ["completed"]

    await plant(library.project, "docs/a.md", b"new")
    new = await asyncio.to_thread(capture_file, library.scope, library.project, "docs/a.md")
    await plant(library.project, "docs/b.md", b"second")
    added = await asyncio.to_thread(capture_file, library.scope, library.project, "docs/b.md")

    async def second(reader: MemoryReader, writer: ReviewWriter) -> None:
        item = await library.entry(ref)
        await writer.read(reader, ref)
        await writer.attach_file(AttachFileRequest(ref, item.version, ("docs/a.md", "docs/b.md")))

    report = await run(library, Checked(second))
    assert report.status == "completed"
    [attachment] = report.attachments
    stored = await library.entry(ref)
    assert (attachment.ref, attachment.status, attachment.new_version) == (ref, "completed", stored.version)
    assert attachment.paths == ("docs/a.md", "docs/b.md")
    assert file_sources(stored.entry.evidence) == [new, added]
    assert (stored.entry.title, stored.entry.body, stored.entry.applies_when) == (
        before.entry.title,
        before.entry.body,
        before.entry.applies_when,
    )
    assert stored.entry.quotes == before.entry.quotes and stored.entry.context == before.entry.context
    assert load_state(library.root, report.project_id).reviewed[ref].version == stored.version
    changes = [
        json.loads(line)
        for line in (scope_directory(library.root, library.scope) / "changes.jsonl")
        .read_text(encoding="utf-8")
        .splitlines()
    ]
    assert [(row["operation"], row["ref"]) for row in changes] == [("update", ref), ("update", ref)]
    assert {row["source"] for row in changes} == {first_report.run_id, report.run_id}
    originals = [json.loads(line) for line in originals_file(library, report).read_text(encoding="utf-8").splitlines()]
    assert {(item["ref"], item["version"]) for item in originals} == {(ref, before.version), (ref, attachment.version)}
    disk = json.loads(report_file(library, report).read_text(encoding="utf-8"))
    assert set(disk["attachments"][0]) == {"ref", "version", "paths", "status", "new_version"}
    assert file_sources(before.entry.evidence) == [] and old.sha256 != new.sha256


@pytest.mark.parametrize("case", ["intent", "global", "unread", "stale", "withdrawn"])
async def test_attach_file_refuses_entries_it_must_not_change(library: Library, case: str) -> None:
    await plant(library.project, "docs/a.md", b"good")
    observed: dict[str, str] = {}
    if case == "unread":
        # The target is older than both fillers, so a tiny window leaves it unread.
        ref = await library.seed(type="engineering")
        await library.seed()
        await library.seed()
    else:
        await library.seed()
        await library.seed()
        if case == "global":
            ref = await library.seed(type="engineering", scope=GLOBAL_SCOPE)
        elif case == "withdrawn":
            created = await library.store.create(
                library.scope,
                MemoryEntryDraft(
                    "engineering",
                    "Retired finding",
                    "A retired finding.",
                    "model",
                    evidence=(ReferenceEvidence("document"),),
                    status="withdrawn",
                    status_basis=Quote("That finding no longer applies.", "message", "s", "2026-11-11T00:00:00Z", "w"),
                ),
            )
            ref = created.ref
        else:
            ref = await library.seed(type="intent" if case == "intent" else "engineering")
    before = await snapshot(library)

    async def prepare(reader: MemoryReader, writer: ReviewWriter) -> tuple[str, str, tuple[str, ...]]:
        item = await library.entry(ref)
        if case == "stale":
            await writer.read(reader, ref)
            await library.store.update(
                library.scope, ref, item.version, replace(item.entry.draft(), title="Changed elsewhere")
            )
            observed["version"] = (await library.entry(ref)).version
        elif case != "unread":
            await writer.read(reader, ref)
        return ref, item.version, ("docs/a.md",)

    report, errors = await run_attach(
        library, prepare, policy=replace(REVIEW_POLICY, window_tokens=1) if case == "unread" else REVIEW_POLICY
    )
    assert report.status == "completed" and len(errors) == 1 and report.attachments == []
    stored = await library.entry(ref)
    assert file_sources(stored.entry.evidence) == []
    if case == "stale":
        assert stored.version == observed["version"]
    else:
        assert await snapshot(library) == before


@pytest.mark.parametrize("case", ["outside", "missing", "too_large", "too_many_sources"])
async def test_attach_file_refuses_unusable_files(library: Library, case: str) -> None:
    await library.seed()
    await plant(library.project, "docs/a.md", b"good")
    await plant(library.project.parent, "outside.md", b"outside")
    if case == "too_large":
        await plant(library.project, "docs/large.md", b"x" * (MAX_FILE_BYTES + 1))
    if case == "too_many_sources":
        sources = tuple(FileEvidence(library.scope.project_id, f"docs/{index}.md", "0" * 64, 1) for index in range(8))
        saved = await library.store.create(
            library.scope,
            MemoryEntryDraft("engineering", "Full", "A finding.", "model", evidence=sources),
        )
        ref = saved.ref
    else:
        ref = await library.seed(type="engineering")
    paths = {
        "outside": ("../outside.md",),
        "missing": ("docs/missing.md",),
        "too_large": ("docs/large.md",),
        "too_many_sources": ("docs/a.md",),
    }[case]
    before = await snapshot(library)

    async def prepare(reader: MemoryReader, writer: ReviewWriter) -> tuple[str, str, tuple[str, ...]]:
        item = await library.entry(ref)
        await writer.read(reader, ref)
        return ref, item.version, paths

    report, errors = await run_attach(library, prepare)
    assert report.status == "completed" and len(errors) == 1 and report.attachments == []
    assert await snapshot(library) == before


async def test_attach_file_refuses_a_file_already_attached_at_this_hash(library: Library) -> None:
    await library.seed()
    await plant(library.project, "docs/a.md", b"confirmed")
    evidence = await asyncio.to_thread(capture_file, library.scope, library.project, "docs/a.md")
    saved = await library.store.create(
        library.scope,
        MemoryEntryDraft("engineering", "Finding", "A finding.", "model", evidence=(evidence,)),
    )
    before = await snapshot(library)

    async def prepare(reader: MemoryReader, writer: ReviewWriter) -> tuple[str, str, tuple[str, ...]]:
        item = await library.entry(saved.ref)
        await writer.read(reader, saved.ref)
        return saved.ref, item.version, ("docs/a.md",)

    report, errors = await run_attach(library, prepare)
    assert report.status == "completed" and report.attachments == []
    assert [str(error) for error in errors] == [
        "These files are already attached at this hash; mark it reviewed instead."
    ]
    assert await snapshot(library) == before


async def test_attach_file_drops_a_duplicate_path(library: Library) -> None:
    await library.seed()
    ref = await library.seed(type="engineering")
    await plant(library.project, "docs/a.md", b"good")
    captured = await asyncio.to_thread(capture_file, library.scope, library.project, "docs/a.md")

    async def prepare(reader: MemoryReader, writer: ReviewWriter) -> tuple[str, str, tuple[str, ...]]:
        item = await library.entry(ref)
        await writer.read(reader, ref)
        return ref, item.version, ("docs/a.md", "./docs/a.md")

    report, errors = await run_attach(library, prepare)
    assert report.status == "completed" and errors == []
    [attachment] = report.attachments
    assert attachment.paths == ("docs/a.md",)
    assert file_sources((await library.entry(ref)).entry.evidence) == [captured]


@pytest.mark.parametrize("path", [".git/HEAD", "ignored.md"])
async def test_attach_file_refuses_git_ignored_and_dot_git_paths(git_library: Library, path: str) -> None:
    await plant(git_library.project, ".gitignore", b"ignored.md\n")
    await plant(git_library.project, "ignored.md", b"ignored")
    await git_library.seed()
    ref = await git_library.seed(type="engineering")

    async def prepare(reader: MemoryReader, writer: ReviewWriter) -> tuple[str, str, tuple[str, ...]]:
        item = await git_library.entry(ref)
        await writer.read(reader, ref)
        return ref, item.version, (path,)

    report, errors = await run_attach(git_library, prepare)
    assert report.status == "completed" and len(errors) == 1 and report.attachments == []
    assert file_sources((await git_library.entry(ref)).entry.evidence) == []


async def test_attach_file_without_a_project_root_rejects_and_the_run_completes(
    library: Library, monkeypatch: pytest.MonkeyPatch
) -> None:
    await library.seed()
    ref = await library.seed(type="engineering")
    await plant(library.project, "docs/a.md", b"good")
    monkeypatch.setattr(review, "bind_project", lambda cwd: MemoryScope("project", str(library.scope.project_id)))
    before = await snapshot(library)

    async def prepare(reader: MemoryReader, writer: ReviewWriter) -> tuple[str, str, tuple[str, ...]]:
        item = await library.entry(ref)
        await writer.read(reader, ref)
        return ref, item.version, ("docs/a.md",)

    report, errors = await run_attach(library, prepare)
    assert report.status == "completed" and len(errors) == 1 and report.attachments == []
    assert "project root is unavailable" in str(errors[0])
    assert await snapshot(library) == before


async def test_attach_file_rejects_a_version_that_changed_before_the_store_write(
    library: Library, monkeypatch: pytest.MonkeyPatch
) -> None:
    await library.seed()
    ref = await library.seed(type="engineering")
    await plant(library.project, "docs/a.md", b"good")
    real_write_originals = ReviewWriter._write_originals

    async def write_then_edit(writer: ReviewWriter, scope: MemoryScope, targets) -> None:
        await real_write_originals(writer, scope, targets)
        item = await library.entry(ref)
        await library.store.update(scope, ref, item.version, replace(item.entry.draft(), title="Edited elsewhere"))

    monkeypatch.setattr(ReviewWriter, "_write_originals", write_then_edit)

    async def prepare(reader: MemoryReader, writer: ReviewWriter) -> tuple[str, str, tuple[str, ...]]:
        item = await library.entry(ref)
        await writer.read(reader, ref)
        return ref, item.version, ("docs/a.md",)

    report, errors = await run_attach(library, prepare)
    assert report.status == "completed" and len(errors) == 1
    assert [item.status for item in report.attachments] == ["rejected"]
    stored = await library.entry(ref)
    assert stored.entry.title == "Edited elsewhere" and file_sources(stored.entry.evidence) == []


async def test_project_read_pages_and_reports_the_total(tmp_path: Path) -> None:
    root = tmp_path / "project"
    await plant(root, "docs/a.md", b"one\ntwo\nthree\nfour\nfive\n")
    text = await call_project_tool("project_read", root, {"path": "docs/a.md", "start_line": 2, "max_lines": 2})
    assert "docs/a.md: 5 lines total" in text
    assert "2: two" in text and "3: three" in text
    assert "1: one" not in text and "4: four" not in text


async def test_project_read_caps_lines_and_output_bytes(tmp_path: Path) -> None:
    root = tmp_path / "project"
    await plant(root, "docs/a.md", b"line\n")
    with pytest.raises(MemoryInputRejected):
        await call_project_tool("project_read", root, {"path": "docs/a.md", "max_lines": MAX_READ_LINES + 1})
    await plant(root, "docs/long.md", ("\n".join(f"{index:03d}" + "x" * 120 for index in range(1, 399))).encode())
    text = await call_project_tool("project_read", root, {"path": "docs/long.md", "max_lines": MAX_READ_LINES})
    assert f"[truncated at {MAX_OUTPUT_BYTES} bytes; continue from line " in text
    assert len(text.encode("utf-8")) < MAX_OUTPUT_BYTES + 200
    assert "398: " not in text


async def test_project_read_cuts_a_long_line_and_leaves_it_pageable(tmp_path: Path) -> None:
    root = tmp_path / "project"
    await plant(root, "docs/minified.js", b"x" * 20_000 + b"\nsecond\n")
    text = await call_project_tool("project_read", root, {"path": "docs/minified.js"})
    assert "1: " + "x" * 2000 + " [line cut at 2000 characters]" in text
    assert "2: second" in text
    assert "continue from line 1" not in text


async def test_project_read_returns_only_the_header_for_an_empty_file(tmp_path: Path) -> None:
    root = tmp_path / "project"
    await plant(root, "docs/empty.md", b"")
    assert await call_project_tool("project_read", root, {"path": "docs/empty.md"}) == "docs/empty.md: 0 lines total"


@pytest.mark.parametrize(
    ("name", "arguments"),
    [
        ("project_read", {"path": "a\x00.md"}),
        ("project_read", {"path": "\ud800.md"}),
        ("project_grep", {"pattern": "x\x00"}),
        ("project_grep", {"pattern": "x", "path": "a\x00.md"}),
    ],
)
async def test_project_tools_reject_a_nul_or_lone_surrogate(tmp_path: Path, name: str, arguments: dict) -> None:
    root = tmp_path / "project"
    await plant(root, "docs/a.md", b"needle\n")
    with pytest.raises(MemoryInputRejected):
        await call_project_tool(name, root, arguments)


@pytest.mark.parametrize("case", ["outside", "symlink", "directory", "binary", "utf8", "large"])
async def test_project_read_refuses_what_is_not_a_project_text_file(tmp_path: Path, case: str) -> None:
    root = tmp_path / "project"
    await plant(root, "docs/a.md", b"text\n")
    await plant(tmp_path, "outside.md", b"outside")
    path = {
        "outside": "../outside.md",
        "symlink": "docs/link.md",
        "directory": "docs",
        "binary": "docs/binary.bin",
        "utf8": "docs/latin1.txt",
        "large": "docs/large.txt",
    }[case]
    if case == "symlink":
        await asyncio.to_thread(symlink_or_skip, root / "docs" / "link.md", tmp_path / "outside.md")
    elif case == "binary":
        await plant(root, "docs/binary.bin", b"text\x00more")
    elif case == "utf8":
        await plant(root, "docs/latin1.txt", b"caf\xe9")
    elif case == "large":
        await plant(root, "docs/large.txt", b"x" * (MAX_FILE_BYTES + 1))
    with pytest.raises(MemoryInputRejected):
        await call_project_tool("project_read", root, {"path": path})


async def test_project_grep_returns_relative_paths_and_line_numbers(tmp_path: Path) -> None:
    root = tmp_path / "project"
    await plant(root, "docs/a.md", b"alpha\nneedle here\n")
    text = await call_project_tool("project_grep", root, {"pattern": "needle"})
    assert "docs/a.md:2:needle here" in text
    single = await call_project_tool("project_grep", root, {"pattern": "needle", "path": "docs/a.md"})
    assert "docs/a.md:2:needle here" in single
    assert await call_project_tool("project_grep", root, {"pattern": "absent"}) == "No matches."


async def test_project_grep_caps_matches_and_rejects_outside_paths(tmp_path: Path) -> None:
    root = tmp_path / "project"
    for index in range(MAX_GREP_MATCHES + 5):
        await plant(root, f"docs/{index:02d}.md", b"needle\n")
    text = await call_project_tool("project_grep", root, {"pattern": "needle"})
    assert len([line for line in text.splitlines() if line.endswith(":1:needle")]) == MAX_GREP_MATCHES
    assert f"[truncated after {MAX_GREP_MATCHES} matches" in text
    await plant(tmp_path, "outside.md", b"needle\n")
    for path in ("..", "../outside.md"):
        with pytest.raises(MemoryInputRejected):
            await call_project_tool("project_grep", root, {"pattern": "needle", "path": path})


async def test_project_tools_skip_git_ignored_and_dot_git_paths(repo: Path) -> None:
    await plant(repo, ".gitignore", b"ignored.md\n")
    await plant(repo, "ignored.md", b"needle\n")
    await plant(repo, ".github/x.yml", b"hiddenneedle\n")
    await plant(repo, ".git/hiddenneedle.txt", b"hiddenneedle\n")
    for path in ("ignored.md", ".git/HEAD"):
        with pytest.raises(MemoryInputRejected):
            await call_project_tool("project_read", repo, {"path": path})
        with pytest.raises(MemoryInputRejected):
            await call_project_tool("project_grep", repo, {"pattern": "needle", "path": path})
    text = await call_project_tool("project_grep", repo, {"pattern": "hiddenneedle"})
    assert ".github/x.yml:1:hiddenneedle" in text
    assert ".git/" not in text and "ignored.md" not in text


async def test_project_tools_reject_an_unavailable_root_or_missing_ripgrep(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = tmp_path / "project"
    await plant(root, "docs/a.md", b"needle\n")
    for name, arguments in (("project_read", {"path": "docs/a.md"}), ("project_grep", {"pattern": "needle"})):
        with pytest.raises(MemoryInputRejected):
            await call_project_tool(name, None, arguments)
    monkeypatch.setattr(project_files, "find_rg", lambda: None)
    with pytest.raises(MemoryInputRejected) as caught:
        await call_project_tool("project_grep", root, {"pattern": "needle"})
    assert "ripgrep" in str(caught.value)


def test_mcp_server_never_lists_memory_attach_file() -> None:
    assert "memory_attach_file" not in {tool.name for tool in tool_definitions(writable=True)}


async def test_extraction_run_still_rejects_a_project_file_tool(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    wire = ScriptedWire([response(call("project_read", {"path": "docs/a.md"}))])
    monkeypatch.setattr(executor_icode, "create_client", ClientFactory(wire))
    outcome = await ICodeExecutor(prepared(), FileMemoryStore(tmp_path / "memory"), RecordingLog(), RUN_ID).run(batch())
    assert (outcome.termination, outcome.call_count, outcome.stop_reason) == (
        "failed",
        0,
        "unexpected_tool_call",
    )


async def test_native_review_calls_project_tools_and_attaches_a_file(
    library: Library, monkeypatch: pytest.MonkeyPatch
) -> None:
    await library.seed()
    ref = await library.seed(type="engineering", body="The setting exists in the project.")
    await plant(library.project, "docs/a.md", b"needle\n")
    version = (await library.entry(ref)).version
    wire = ScriptedWire(
        [
            response(call("project_grep", {"pattern": "needle"})),
            response(call("project_read", {"path": "docs/a.md"})),
            response(
                call(
                    "memory_attach_file",
                    {"ref": ref, "version": version, "paths": ["docs/a.md"]},
                )
            ),
            response(text="Done"),
        ]
    )
    monkeypatch.setattr(executor_icode, "create_client", ClientFactory(wire))
    report = await review.run_review(library.project, library.root, PROFILE)
    assert report.status == "completed" and report.counts["call_count"] == 3
    assert [item.status for item in report.attachments] == ["completed"]
    assert file_sources((await library.entry(ref)).entry.evidence)


async def test_native_review_memory_read_shows_file_basis(library: Library, monkeypatch: pytest.MonkeyPatch) -> None:
    await library.seed()
    await plant(library.project, "docs/a.md", b"evidence")
    evidence = await asyncio.to_thread(capture_file, library.scope, library.project, "docs/a.md")
    ref = await library.seed(type="engineering", evidence=(evidence,))
    wire = ScriptedWire([response(call("memory_read", {"ref": ref})), response(text="Done")])
    monkeypatch.setattr(executor_icode, "create_client", ClientFactory(wire))
    report = await review.run_review(library.project, library.root, PROFILE)
    assert report.status == "completed"
    rendered = next(
        content for message in wire.requests[-1][0] for content in message.contents if content.type == "function_result"
    )
    assert "docs/a.md — unchanged" in str(rendered.result)
    assert "Basis: unchanged." in str(rendered.result)


async def test_review_window_marks_a_changed_attached_file(library: Library) -> None:
    await library.seed()
    await plant(library.project, "docs/a.md", b"before")
    evidence = await asyncio.to_thread(capture_file, library.scope, library.project, "docs/a.md")
    await library.seed(type="engineering", evidence=(evidence,))
    await plant(library.project, "docs/a.md", b"after")
    runner = Offline()
    report = await run(library, runner)
    assert report.status == "completed"
    [prompt] = runner.prompts
    assert "1. file docs/a.md — changed (differs from the content when this was saved)" in prompt
    assert "Basis: changed." in prompt


async def test_native_review_treats_a_nul_or_surrogate_file_argument_as_a_rejection(
    library: Library, monkeypatch: pytest.MonkeyPatch
) -> None:
    await library.seed()
    await library.seed()
    wire = ScriptedWire(
        [
            response(call("project_read", {"path": "a\x00.md"})),
            response(call("project_read", {"path": "\ud800.md"})),
            response(call("project_grep", {"pattern": "x\x00"})),
            response(text="Done"),
        ]
    )
    monkeypatch.setattr(executor_icode, "create_client", ClientFactory(wire))
    report = await review.run_review(library.project, library.root, PROFILE)
    assert report.status == "completed" and len(wire.requests) == 4
    assert (report.counts["failure_count"], report.counts["rejection_count"]) == (0, 3)
