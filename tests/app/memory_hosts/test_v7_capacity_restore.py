# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.

"""The new extraction contract exposes capacity and restores useful archived content."""

from __future__ import annotations

import asyncio
import json
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest

from chrys.app.memory_hosts import executor_icode as module
from chrys.app.memory_hosts import extract
from chrys.app.memory_hosts.executor_icode import ICodeExecutor, extraction_tool_schemas
from chrys.app.memory_hosts.extract import ExtractionOptions, run_extraction
from chrys.app.memory_hosts.extraction_review import ReviewLists
from chrys.app.memory_hosts.schemas import decode_request
from chrys.foundation.text.tokenizer import MixedLanguageTokenizer
from chrys.service.memory.extraction import (
    DEFAULT_MATERIAL_PROFILE,
    FULL_V6,
    FULL_V7,
    ExtractionBatch,
    ExtractionError,
    MaterialProfile,
    material_profile_for_versions,
    profile_with_active_count,
    render_prompt,
)
from chrys.service.memory.limits import ACTIVE_ENTRY_TARGET
from chrys.service.memory.operations import MemoryWriter, SaveRequest
from chrys.service.memory.storage.file_store import FileMemoryStore
from chrys.service.memory.storage.store import GLOBAL_SCOPE, MemoryEntryDraft, MemoryOperationError, Quote
from chrys.service.memory.usage import UsageLog
from chrys.service.memory.verification import ConversationView, QuoteClaim, SourceMessage
from tests.app.memory_hosts.executor_fakes import (
    PROJECT,
    RUN_ID,
    SESSION,
    ClientFactory,
    RecordingLog,
    ScriptedWire,
    batch,
    call,
    prepared,
    profile,
    response,
    save_arguments,
)
from tests.app.memory_hosts.test_extract import Reader


def test_full_v7_has_its_own_prompt_version_and_explicit_capacity() -> None:
    assert DEFAULT_MATERIAL_PROFILE is FULL_V7
    assert material_profile_for_versions(FULL_V7.render_version, FULL_V7.prompt_version) is FULL_V7
    assert material_profile_for_versions("3", "5") is FULL_V6
    prompt = render_prompt(batch(), "catalog", profile=profile_with_active_count(FULL_V7, 171))
    assert "Current active entries (project and global combined): 171." in prompt
    assert f"Target active entries: {ACTIVE_ENTRY_TARGET}." in prompt
    assert "prefer updating or merging existing entries" in prompt
    assert "only when no existing entry can cover" in prompt
    assert "{active_entry_count}" not in prompt
    assert "memory_archive" not in FULL_V7.tool_names
    assert "memory_set_rules" not in FULL_V7.tool_names


def test_unbound_full_v7_capacity_is_an_error_instead_of_a_silent_zero() -> None:
    with pytest.raises(ExtractionError, match="Bind the active entry count"):
        render_prompt(batch(), "catalog", profile=FULL_V7)


def test_full_v7_has_no_save_topic_and_does_not_change_the_v6_schema() -> None:
    old = next(tool for tool in extraction_tool_schemas(FULL_V6) if tool["name"] == "memory_save")
    current = next(tool for tool in extraction_tool_schemas(FULL_V7) if tool["name"] == "memory_save")
    assert old["parameters"]["properties"]["topic"]["description"].startswith("Required when creating an entry")
    assert "topic" not in current["parameters"]["properties"]
    assert current["parameters"]["additionalProperties"] is False
    arguments = save_arguments(topic="Storage")
    assert isinstance(decode_request("memory_save", arguments), SaveRequest)
    with pytest.raises(MemoryOperationError, match="fields the schema does not allow"):
        decode_request("memory_save", arguments, allow_save_topic=False)


async def test_executor_prompt_counts_project_and_global_active_entries_only(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    store = FileMemoryStore(tmp_path / "memory")
    draft = MemoryEntryDraft(
        "intent", "Check scope", "Check scope.", "model", quotes=(Quote("Check scope", "message", "source-session"),)
    )
    await store.create(PROJECT, draft)
    await store.create(GLOBAL_SCOPE, draft)
    archived = await store.create(PROJECT, replace(draft, title="Old", body="Old body"))
    await store.archive(PROJECT, archived.ref, archived.version)
    wire = ScriptedWire([response(call("memory_search", {"query": "", "scope": "all"})), response(text="Done")])
    monkeypatch.setattr(module, "create_client", ClientFactory(wire))
    result = await ICodeExecutor(prepared(), store, RecordingLog(), RUN_ID).run(batch())
    assert result.termination == "completed"
    prompt = "\n".join(
        content.text or "" for message in wire.requests[0][0] for content in message.contents if content.type == "text"
    )
    assert "Current active entries (project and global combined): 2." in prompt
    assert "Target active entries: 160." in prompt
    assert "New since the last review:" in prompt


async def test_extraction_budget_and_report_estimate_use_the_count_sent_to_the_fake_model(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    project_dir = tmp_path / "project"
    await asyncio.to_thread(project_dir.mkdir)
    store = FileMemoryStore(tmp_path / "memory")
    draft = MemoryEntryDraft("intent", "Check scope", "Check scope.", "user")
    await store.create(PROJECT, draft)
    await store.create(GLOBAL_SCOPE, draft)
    archived = await store.create(PROJECT, replace(draft, title="Old", body="Old body"))
    await store.archive(PROJECT, archived.ref, archived.version)
    wire = ScriptedWire([response(call("memory_search", {"query": "", "scope": "all"})), response(text="Done")])
    monkeypatch.setattr(module, "create_client", ClientFactory(wire))
    monkeypatch.setattr(extract, "bind_project", lambda cwd: PROJECT)
    observed_inputs: list[tuple[bool, str]] = []
    original = extract._model_input

    def observed(
        source_batch: ExtractionBatch,
        catalog: str,
        references: tuple[tuple[str, str], ...],
        material_profile: MaterialProfile,
        review: ReviewLists,
    ) -> str:
        text = original(source_batch, catalog, references, material_profile, review)
        observed_inputs.append((bool(source_batch.material), text))
        return text

    monkeypatch.setattr(extract, "_model_input", observed)
    report = await run_extraction(
        ExtractionOptions(project_dir, store.root),
        profile(),
        readers={"claude-code": Reader(batch().sources)},
    )
    assert (report.status, report.exit_code) == ("completed", 0)
    assert observed_inputs and any(not material for material, _ in observed_inputs)
    assert all("Current active entries (project and global combined): 2." in text for _, text in observed_inputs)
    assert all("{active_entry_count}" not in text for _, text in observed_inputs)
    prompt = next(message.text for message in wire.requests[0][0] if message.role == "user")
    expected = FULL_V7.instructions + prompt + json.dumps(extraction_tool_schemas(FULL_V7), ensure_ascii=False)
    estimates = [text for material, text in observed_inputs if material]
    assert estimates == [expected]
    assert report.batches[0]["estimated_input_tokens"] == MixedLanguageTokenizer().count_tokens(expected)


@pytest.mark.parametrize("validation", ["schema", "decoder"])
async def test_full_v7_rejects_save_topic_without_writing_in_actual_tool_execution(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, validation: str
) -> None:
    store = FileMemoryStore(tmp_path / "memory")
    if validation == "decoder":
        original = module.extraction_tool_schemas

        def permissive_topic_schema(material_profile: MaterialProfile) -> tuple[dict[str, Any], ...]:
            schemas = original(material_profile)
            save = next(tool for tool in schemas if tool["name"] == "memory_save")
            save["parameters"]["properties"]["topic"] = {"type": "string"}
            return schemas

        monkeypatch.setattr(module, "extraction_tool_schemas", permissive_topic_schema)
    wire = ScriptedWire([response(call("memory_save", save_arguments(topic="Storage"))), response(text="Done")])
    monkeypatch.setattr(module, "create_client", ClientFactory(wire))
    log = RecordingLog()
    result = await ICodeExecutor(prepared(), store, log, RUN_ID).run(batch())
    assert (result.termination, result.failure_count, result.rejection_count, result.created_count) == (
        "completed",
        0,
        1,
        0,
    )
    assert await store.list_entries(PROJECT) == []
    assert log.changes == []


@pytest.mark.parametrize("written_by", ["model", "extraction"])
async def test_save_archived_entry_restores_and_writes_new_content(tmp_path: Path, written_by: str) -> None:
    store = FileMemoryStore(tmp_path / "memory")
    original = await store.create(
        PROJECT,
        MemoryEntryDraft(
            "intent", "Check scope", "Check scope.", "model", quotes=(Quote("Check scope", "message", SESSION),)
        ),
    )
    await store.archive(PROJECT, original.ref, original.version)
    log = RecordingLog()
    view = ConversationView(
        (SourceMessage(SESSION, 1, ("Check scope before editing.",), at="2026-11-17T00:00:00Z"),), SESSION
    )
    outcome = await MemoryWriter(store, PROJECT, written_by, change_log=log, source=RUN_ID).save(
        SaveRequest(
            "intent",
            "Check scope before editing",
            "Check scope before editing.",
            user_quotes=(
                QuoteClaim(
                    "user_quotes[0]", "user_quotes[0].candidate", "Check scope before editing.", session=SESSION
                ),
            ),
            ref=original.ref,
            version=original.version,
        ),
        view,
    )
    stored = await store.get(PROJECT, original.ref)
    assert outcome.restored is True
    assert stored.archived is False
    assert stored.entry.body == "Check scope before editing."
    assert [change.operation for change in log.changes] == ["restore"]
    assert log.changes[0].before_version == original.version
    assert log.changes[0].after_version == stored.version


async def test_rejected_save_keeps_archived_entry_archived(tmp_path: Path) -> None:
    store = FileMemoryStore(tmp_path / "memory")
    original = await store.create(
        PROJECT,
        MemoryEntryDraft(
            "intent", "Check scope", "Check scope.", "model", quotes=(Quote("Check scope", "message", SESSION),)
        ),
    )
    await store.archive(PROJECT, original.ref, original.version)
    with pytest.raises(MemoryOperationError):
        await MemoryWriter(store, PROJECT, "model").save(
            SaveRequest("intent", "Changed", "Changed.", ref=original.ref, version="wrong"),
            ConversationView((), SESSION),
        )
    assert (await store.get(PROJECT, original.ref)).archived is True


async def test_extraction_used_feedback_restores_and_logs_the_reason_source(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    store = FileMemoryStore(tmp_path / "memory")
    original = await store.create(
        PROJECT,
        MemoryEntryDraft(
            "intent", "Check scope", "Check scope.", "model", quotes=(Quote("Check scope", "message", SESSION),)
        ),
    )
    await store.archive(PROJECT, original.ref, original.version)
    before = await store.get(PROJECT, original.ref)
    wire = ScriptedWire(
        [
            response(call("memory_feedback", {"items": [{"ref": original.ref, "verdict": "used"}]})),
            response(text="Done"),
        ]
    )
    monkeypatch.setattr(module, "create_client", ClientFactory(wire))
    log = RecordingLog()
    result = await ICodeExecutor(prepared(), store, log, RUN_ID).run(batch(read_refs=(original.ref,)))
    assert result.failure_count == 0
    after = await store.get(PROJECT, original.ref)
    assert after.archived is False
    assert after.entry.updated == before.entry.updated
    assert len(log.changes) == 1
    change = log.changes[0]
    assert (change.ref, change.operation, change.source) == (original.ref, "restore", f"memory_feedback:{RUN_ID}")
    assert change.before_version == change.after_version == original.version
    assert (await UsageLog(store.root).read()).used_count == {original.ref: 1}
