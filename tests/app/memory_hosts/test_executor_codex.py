# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.

"""A real host writer and watermarks behind an offline Codex CLI."""

from __future__ import annotations

import asyncio
import json
import sys
from dataclasses import asdict, replace
from pathlib import Path

import psutil
import pytest

from chrys.app.memory_hosts import codex_exec
from chrys.app.memory_hosts.executor_codex import CodexProfile
from chrys.app.memory_hosts.extract import ExtractionOptions, run_extraction
from chrys.service.memory.extraction import DEFAULT_MATERIAL_PROFILE, FULL_V3, MaterialProfile, WatermarkStore
from chrys.service.memory.project import bind_project
from chrys.service.memory.storage.file_store import FileMemoryStore
from tests.app.memory_hosts.executor_fakes import SESSION, batch, save_arguments
from tests.app.memory_hosts.test_extract import Reader
from tests.support.waiting import wait_for


@pytest.fixture
def offline(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    for name in ("HOME", "USERPROFILE", "APPDATA", "CODEX_HOME"):
        monkeypatch.setenv(name, str(tmp_path))
    command = codex_exec._command
    script = Path(__file__).with_name("fake_codex.py")

    def substitute(model: str, schema: Path, thread_id: str | None) -> list[str]:
        return [sys.executable, "-I", str(script), str(tmp_path), *command(model, schema, thread_id)[1:]]

    monkeypatch.setattr(codex_exec, "_command", substitute)
    return tmp_path


async def run_plan(
    root: Path,
    steps: list[object],
    *,
    timeout: float = 10,
    turns: int = 4,
    max_output: int | None = None,
    material: MaterialProfile = DEFAULT_MATERIAL_PROFILE,
):
    (root / "plan.json").write_text(json.dumps(steps), encoding="utf-8")
    project = await asyncio.to_thread(bind_project, str(root))
    source = replace(batch().sources[0], project=project)
    memory = root / "memory"
    report = await run_extraction(
        ExtractionOptions(root, memory, max_turns=turns, batch_timeout_seconds=timeout, max_output_tokens=max_output),
        CodexProfile(),
        readers={"claude-code": Reader((source,))},
        material_profile=material,
    )
    watermark = (await WatermarkStore(memory).load()).record(str(project.project_id), source.key)
    entries = await FileMemoryStore(memory).list_entries(project)
    return report, watermark, entries


@pytest.mark.parametrize("ending", ["ok", "forged", "truncated", "foreign", "prose", "exit", "late_notice", "mismatch"])
async def test_only_verified_writes_and_complete_rounds_advance(offline: Path, ending: str) -> None:
    args = save_arguments()
    if ending == "forged":
        args["user_quotes"] = [{"text": "Never said by this user.", "session": SESSION}]
    save = {"name": "memory_save", "arguments": json.dumps(args)}
    report, watermark, entries = await run_plan(
        offline, [[save], [] if ending in {"ok", "forged"} else ending], turns=1 if ending == "forged" else 4
    )
    assert len(entries) == (0 if ending == "forged" else 1)
    assert (watermark.updated is not None) == (ending == "ok")
    summary = report.batches[0]
    assert summary["created_count"] == len(entries)
    if ending == "ok":
        assert report.status == "completed"
        assert (summary["turn_count"], summary["call_count"], summary["success_count"]) == (2, 1, 1)
        fields = {f["name"]: (f["observed_sum"], f["missing_calls"]) for f in summary["usage"]["fields"]}
        assert fields["input_token_count"] == (36, 0)
        assert fields["total_token_count"] == (0, 2)
    else:
        assert report.status == "failed"
        assert watermark.attempts == 1
        if ending == "mismatch":
            assert summary["stop_reason"] == "codex_thread_mismatch"
        if ending == "late_notice":
            assert summary["stop_reason"] == "unexpected_codex_item"
        if ending == "forged":
            assert dict(summary["rejection_kinds"]) == {"memory_save:memory_quote_not_found": 1}
            assert summary["stop_reason"] == "unanswered_rejection"


@pytest.mark.parametrize("correctable", [True, False])
async def test_schema_rejection_uses_the_material_policy(offline: Path, correctable: bool) -> None:
    invalid = {"name": "memory_search", "arguments": "{}"}
    corrected = {"name": "memory_search", "arguments": json.dumps({"query": "scope"})}
    report, watermark, _ = await run_plan(
        offline,
        [[invalid], [corrected], []],
        material=DEFAULT_MATERIAL_PROFILE if correctable else FULL_V3,
    )
    summary = report.batches[0]
    assert summary["unsettled_count"] == 0
    assert (watermark.updated is not None) == correctable
    if correctable:
        assert (report.status, summary["turn_count"], summary["success_count"]) == ("completed", 3, 1)
        assert dict(summary["rejection_kinds"]) == {"memory_search:argument_parsing": 1}
    else:
        assert (report.status, summary["turn_count"], summary["rejection_count"]) == ("failed", 1, 0)
        assert dict(summary["failure_kinds"]) == {"memory_search:argument_parsing": 1}


@pytest.mark.parametrize("last_output", [45, 29])
async def test_resumed_usage_and_output_cap_use_adjacent_rounds(offline: Path, last_output: int) -> None:
    totals = [
        {"output_tokens": 15, "input_tokens": 18, "cached_input_tokens": 7},
        {"output_tokens": 30, "input_tokens": 17},
        {"output_tokens": last_output, "input_tokens": 35, "cached_input_tokens": 24},
    ]
    (offline / "usage.json").write_text(json.dumps(totals), encoding="utf-8")
    search = {"name": "memory_search", "arguments": json.dumps({"query": "scope"})}
    report, watermark, _ = await run_plan(offline, [[search], [search], []], max_output=15)
    summary = report.batches[0]
    fields = {f["name"]: (f["observed_sum"], f["missing_calls"]) for f in summary["usage"]["fields"]}
    assert fields["input_token_count"] == (36, 1)
    assert fields["cache_read_input_token_count"] == (7, 2)
    if last_output == 45:
        assert fields["output_token_count"] == (45, 0)
        assert report.status == "completed" and watermark.updated is not None
    else:
        assert fields["output_token_count"] == (30, 1)
        assert report.status == "failed" and watermark.updated is None
        assert summary["stop_reason"] == "missing_codex_output_usage"


async def test_unexpected_event_reports_only_its_structure(offline: Path) -> None:
    report, watermark, _ = await run_plan(offline, ["unexpected_event"])
    assert report.status == "failed" and watermark.updated is None
    summary = report.batches[0]
    assert summary["stop_reason"] == "unexpected_codex_event"
    assert dict(summary["unsupported_raw_output"]) == {"state=running type=item.updated item.type=reasoning": 1}
    assert "PRIVATE EVENT TEXT" not in json.dumps(asdict(report))


@pytest.mark.parametrize("ending", ["error_completed", "error_failed"])
async def test_running_error_is_counted_until_the_turn_ends(offline: Path, ending: str) -> None:
    search = {"name": "memory_search", "arguments": json.dumps({"query": "scope"})}
    report, watermark, _ = await run_plan(offline, [[search], ending])
    counts = {"state=running type=error": 1}
    if ending == "error_completed":
        assert report.status == "completed" and watermark.updated is not None
    else:
        assert report.status == "failed" and watermark.updated is None
        counts["state=running type=turn.failed"] = 1
    assert dict(report.batches[0]["unsupported_raw_output"]) == counts
    assert "PRIVATE ERROR MESSAGE" not in json.dumps(asdict(report))


@pytest.mark.parametrize("cancel", [False, True], ids=["timeout", "cancel"])
async def test_tree_is_gone_before_failed_batch_returns(offline: Path, cancel: bool) -> None:
    task = asyncio.create_task(run_plan(offline, ["hang_detached" if cancel else "hang"], timeout=10 if cancel else 2))
    pids = offline / "pids"
    try:
        await wait_for(lambda: pids.exists() and bool(pids.read_text(encoding="utf-8")), timeout=5)
        processes = [psutil.Process(int(pid)) for pid in pids.read_text(encoding="utf-8").split()]
        if cancel:
            task.cancel()
        report, watermark, entries = await task
        assert all(not process.is_running() for process in processes)
        assert watermark.updated is None and watermark.attempts == 1
        assert not entries
        assert report.batches[0]["stop_reason"] == ("cancelled" if cancel else "timeout")
    finally:
        if not task.done():
            task.cancel()
            await task


def test_automatic_review_selector_uses_review_writer(offline: Path, capsys: pytest.CaptureFixture[str]) -> None:
    from chrys.app.memory_hosts import review

    save = {"name": "memory_save", "arguments": json.dumps(save_arguments())}
    _, _, (entry,) = asyncio.run(run_plan(offline, [[save], []]))
    item = {"ref": entry.entry.ref, "version": entry.version, "disposition": "Still applies."}
    mark = {"name": "memory_mark_reviewed", "arguments": json.dumps({"items": [item]})}
    (offline / "plan.json").write_text(json.dumps([[mark], []]), encoding="utf-8")
    code = review.main(
        [
            "--automatic",
            "--project",
            str(offline),
            "--memory-dir",
            str(offline / "memory"),
            "--model-profile",
            "codex:gpt-6.1-sol",
        ]
    )
    report = json.loads(capsys.readouterr().out)
    assert (code, report["status"], report["reviewed"]) == (0, "completed", [item])


@pytest.mark.parametrize("model", ["gpt-6.1-sol", "gpt-6.2-sol"])
def test_selector_chooses_the_codex_model(model: str) -> None:
    profile = CodexProfile.from_selector("codex:" + model)
    assert profile is not None
    command = codex_exec._command(profile.model_id, Path("response.json"), None)
    assert (profile.id, command[command.index("-m") + 1]) == ("codex:" + model, model)


def test_other_selectors_stay_with_model_profiles() -> None:
    assert CodexProfile.from_selector("codex:gpt-6.2-astra") is None
    assert CodexProfile.from_selector("4cee63f43737") is None
