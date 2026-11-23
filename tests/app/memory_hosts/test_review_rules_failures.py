# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.

"""Rule-list persistence failures remain report-only; invalid input still rejects."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path

import pytest

from chrys.app.memory_hosts import executor_icode, review
from chrys.service.memory import rules
from chrys.service.memory.rules import RuleList
from chrys.service.memory.storage.store import MemoryOperationError
from tests.app.memory_hosts.executor_fakes import ClientFactory, ScriptedWire, call, response
from tests.app.memory_hosts.test_extract import PROFILE
from tests.app.memory_hosts.test_review import Library, report_file
from tests.app.memory_hosts.test_review import library as library


@pytest.mark.parametrize("fault", ["write", "lock", "storage", "unexpected"])
async def test_rule_list_failures_keep_old_bytes_and_report_only_expected_errors(
    library: Library, fault: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    first, second = [await library.seed() for _ in range(2)]
    rule_list = RuleList(library.root, library.scope)
    await rule_list.replace((first,), {first, second})
    old_bytes = await asyncio.to_thread(rule_list.path.read_bytes)

    def failed_write(path: Path, payload: bytes, *, create_parents: bool = True) -> None:
        raise OSError("Synthetic owner-only atomic-write failure.")

    def failed_lock(path: Path, timeout: float) -> None:
        raise TimeoutError("Synthetic scope lock timeout.")

    def failed_replace(self: RuleList, refs: tuple[str, ...]) -> rules.RulesChange:
        if fault == "storage":
            raise MemoryOperationError("memory_store_unavailable", "Synthetic rule-list storage failure.")
        raise RuntimeError("Synthetic programming error.")

    if fault == "write":
        monkeypatch.setattr(rules, "atomic_write_owner_only_bytes", failed_write)
    elif fault == "lock":
        monkeypatch.setattr(rules, "FileLock", failed_lock)
    else:
        monkeypatch.setattr(RuleList, "_replace", failed_replace)
    mark_items = [
        {"ref": ref, "version": (await library.entry(ref)).version, "disposition": "Examined after rule selection."}
        for ref in (first, second)
    ]
    wire = ScriptedWire(
        [
            response(call("memory_set_rules", {"refs": [second]})),
            response(call("memory_mark_reviewed", {"items": mark_items})),
            response(text="Done"),
        ]
    )
    monkeypatch.setattr(executor_icode, "create_client", ClientFactory(wire))
    report = await review.run_review(library.project, library.root, PROFILE)
    assert await asyncio.to_thread(rule_list.path.read_bytes) == old_bytes
    assert report.rule_changes == []
    if fault == "unexpected":
        assert report.status == "failed" and report.counts["failure_count"] == 1
        assert report.rule_failures == []
    else:
        assert report.status == "completed", (report.counts, len(wire.requests), report.rule_failures)
        assert report.counts["failure_count"] == 0 and len(report.reviewed) == 2
        assert report.counts["rejection_count"] == 0
        expected = {"write": "OSError", "lock": "TimeoutError", "storage": "memory_store_unavailable"}[fault]
        assert report.rule_failures == [expected]
        payload = json.loads(await asyncio.to_thread(report_file(library, report).read_text, encoding="utf-8"))
        assert payload["rule_failures"] == [expected]
        rendered = "\n".join(
            content.result
            for messages, _ in wire.requests[1:]
            for message in messages
            for content in message.contents
            if content.type == "function_result" and isinstance(content.result, str)
        )
        assert "The rules list was not changed" in rendered and "review can continue" in rendered


@pytest.mark.parametrize("invalid", ["inactive", "too_many"])
async def test_invalid_rule_selection_is_rejected_without_a_storage_failure(
    library: Library, invalid: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    first, second = [await library.seed() for _ in range(2)]
    rule_list = RuleList(library.root, library.scope)
    await rule_list.replace((first,), {first, second})
    old_bytes = await asyncio.to_thread(rule_list.path.read_bytes)
    requested = [first] * 26 if invalid == "too_many" else [second, "project:ffffffffffff"]
    wire = ScriptedWire([response(call("memory_set_rules", {"refs": requested})), response(text="Done")])
    monkeypatch.setattr(executor_icode, "create_client", ClientFactory(wire))
    report = await review.run_review(library.project, library.root, PROFILE)
    assert report.status == "completed"
    assert report.counts["rejection_count"] == 1 and report.counts["failure_count"] == 0
    assert report.rule_failures == [] and report.rule_changes == []
    assert await asyncio.to_thread(rule_list.path.read_bytes) == old_bytes
