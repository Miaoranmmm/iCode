# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.

"""Recall is independent feedback, and consolidation preserves its complete history."""

from __future__ import annotations

from pathlib import Path

import pytest

from chrys.service.memory import usage
from chrys.service.memory.usage import UsageLog, UsageRecord

FIRST = "project:111111111111"
SECOND = "global:222222222222"
KEEP = "project:333333333333"


async def test_recall_counts_sessions_and_dates_without_changing_feedback_window(tmp_path: Path) -> None:
    log = UsageLog(tmp_path)
    await log.record(
        [
            UsageRecord(FIRST, "v1", "recalled", "2026-10-01T00:00:00Z", "session-a"),
            UsageRecord(FIRST, "v1", "recalled", "2026-11-02T00:00:00Z", "session-a"),
            UsageRecord(FIRST, "v2", "recalled", "2026-11-03T00:00:00Z", "session-b"),
            UsageRecord(SECOND, "v1", "recalled", "2026-11-04T00:00:00Z", "session-b"),
        ]
    )
    ledger = await log.read()
    assert ledger.recalled_count == {FIRST: 3, SECOND: 1}
    assert ledger.recalled_sessions == {FIRST: {"session-a", "session-b"}, SECOND: {"session-b"}}
    assert ledger.latest_recalled[FIRST] == "2026-11-03T00:00:00Z"
    assert ledger.first_recalled_at == "2026-10-01T00:00:00Z"
    assert ledger.used_refs == set()
    assert ledger.latest_used == {}
    assert ledger.first_at is None
    await log.record([UsageRecord(SECOND, "v1", "used", "2026-11-05T00:00:00Z", "extraction")])
    ledger = await log.read()
    assert ledger.first_at == "2026-11-05T00:00:00Z"
    assert ledger.used_refs == {SECOND}
    assert ledger.latest_used == {SECOND: "2026-11-05T00:00:00Z"}


async def test_carry_sums_feedback_and_unions_recall_sessions_without_losing_recency(tmp_path: Path) -> None:
    log = UsageLog(tmp_path)
    await log.record(
        [
            UsageRecord(FIRST, "v1", "used", "2026-11-01T00:00:00Z", "extract-a"),
            UsageRecord(FIRST, "v1", "used", "2026-11-03T00:00:00Z", "extract-b"),
            UsageRecord(FIRST, "v1", "unused", "2026-11-02T00:00:00Z", "extract-c"),
            UsageRecord(FIRST, "v1", "recalled", "2026-10-01T00:00:00Z", "session-a"),
            UsageRecord(FIRST, "v1", "recalled", "2026-11-02T00:00:00Z", "session-b"),
            UsageRecord(SECOND, "v1", "recalled", "2026-11-04T00:00:00Z", "session-a"),
            UsageRecord(KEEP, "v1", "used", "2026-11-02T00:00:00Z", "extract-d"),
            UsageRecord(KEEP, "v1", "recalled", "2026-11-01T00:00:00Z", "session-c"),
        ]
    )
    await log.carry((FIRST, SECOND), KEEP, "v2")
    ledger = await log.read()
    assert ledger.used_count[KEEP] == 3
    assert ledger.unused_count[KEEP] == 1
    assert ledger.latest_used[KEEP] == "2026-11-03T00:00:00Z"
    assert ledger.recalled_count[KEEP] == 4
    assert ledger.recalled_sessions[KEEP] == {"session-a", "session-b", "session-c"}
    assert ledger.latest_recalled[KEEP] == "2026-11-04T00:00:00Z"
    assert ledger.first_recalled_at == "2026-10-01T00:00:00Z"


async def test_legacy_verdict_reader_skips_recalled_rows(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    log = UsageLog(tmp_path)
    await log.record(
        [
            UsageRecord(FIRST, "v1", "recalled", "2026-10-01T00:00:00Z", "session-a"),
            UsageRecord(SECOND, "v1", "used", "2026-11-01T00:00:00Z", "extract-a"),
        ]
    )
    monkeypatch.setattr(usage, "_VERDICTS", ("used", "unused", "conflict"))
    ledger = await log.read()
    assert ledger.recalled_count == {}
    assert ledger.first_at == "2026-11-01T00:00:00Z"
    assert ledger.used_refs == {SECOND}
