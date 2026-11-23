# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.

"""The usage ledger appends, tolerates damage and carries a use to the kept entry."""

from __future__ import annotations

import asyncio
from pathlib import Path

from chrys.service.memory.usage import UsageLog, UsageRecord
from tests.support.secure_files import plant_owner_only_bytes

FIRST = "project:111111111111"
SECOND = "project:222222222222"
KEEP = "project:333333333333"


async def test_the_reader_keeps_the_latest_moments_and_skips_damaged_lines(tmp_path: Path) -> None:
    payload = (
        b'{"ref":"' + FIRST.encode() + b'","version":null,"verdict":"used","at":"2026-11-01T00:00:00Z","source":"s"}\n'
        b'{"ref":"' + FIRST.encode() + b'","version":"v1","verdict":"used","at":"2026-11-03T00:00:00Z","source":"s"}\n'
        b"not json\n"
        b'{"ref":"'
        + SECOND.encode()
        + b'","version":null,"verdict":"unused","at":"2026-10-30T00:00:00Z","source":"s"}\n'
        b'{"ref":"' + FIRST.encode() + b'","verdict":"used","at":"2026-11-04T00:00:00Z"}\n'
        b'{"ref":"'
        + SECOND.encode()
        + b'","version":null,"verdict":"conflict","at":"2026-11-05T00:00:00Z","source":"r"}\n'
        b'{"ref":"' + KEEP.encode() + b'","version":null,"verdict":"used","at":"2026-11-06T00:00:00Z"'
    )
    await asyncio.to_thread(plant_owner_only_bytes, tmp_path / "usage.jsonl", payload)
    ledger = await UsageLog(tmp_path).read()
    assert ledger.latest_used == {FIRST: "2026-11-03T00:00:00Z"}
    assert ledger.latest_conflict == {SECOND: "2026-11-05T00:00:00Z"}
    assert ledger.used_refs == {FIRST}
    # Observation starts at the earliest row of any verdict, wherever it sits in the file.
    assert ledger.first_at == "2026-10-30T00:00:00Z"


async def test_a_missing_or_unreadable_ledger_is_empty(tmp_path: Path) -> None:
    assert (await UsageLog(tmp_path / "missing").read()).latest_used == {}
    await asyncio.to_thread((tmp_path / "usage.jsonl").mkdir)
    assert (await UsageLog(tmp_path).read()).latest_used == {}


async def test_carry_gives_the_kept_entry_each_deleted_entrys_latest_use(tmp_path: Path) -> None:
    log = UsageLog(tmp_path)
    await log.record(
        [
            UsageRecord(FIRST, None, "used", "2026-11-01T00:00:00Z", "s"),
            UsageRecord(FIRST, None, "used", "2026-11-04T00:00:00Z", "s"),
            UsageRecord(SECOND, None, "unused", "2026-11-05T00:00:00Z", "s"),
        ]
    )
    await log.carry((FIRST, SECOND, "project:444444444444"), KEEP, "v9")
    ledger = await log.read()
    assert ledger.latest_used[KEEP] == "2026-11-04T00:00:00Z"
    assert "project:444444444444" not in ledger.latest_used
