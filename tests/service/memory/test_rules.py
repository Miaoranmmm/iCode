# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.

"""Cross-task rule lists replace atomically without changing entry schemas."""

from __future__ import annotations

import json
import logging
import stat
import sys
from dataclasses import dataclass
from pathlib import Path

import pytest

from chrys.foundation.platform.files import secure_open_owner_only_binary
from chrys.service.memory.rules import MAX_RULES, RuleList, resolve_rules, rules_for
from chrys.service.memory.storage.file_store import FileMemoryStore
from chrys.service.memory.storage.store import MemoryInputRejected, MemoryScope

PROJECT = MemoryScope("project", "0123456789abcdef")
A, B, C = "project:000000000001", "global:000000000002", "project:000000000003"


@dataclass(frozen=True)
class Active:
    ref: str
    merged_from: tuple[str, ...] = ()


async def test_missing_list_is_empty_and_replacements_are_owner_only_and_project_specific(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    store = FileMemoryStore(tmp_path / "memory")
    rules = rules_for(store, PROJECT)
    assert rules is not None
    # A project with entries has its directory; only the list file is missing.
    rules.path.parent.mkdir(parents=True, mode=0o700)
    with caplog.at_level(logging.WARNING, logger="chrys.service.memory.rules"):
        assert await rules.read((Active(A), Active(B))) == () and not rules.path.exists()
    assert caplog.records == []
    first = await rules.replace((A, B), {A, B, C})
    assert first.before == () and first.after == (A, B)
    assert rules.path == store.root / "projects" / str(PROJECT.project_id) / "rules.json"
    with secure_open_owner_only_binary(rules.path) as stream:
        assert json.load(stream) == [A, B]
    if sys.platform != "win32":
        assert stat.S_IMODE(rules.path.stat().st_mode) == 0o600
    second = await rules.replace((C,), {A, B, C})
    assert second.before == (A, B) and second.after == (C,)
    assert await rules.read() == (C,)
    assert await RuleList(store.root, MemoryScope("project", "fedcba9876543210")).read() == ()
    assert rules_for(store, None) is None


async def test_inactive_refs_are_skipped_on_read_and_rejected_as_a_whole_on_replace(tmp_path: Path) -> None:
    rules = RuleList(tmp_path, PROJECT)
    await rules.replace((A, B), {A, B})
    before = rules.path.read_bytes()
    assert await rules.read((Active(B),)) == (B,)
    with pytest.raises(MemoryInputRejected, match="currently active"):
        await rules.replace((C, A), {C})
    assert rules.path.read_bytes() == before
    assert await rules.read() == (A, B)


async def test_list_limit_and_empty_whole_replacement(tmp_path: Path) -> None:
    rules = RuleList(tmp_path, PROJECT)
    refs = tuple(f"project:{index:012x}" for index in range(MAX_RULES + 1))
    await rules.replace(refs[:-1], set(refs))
    with pytest.raises(MemoryInputRejected, match="at most 25"):
        await rules.replace(refs, set(refs))
    assert await rules.read() == refs[:-1]
    change = await rules.replace((), set(refs))
    assert change.before == refs[:-1] and change.after == ()
    assert await rules.read() == ()


async def test_an_unreadable_list_is_empty_and_warns(tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    store = FileMemoryStore(tmp_path / "memory")
    rules = rules_for(store, PROJECT)
    assert rules is not None
    await rules.replace((A,), {A})
    rules.path.write_text("{not json", encoding="utf-8")
    with caplog.at_level(logging.WARNING, logger="chrys.service.memory.rules"):
        assert await rules.read() == ()
    assert [record.getMessage() for record in caplog.records] == [
        "Memory rules list could not be read; no cross-task rules are offered."
    ]


def test_an_absorbed_rule_resolves_to_the_entry_that_absorbed_it() -> None:
    gone, absorbed, kept = "project:00000000000a", "project:00000000000b", "project:00000000000c"
    active = (Active(A), Active(kept, merged_from=(absorbed,)), Active(B))
    # Order follows the list; an absorbed ref and its survivor collapse to one rule.
    assert resolve_rules((absorbed, A, gone, kept, B), active) == (kept, A, B)
    assert resolve_rules((gone,), active) == ()
    # A live entry keeps its own ref even if another entry once listed it as absorbed.
    assert resolve_rules((A,), (Active(A), Active(C, merged_from=(A,)))) == (A,)
    assert resolve_rules((A,), (Active(C, merged_from=(A,)), Active(A))) == (A,)
