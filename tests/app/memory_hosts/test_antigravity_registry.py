# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.

"""Antigravity host identities and one-shot call tickets under a persistent lock."""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path

import pytest

from chrys.app.memory_hosts.antigravity import registry as registry_module
from chrys.app.memory_hosts.antigravity.registry import (
    AntigravityRegistry,
    CallTicket,
    canonical_args_digest,
    is_antigravity_process,
    session_project_directory,
    transcript_in_artifacts_dir,
)
from chrys.app.memory_hosts.context import ANTIGRAVITY_SOURCE_UNAVAILABLE
from chrys.app.memory_hosts.host_process import (
    HostKey,
    ProcessInfo,
    find_host_matching,
    verify_host_matching,
)
from chrys.service.memory.storage.store import MemoryOperationError
from tests.support.symlinks import symlink_or_skip

HOST = HostKey(10, 1_700_000)
CONVERSATION = "11111111-1111-4111-8111-111111111111"


@dataclass(frozen=True)
class Tree:
    records: dict[int, ProcessInfo | None]

    def inspect(self, pid: int) -> ProcessInfo | None:
        return self.records.get(pid)


def process(pid: int, ppid: int, exe: str, *, started: int = 1_700_000) -> ProcessInfo:
    return ProcessInfo(pid, ppid, exe, started, (exe,))


def live_tree() -> Tree:
    return Tree({os.getpid(): process(os.getpid(), 10, "python"), 10: process(10, 0, "/fixtures/agy")})


def ticket(step: int, *, conversation: str = CONVERSATION, workspace: Path, artifacts: Path) -> CallTicket:
    return CallTicket(
        HOST,
        conversation,
        conversation,
        str(artifacts),
        str(artifacts / ".system_generated" / "logs" / "transcript_full.jsonl"),
        str(workspace),
        step,
        "chrys-memory_memory",
        "memory_read",
        canonical_args_digest({}),
    )


@pytest.fixture
def workspace(tmp_path: Path) -> Path:
    directory = tmp_path / "workspace"
    directory.mkdir()
    return directory


@pytest.fixture
def artifacts(tmp_path: Path) -> Path:
    directory = tmp_path / "artifacts"
    (directory / ".system_generated" / "logs").mkdir(parents=True)
    return directory


@pytest.mark.parametrize("exe", ["/custom/bin/agy", "C:\\Apps\\AGY.EXE", "language_server", "/x/Antigravity.exe"])
def test_every_antigravity_executable_name_matches(exe: str) -> None:
    assert is_antigravity_process(exe) is True


@pytest.mark.parametrize("exe", ["/bin/not-agy", "/bin/agy-wrapper", "python", "antigravity_helper"])
def test_only_the_executable_name_identifies_the_host(exe: str) -> None:
    assert is_antigravity_process(exe) is False


def test_ancestor_matching_crosses_wrappers_and_rejects_a_reused_pid() -> None:
    tree = Tree(
        {
            10: process(10, 20, "python"),
            20: process(20, 30, "uv"),
            30: process(30, 0, "/custom/bin/agy", started=1_700_000),
        }
    )
    assert find_host_matching(tree, 10, matches=is_antigravity_process) == HostKey(30, 1_700_000)
    assert verify_host_matching(tree, HostKey(30, 1_700_000), matches=is_antigravity_process) is True
    assert verify_host_matching(tree, HostKey(30, 1), matches=is_antigravity_process) is False
    tree.records[30] = process(30, 0, "python", started=1_700_000)
    assert verify_host_matching(tree, HostKey(30, 1_700_000), matches=is_antigravity_process) is False


def test_workspace_binding_refuses_the_root_home_relative_and_missing_directories(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("USERPROFILE", str(home))
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    assert session_project_directory(str(workspace)) == str(workspace.resolve())
    for rejected in (
        None,
        3,
        "",
        "relative/path",
        str(tmp_path / "missing"),
        str(home),
        str(Path(workspace.anchor)),
    ):
        assert session_project_directory(rejected) is None


def test_a_transcript_must_normalize_inside_its_own_artifacts_directory(tmp_path: Path) -> None:
    artifacts = tmp_path / "artifacts"
    transcript = artifacts / ".system_generated" / "logs" / "transcript_full.jsonl"
    assert transcript_in_artifacts_dir(str(transcript), str(artifacts)) is True
    assert (
        transcript_in_artifacts_dir(
            str(artifacts / "." / ".system_generated" / "logs" / ".." / "logs" / transcript.name), str(artifacts)
        )
        is True
    )
    for outside in (
        str(tmp_path / "other" / "transcript.jsonl"),
        str(artifacts / ".." / "escaped.jsonl"),
        str(artifacts),
        "relative/transcript.jsonl",
        "",
        None,
    ):
        assert transcript_in_artifacts_dir(outside, str(artifacts)) is False
    assert transcript_in_artifacts_dir(str(transcript), str(transcript)) is False


def test_canonical_arguments_ignore_key_order_and_change_with_values() -> None:
    assert canonical_args_digest({"b": 1, "a": [1, 2]}) == canonical_args_digest({"a": [1, 2], "b": 1})
    assert canonical_args_digest({"a": 1}) != canonical_args_digest({"a": 2})
    assert canonical_args_digest({"中文": "换行\n"}) == canonical_args_digest({"中文": "换行\n"})


def test_a_ticket_is_consumed_once_and_the_lock_file_outlives_it(
    tmp_path: Path, workspace: Path, artifacts: Path
) -> None:
    registry = AntigravityRegistry(tmp_path / "memory")
    tree = live_tree()
    registry.issue_ticket(tree, ticket(2, workspace=workspace, artifacts=artifacts))
    path = registry.ticket_path(HOST, CONVERSATION, 2)
    assert path.is_file()
    consumed = registry.consume_ticket(
        tree,
        HOST,
        conversation_id=CONVERSATION,
        step_idx=2,
        tool_name="memory_read",
        args_sha256=canonical_args_digest({}),
        artifacts_dir=str(artifacts),
    )
    assert consumed.step_idx == 2 and consumed.project_dir == str(workspace)
    assert not path.exists()
    with pytest.raises(MemoryOperationError) as failure:
        registry.consume_ticket(
            tree,
            HOST,
            conversation_id=CONVERSATION,
            step_idx=2,
            tool_name="memory_read",
            args_sha256=canonical_args_digest({}),
            artifacts_dir=str(artifacts),
        )
    assert failure.value.message == ANTIGRAVITY_SOURCE_UNAVAILABLE
    assert registry.calls_lock_path.is_file()


@pytest.mark.parametrize(
    "change",
    [
        {"tool_name": "memory_save"},
        {"step_idx": 3},
        {"conversation_id": "22222222-2222-4222-8222-222222222222"},
        {"args_sha256": canonical_args_digest({"ref": "global:1"})},
    ],
)
def test_a_crossed_ticket_is_rejected_without_being_deleted(
    tmp_path: Path, workspace: Path, artifacts: Path, change: dict[str, object]
) -> None:
    registry = AntigravityRegistry(tmp_path / "memory")
    tree = live_tree()
    registry.issue_ticket(tree, ticket(2, workspace=workspace, artifacts=artifacts))
    conversation: str = CONVERSATION
    step: int = 2
    tool: str = "memory_read"
    digest: str = canonical_args_digest({})
    if "conversation_id" in change:
        conversation = str(change["conversation_id"])
    if "step_idx" in change:
        step = int(change["step_idx"])
    if "tool_name" in change:
        tool = str(change["tool_name"])
    if "args_sha256" in change:
        digest = str(change["args_sha256"])
    with pytest.raises(MemoryOperationError) as failure:
        registry.consume_ticket(
            tree,
            HOST,
            conversation_id=conversation,
            step_idx=step,
            tool_name=tool,
            args_sha256=digest,
            artifacts_dir=str(artifacts),
        )
    assert failure.value.message == ANTIGRAVITY_SOURCE_UNAVAILABLE
    assert registry.ticket_path(HOST, CONVERSATION, 2).is_file()
    registry.consume_ticket(
        tree,
        HOST,
        conversation_id=CONVERSATION,
        step_idx=2,
        tool_name="memory_read",
        args_sha256=canonical_args_digest({}),
        artifacts_dir=str(artifacts),
    )


def test_a_deletion_that_cannot_be_proven_refuses_the_call(
    tmp_path: Path, workspace: Path, artifacts: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    registry = AntigravityRegistry(tmp_path / "memory")
    tree = live_tree()
    registry.issue_ticket(tree, ticket(2, workspace=workspace, artifacts=artifacts))
    original = registry_module.secure_unlink_owner_verified
    monkeypatch.setattr(registry_module, "secure_unlink_owner_verified", lambda path: False)
    with pytest.raises(MemoryOperationError):
        registry.consume_ticket(
            tree,
            HOST,
            conversation_id=CONVERSATION,
            step_idx=2,
            tool_name="memory_read",
            args_sha256=canonical_args_digest({}),
            artifacts_dir=str(artifacts),
        )
    assert registry.ticket_path(HOST, CONVERSATION, 2).is_file()
    monkeypatch.setattr(registry_module, "secure_unlink_owner_verified", original)
    registry.consume_ticket(
        tree,
        HOST,
        conversation_id=CONVERSATION,
        step_idx=2,
        tool_name="memory_read",
        args_sha256=canonical_args_digest({}),
        artifacts_dir=str(artifacts),
    )


def test_issuing_tickets_prunes_expired_and_excess_ones_without_removing_the_lock(
    tmp_path: Path, workspace: Path, artifacts: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(registry_module, "TICKETS_PER_HOST", 3)
    registry = AntigravityRegistry(tmp_path / "memory")
    tree = live_tree()
    for step in range(5):
        registry.issue_ticket(tree, ticket(step, workspace=workspace, artifacts=artifacts))
    directory = registry.host_directory(HOST)
    assert len(list(directory.glob("*.json"))) == 3
    assert registry.ticket_path(HOST, CONVERSATION, 4).is_file()

    monkeypatch.setattr(registry_module, "TICKET_TTL_SECONDS", 10)
    stale = registry.ticket_path(HOST, CONVERSATION, 0)
    stale.write_bytes(b"{}")
    os.utime(stale, (0, 0))
    registry.issue_ticket(tree, ticket(5, workspace=workspace, artifacts=artifacts))
    assert not stale.exists()
    assert registry.calls_lock_path.is_file()


def test_dead_host_directories_are_removed_but_the_current_host_and_lock_stay(
    tmp_path: Path, workspace: Path, artifacts: Path
) -> None:
    registry = AntigravityRegistry(tmp_path / "memory")
    tree = live_tree()
    registry.issue_ticket(tree, ticket(2, workspace=workspace, artifacts=artifacts))
    dead = registry.host_directory(HostKey(30, 3))
    dead.mkdir(parents=True)
    (dead / "leftover.json").write_text(json.dumps({"stale": True}), encoding="utf-8")
    assert registry.calls_dir.is_dir()
    registry.prune_dead_hosts(tree, HOST)
    assert not dead.exists()
    assert registry.host_directory(HOST).is_dir()
    assert registry.calls_lock_path.is_file()


def test_ticket_host_identity_and_liveness_are_rechecked_under_the_lock(
    tmp_path: Path, workspace: Path, artifacts: Path
) -> None:
    registry = AntigravityRegistry(tmp_path / "memory")
    tree = live_tree()
    dead = Tree({os.getpid(): process(os.getpid(), 10, "python"), 10: process(10, 0, "/fixtures/agy", started=9)})
    with pytest.raises(MemoryOperationError):
        registry.issue_ticket(dead, ticket(2, workspace=workspace, artifacts=artifacts))
    registry.issue_ticket(tree, ticket(2, workspace=workspace, artifacts=artifacts))
    with pytest.raises(MemoryOperationError):
        registry.consume_ticket(
            dead,
            HOST,
            conversation_id=CONVERSATION,
            step_idx=2,
            tool_name="memory_read",
            args_sha256=canonical_args_digest({}),
            artifacts_dir=str(artifacts),
        )
    assert registry.ticket_path(HOST, CONVERSATION, 2).is_file()


def test_a_ticket_over_the_read_limit_is_refused_before_anything_lands(
    tmp_path: Path, workspace: Path, artifacts: Path
) -> None:
    registry = AntigravityRegistry(tmp_path / "memory")
    oversized = ticket(2, conversation="c" * (16 * 1024), workspace=workspace, artifacts=artifacts)
    with pytest.raises(MemoryOperationError) as failure:
        registry.issue_ticket(live_tree(), oversized)
    assert failure.value.message == ANTIGRAVITY_SOURCE_UNAVAILABLE
    assert not registry.host_root.exists()


def test_a_request_artifacts_directory_must_match_the_ticket(tmp_path: Path, workspace: Path, artifacts: Path) -> None:
    registry = AntigravityRegistry(tmp_path / "memory")
    tree = live_tree()
    registry.issue_ticket(tree, ticket(2, workspace=workspace, artifacts=artifacts))
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    with pytest.raises(MemoryOperationError) as failure:
        registry.consume_ticket(
            tree,
            HOST,
            conversation_id=CONVERSATION,
            step_idx=2,
            tool_name="memory_read",
            args_sha256=canonical_args_digest({}),
            artifacts_dir=str(elsewhere),
        )
    assert failure.value.message == ANTIGRAVITY_SOURCE_UNAVAILABLE
    assert registry.ticket_path(HOST, CONVERSATION, 2).is_file()
    # The same directory spelled with a detour normalizes back to the ticket's.
    consumed = registry.consume_ticket(
        tree,
        HOST,
        conversation_id=CONVERSATION,
        step_idx=2,
        tool_name="memory_read",
        args_sha256=canonical_args_digest({}),
        artifacts_dir=str(artifacts / ".." / artifacts.name),
    )
    assert consumed.step_idx == 2


def test_a_symlinked_calls_directory_is_refused_and_leaves_the_target_alone(
    tmp_path: Path, workspace: Path, artifacts: Path
) -> None:
    registry = AntigravityRegistry(tmp_path / "memory")
    registry.host_root.mkdir(parents=True)
    victim = tmp_path / "victim"
    (victim / "30-3").mkdir(parents=True)
    important = victim / "30-3" / "important.txt"
    important.write_text("keep", encoding="utf-8")
    symlink_or_skip(registry.calls_dir, victim, target_is_directory=True)
    with pytest.raises(MemoryOperationError) as failure:
        registry.prune_dead_hosts(live_tree(), HOST)
    assert failure.value.message == ANTIGRAVITY_SOURCE_UNAVAILABLE
    assert important.read_text(encoding="utf-8") == "keep"


def test_a_symlinked_host_directory_is_skipped_and_leaves_the_target_alone(
    tmp_path: Path, workspace: Path, artifacts: Path
) -> None:
    registry = AntigravityRegistry(tmp_path / "memory")
    registry.host_root.mkdir(parents=True)
    registry.calls_dir.mkdir()
    victim = tmp_path / "victim"
    victim.mkdir()
    important = victim / "important.txt"
    important.write_text("keep", encoding="utf-8")
    link = registry.host_directory(HostKey(30, 3))
    symlink_or_skip(link, victim, target_is_directory=True)
    registry.prune_dead_hosts(live_tree(), HOST)
    assert important.read_text(encoding="utf-8") == "keep"
    assert link.is_symlink()


def test_a_symlinked_host_root_is_refused(tmp_path: Path) -> None:
    registry = AntigravityRegistry(tmp_path / "memory")
    target = tmp_path / "target"
    target.mkdir()
    registry.host_root.parent.mkdir(parents=True)
    symlink_or_skip(registry.host_root, target, target_is_directory=True)
    with pytest.raises(MemoryOperationError) as failure:
        registry.prune_dead_hosts(live_tree(), None)
    assert failure.value.message == ANTIGRAVITY_SOURCE_UNAVAILABLE
    assert list(target.iterdir()) == []
