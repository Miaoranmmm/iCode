# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.

"""Antigravity host identities and one-shot call tickets under a persistent lock."""

from __future__ import annotations

import contextlib
import hashlib
import json
import os
import stat
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, cast

from chrys.app.memory_hosts.context import ANTIGRAVITY_SOURCE_UNAVAILABLE
from chrys.app.memory_hosts.host_process import (
    HostKey,
    ProcessTree,
    executable_matches,
    verify_host_matching,
)
from chrys.foundation.platform.files import (
    atomic_write_owner_only_bytes,
    read_owner_verified_bounded,
    secure_unlink_owner_verified,
)
from chrys.foundation.util.lock import FileLock
from chrys.service.memory.storage.store import MemoryOperationError

# The desktop IDE, its language server and the CLI all run the plugin.
HOST_EXECUTABLES = frozenset(
    {"agy", "agy.exe", "language_server", "language_server.exe", "antigravity", "antigravity.exe"}
)
TICKET_LIMIT = 16 * 1024
# A ticket nobody consumed is a call that never reached this process.
TICKET_TTL_SECONDS = 24 * 60 * 60
TICKETS_PER_HOST = 256
LOCK_TIMEOUT_SECONDS = 5.0


def is_antigravity_process(exe: str) -> bool:
    """Match the executable's own name, never a wrapper or an argv word."""
    return executable_matches(exe, HOST_EXECUTABLES)


def session_project_directory(cwd: object) -> str | None:
    """The workspace a call may bind, refusing the filesystem root and the home directory."""
    if not isinstance(cwd, str) or not cwd or not os.path.isabs(cwd):
        return None
    try:
        resolved = Path(cwd).resolve()
        home = Path.home().resolve()
    except OSError:
        return None
    if not resolved.is_dir() or resolved == Path(resolved.anchor) or resolved == home:
        return None
    return str(resolved)


def _normalized_absolute(value: object) -> Path | None:
    if not isinstance(value, str) or not value or not os.path.isabs(value):
        return None
    try:
        return Path(os.path.normpath(value)).resolve(strict=False)
    except OSError, ValueError:
        return None


def _same_directory(left: object, right: object) -> bool:
    """Whether two spellings name one directory, after normalization and platform casing."""
    first, second = _normalized_absolute(left), _normalized_absolute(right)
    if first is None or second is None:
        return False
    return os.path.normcase(str(first)) == os.path.normcase(str(second))


def _is_link(info: os.stat_result) -> bool:
    """Whether one directory entry is a link that must never be traversed."""
    if stat.S_ISLNK(info.st_mode):
        return True
    return sys.platform == "win32" and bool(cast(Any, info).st_file_attributes & stat.FILE_ATTRIBUTE_REPARSE_POINT)


def _link_free(path: Path) -> bool:
    """Whether every existing component of *path*, from the filesystem root down, is a real entry.

    The ticket tree lives under the user's memory directory, which the
    secure-file helpers already treat as link-free: a planted symlink anywhere
    on the way must never redirect a read, a write or a deletion outside it.
    """
    absolute = path.absolute()
    current = Path(absolute.anchor)
    for part in absolute.parts[1:]:
        current /= part
        try:
            info = os.lstat(current)
        except FileNotFoundError:
            return True
        except OSError:
            return False
        if _is_link(info):
            return False
    return True


def transcript_in_artifacts_dir(transcript_path: object, artifacts_dir: object) -> bool:
    """A transcript belongs to the session whose artifacts directory holds it."""
    transcript = _normalized_absolute(transcript_path)
    artifacts = _normalized_absolute(artifacts_dir)
    if transcript is None or artifacts is None:
        return False
    return transcript != artifacts and transcript.is_relative_to(artifacts)


def canonical_args_digest(arguments: object) -> str:
    """The one spelling both the hook and the MCP request must agree on."""
    encoded = json.dumps(arguments, sort_keys=True, ensure_ascii=True, separators=(",", ":"))
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


@dataclass(frozen=True, slots=True)
class CallTicket:
    """One PreToolUse approval: everything this call froze about its source."""

    host: HostKey
    conversation_id: str
    root_conversation_id: str
    artifacts_dir: str
    transcript_path: str
    project_dir: str | None
    step_idx: int
    server_name: str
    tool_name: str
    args_sha256: str
    # The host explicitly authorized a session with no project workspace, so
    # only global memory may be used. A missing workspace alone never does.
    allow_global_without_project: bool = False


def _source_error() -> MemoryOperationError:
    return MemoryOperationError("memory_store_unavailable", ANTIGRAVITY_SOURCE_UNAVAILABLE)


def _encode(ticket: CallTicket) -> bytes:
    payload = {
        "host_pid": ticket.host.pid,
        "host_started_us": ticket.host.started_us,
        "conversation_id": ticket.conversation_id,
        "root_conversation_id": ticket.root_conversation_id,
        "artifacts_dir": ticket.artifacts_dir,
        "transcript_path": ticket.transcript_path,
        "project_dir": ticket.project_dir,
        "step_idx": ticket.step_idx,
        "server_name": ticket.server_name,
        "tool_name": ticket.tool_name,
        "args_sha256": ticket.args_sha256,
        "allow_global_without_project": ticket.allow_global_without_project,
    }
    return json.dumps(payload, ensure_ascii=True, separators=(",", ":")).encode("utf-8")


def _decode(payload: bytes) -> CallTicket:
    data = json.loads(payload)
    if not isinstance(data, dict) or set(data) != {
        "host_pid",
        "host_started_us",
        "conversation_id",
        "root_conversation_id",
        "artifacts_dir",
        "transcript_path",
        "project_dir",
        "step_idx",
        "server_name",
        "tool_name",
        "args_sha256",
        "allow_global_without_project",
    }:
        raise ValueError("Ticket fields do not match.")
    pid, started, step = data["host_pid"], data["host_started_us"], data["step_idx"]
    if not isinstance(pid, int) or isinstance(pid, bool) or pid <= 0:
        raise ValueError("Ticket host pid is invalid.")
    if not isinstance(started, int) or isinstance(started, bool) or started < 0:
        raise ValueError("Ticket host start is invalid.")
    if not isinstance(step, int) or isinstance(step, bool) or step < 0:
        raise ValueError("Ticket step is invalid.")
    allow_global = data["allow_global_without_project"]
    if not isinstance(allow_global, bool):
        raise ValueError("Ticket no-project authorization is invalid.")
    fields: dict[str, str] = {}
    for name in ("conversation_id", "root_conversation_id", "artifacts_dir", "transcript_path"):
        value = data[name]
        if not isinstance(value, str) or not value:
            raise ValueError(f"Ticket {name} is invalid.")
        fields[name] = value
    for name in ("server_name", "tool_name", "args_sha256"):
        value = data[name]
        if not isinstance(value, str) or not value:
            raise ValueError(f"Ticket {name} is invalid.")
        fields[name] = value
    project = data["project_dir"]
    if project is not None and (not isinstance(project, str) or not project):
        raise ValueError("Ticket project_dir is invalid.")
    return CallTicket(
        HostKey(pid, started),
        fields["conversation_id"],
        fields["root_conversation_id"],
        fields["artifacts_dir"],
        fields["transcript_path"],
        project,
        step,
        fields["server_name"],
        fields["tool_name"],
        fields["args_sha256"],
        allow_global,
    )


def _regular_file_mtime(path: Path) -> float | None:
    try:
        info = os.lstat(path)
    except OSError:
        return None
    return info.st_mtime if stat.S_ISREG(info.st_mode) else None


def _host_key(name: str) -> HostKey | None:
    pid, separator, started = name.partition("-")
    if not separator or not pid.isdecimal() or not started.isdecimal():
        return None
    return HostKey(int(pid), int(started))


class AntigravityRegistry:
    """Per-host call directories under one lock file that outlives all of them."""

    def __init__(self, root: Path) -> None:
        self.root = root
        self.host_root = root / "hosts" / "antigravity"
        self.calls_dir = self.host_root / "calls"
        # Locking a path that is replaced would split the inode; this file is never removed.
        self.calls_lock_path = self.host_root / "calls.lock"

    def host_directory(self, key: HostKey) -> Path:
        return self.calls_dir / f"{key.pid}-{key.started_us}"

    def ticket_path(self, key: HostKey, conversation_id: str, step_idx: int) -> Path:
        digest = hashlib.sha256(conversation_id.encode("utf-8")).hexdigest()
        return self.host_directory(key) / f"{digest}-{step_idx}.json"

    def _prepare_host_root(self) -> None:
        """Create the ticket tree, refusing any link on the way to it.

        ``mkdir(exist_ok=True)`` would accept an existing symlink as the host
        root and carry every later lock, read and write to wherever it points.
        """
        if not _link_free(self.host_root) or not _link_free(self.calls_dir):
            raise _source_error()
        self.host_root.mkdir(mode=0o700, parents=True, exist_ok=True)
        if not _link_free(self.host_root) or not _link_free(self.calls_dir):
            raise _source_error()

    def _verify(self, tree: ProcessTree, key: HostKey) -> None:
        if not verify_host_matching(tree, key, matches=is_antigravity_process):
            raise _source_error()

    def _prune_tickets(self, key: HostKey) -> None:
        """Make room for one more ticket: expired files go, then the oldest beyond the cap.

        The cap is a steady-state bound, so the trim leaves one free slot for
        the caller's own write; a file that cannot be deleted refuses the write
        rather than growing the directory past the bound.
        """
        directory = self.host_directory(key)
        if not _link_free(directory):
            raise _source_error()
        try:
            names = [entry for entry in directory.iterdir() if entry.name.endswith(".json")]
        except OSError:
            return
        now = time.time()
        remaining: list[tuple[float, Path]] = []
        for path in names:
            mtime = _regular_file_mtime(path)
            if mtime is None:
                continue
            if now - mtime > TICKET_TTL_SECONDS:
                if not secure_unlink_owner_verified(path):
                    raise _source_error()
                continue
            remaining.append((mtime, path))
        if len(remaining) >= TICKETS_PER_HOST:
            remaining.sort()
            for _, path in remaining[: len(remaining) - TICKETS_PER_HOST + 1]:
                if not secure_unlink_owner_verified(path):
                    raise _source_error()

    def _remove_host_directory(self, directory: Path) -> None:
        """Delete one dead host's ticket files and then the directory itself, never through a link.

        A regular file goes through the owner-verified unlink; a link or any
        other entry is left alone, and the directory stays when anything in it
        survives, so a link planted there can never redirect the deletion.
        """
        if not _link_free(directory):
            return
        try:
            entries = list(directory.iterdir())
        except OSError:
            return
        if not _link_free(directory):
            return
        for entry in entries:
            try:
                info = os.lstat(entry)
            except OSError:
                continue
            if not stat.S_ISREG(info.st_mode):
                continue
            secure_unlink_owner_verified(entry)
        with contextlib.suppress(OSError):
            os.rmdir(directory)

    def issue_ticket(self, tree: ProcessTree, ticket: CallTicket) -> None:
        """Write one call ticket after proving the host still exists."""
        payload = _encode(ticket)
        if len(payload) > TICKET_LIMIT:
            # A ticket no consumer could ever read must not land: it would only pile up.
            raise _source_error()
        self._prepare_host_root()
        with FileLock(self.calls_lock_path, timeout=LOCK_TIMEOUT_SECONDS):
            self._verify(tree, ticket.host)
            self._prune_tickets(ticket.host)
            atomic_write_owner_only_bytes(
                self.ticket_path(ticket.host, ticket.conversation_id, ticket.step_idx), payload
            )

    def consume_ticket(
        self,
        tree: ProcessTree,
        key: HostKey,
        *,
        conversation_id: str,
        step_idx: int,
        tool_name: str,
        args_sha256: str,
        artifacts_dir: str,
    ) -> CallTicket:
        """Read, verify and delete exactly one ticket; a deletion that cannot be proven unlinks nothing."""
        self._prepare_host_root()
        with FileLock(self.calls_lock_path, timeout=LOCK_TIMEOUT_SECONDS):
            self._verify(tree, key)
            if not _link_free(self.host_directory(key)):
                raise _source_error()
            path = self.ticket_path(key, conversation_id, step_idx)
            try:
                ticket = _decode(read_owner_verified_bounded(path, max_bytes=TICKET_LIMIT))
            except OSError as error:
                raise _source_error() from error
            except ValueError, TypeError, RecursionError:
                raise _source_error() from None
            if (
                ticket.host != key
                or ticket.conversation_id != conversation_id
                or ticket.step_idx != step_idx
                or ticket.tool_name != tool_name
                or ticket.args_sha256 != args_sha256
                or not _same_directory(artifacts_dir, ticket.artifacts_dir)
                or not transcript_in_artifacts_dir(ticket.transcript_path, ticket.artifacts_dir)
            ):
                raise _source_error()
            if not secure_unlink_owner_verified(path):
                raise _source_error()
            return ticket

    def prune_dead_hosts(self, tree: ProcessTree, current: HostKey | None) -> None:
        """Remove call directories of hosts that no longer exist; the lock file stays."""
        self._prepare_host_root()
        with FileLock(self.calls_lock_path, timeout=LOCK_TIMEOUT_SECONDS):
            if not _link_free(self.calls_dir):
                raise _source_error()
            try:
                entries = list(self.calls_dir.iterdir())
            except FileNotFoundError:
                return
            for entry in entries:
                key = _host_key(entry.name)
                if key is None or (current is not None and key == current):
                    continue
                try:
                    info = os.lstat(entry)
                except OSError:
                    continue
                if not stat.S_ISDIR(info.st_mode) or _is_link(info):
                    continue
                if verify_host_matching(tree, key, matches=is_antigravity_process):
                    continue
                self._remove_host_directory(entry)
