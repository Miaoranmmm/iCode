# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.

"""Process identities and ancestor matching shared by every memory host."""

from __future__ import annotations

import ntpath
import os
from collections.abc import Callable
from dataclasses import dataclass
from typing import Protocol

Matcher = Callable[[str], bool]


@dataclass(frozen=True, slots=True)
class HostKey:
    """A process identity that cannot survive PID reuse."""

    pid: int
    started_us: int


@dataclass(frozen=True, slots=True)
class ProcessInfo:
    """The executable and real parent of one inspected process."""

    pid: int
    ppid: int
    exe: str
    started_us: int
    argv: tuple[str, ...] | None


class ProcessTree(Protocol):
    """Inspect a live process, returning None when its identity is unavailable."""

    def inspect(self, pid: int) -> ProcessInfo | None: ...


class SystemProcessTree:
    """Read process facts from psutil without trusting argv to identify a host."""

    def inspect(self, pid: int) -> ProcessInfo | None:
        import psutil

        try:
            process = psutil.Process(pid)
            with process.oneshot():
                started_us = int(process.create_time() * 1_000_000)
                exe = process.exe()
                ppid = process.ppid()
                try:
                    argv = tuple(process.cmdline())
                except psutil.AccessDenied:
                    argv = None
            if not process.is_running():
                return None
            return ProcessInfo(pid, ppid, exe, started_us, argv)
        except psutil.Error:
            return None


def executable_matches(exe: str, names: frozenset[str]) -> bool:
    """A host is its executable's file name, never a path segment or argv word."""
    return ntpath.basename(exe).casefold() in names


def find_host_matching(tree: ProcessTree, pid: int | None = None, *, matches: Matcher) -> HostKey | None:
    """Find the nearest matching ancestor, including across wrapper processes."""
    current = tree.inspect(os.getpid() if pid is None else pid)
    seen: set[int] = set()
    while current is not None:
        seen.add(current.pid)
        if current.ppid <= 0 or current.ppid in seen:
            return None
        current = tree.inspect(current.ppid)
        if current is not None and matches(current.exe):
            return HostKey(current.pid, current.started_us)
    return None


def verify_host_matching(tree: ProcessTree, key: HostKey, *, matches: Matcher) -> bool:
    """Check the frozen host directly, without choosing another ancestor."""
    process = tree.inspect(key.pid)
    return process is not None and process.started_us == key.started_us and matches(process.exe)
