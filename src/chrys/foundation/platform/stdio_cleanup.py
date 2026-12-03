# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.

"""Kill a managed stdio tree and verify that its session or Job is empty before releasing its pipes."""

from __future__ import annotations

import asyncio
import ctypes
import errno
import os
import signal
import sys
from contextlib import suppress
from typing import TYPE_CHECKING

from chrys.foundation.platform.process import ManagedStdioProcess

if TYPE_CHECKING:
    import psutil


async def discard_stream(stream: asyncio.StreamReader) -> None:
    while await stream.read(64 * 1024):
        pass


def _macos_pids(parent: int | None = None) -> list[int]:
    """libproc can enumerate processes even in a host that denies psutil's sysctl(KERN_PROC_ALL)."""
    library = ctypes.CDLL("/usr/lib/libproc.dylib", use_errno=True)
    query = library.proc_listallpids if parent is None else library.proc_listchildpids
    capacity = 128 if parent is not None else 1024
    while True:
        pids = (ctypes.c_int * capacity)()
        args = (pids, ctypes.sizeof(pids))
        count = query(*args) if parent is None else query(parent, *args)
        if count < 0 and parent is not None and ctypes.get_errno() == errno.ESRCH:
            return []
        if count < 0 or (count == 0 and parent is None):
            raise OSError(ctypes.get_errno(), "Could not enumerate processes for session cleanup.")
        if count < capacity:
            return pids[:count]
        capacity *= 2


def _detached_children(leader: int) -> list[psutil.Process]:
    """Retain identities before killing the leader, including helpers that created a new session."""
    import psutil

    if sys.platform == "win32":
        return []
    try:
        children = psutil.Process(leader).children(recursive=True)
    except psutil.NoSuchProcess:
        return []
    except PermissionError:
        if sys.platform != "darwin":
            raise
        children = []
        pending = [leader]
        while pending:
            for pid in _macos_pids(pending.pop()):
                with suppress(psutil.NoSuchProcess):
                    children.append(psutil.Process(pid))
                    pending.append(pid)
    detached = []
    for child in children:
        with suppress(ProcessLookupError):
            if os.getsid(child.pid) != leader:
                detached.append(child)
    return detached


def _kill_remaining(process: ManagedStdioProcess, detached: list[psutil.Process]) -> bool:
    import psutil

    if sys.platform == "win32":
        return bool(process.live_processes())
    for child in detached:
        with suppress(psutil.NoSuchProcess):
            child.kill()
    try:
        members = process.live_processes().keys()
    except PermissionError:
        if sys.platform != "darwin":
            raise
        # We only need membership here. Check the session again before signalling any listed pid.
        members = _macos_pids()
    live = False
    for pid in members:
        with suppress(ProcessLookupError, psutil.NoSuchProcess):
            if os.getsid(pid) == process.pid and psutil.Process(pid).status() != psutil.STATUS_ZOMBIE:
                os.kill(pid, signal.SIGKILL)
                live = True
    for child in detached:
        with suppress(psutil.NoSuchProcess):
            live |= child.is_running() and child.status() != psutil.STATUS_ZOMBIE
    return live


async def close_stdio_tree(process: ManagedStdioProcess) -> None:
    """Cleanup is awaited by an uncancellable owner, including after normal leader exit."""
    try:
        try:
            detached = await asyncio.to_thread(_detached_children, process.pid)
        finally:
            process.kill_tree()
        async with asyncio.timeout(5):
            while await asyncio.to_thread(_kill_remaining, process, detached):  # noqa: ASYNC110 - kernel membership
                await asyncio.sleep(0.02)
            # wait() can depend on EOF when a cancelled reader left a full pipe.
            async with asyncio.TaskGroup() as group:
                group.create_task(discard_stream(process.stdout))
                group.create_task(discard_stream(process.stderr))
                group.create_task(process.wait())
    finally:
        process.close_transports()
