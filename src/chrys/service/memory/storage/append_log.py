# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.

"""Owner-only JSONL append transactions shared by memory metadata and originals.

Callers create their private directory and hold their existing log lock before
entering this function. A torn tail is separated from the new records, short
writes are completed, and a failed write or sync rolls back and syncs the
original length before releasing the descriptor. Optional rollover runs under
that same caller-owned lock, preserving every prior archive.
"""

from __future__ import annotations

import os
from collections.abc import Callable
from pathlib import Path

from chrys.foundation.platform.files import secure_open_owner_only_append


def append_owner_only_jsonl(
    path: Path,
    payload: bytes,
    *,
    max_bytes: int | None = None,
    rollover_to: Callable[[], Path] | None = None,
) -> None:
    """Append complete encoded lines under the caller's existing transaction lock."""
    if (max_bytes is None) != (rollover_to is None):
        raise ValueError("An append rollover needs both a byte limit and an archive destination.")
    fd = secure_open_owner_only_append(path).fd
    try:
        size = os.fstat(fd).st_size
        separator = b""
        if size:
            os.lseek(fd, -1, os.SEEK_END)
            if os.read(fd, 1) != b"\n":
                separator = b"\n"
        if max_bytes is not None and size and size + len(separator) + len(payload) > max_bytes:
            if rollover_to is None:
                raise ValueError("An append rollover needs an archive destination.")
            os.close(fd)
            fd = -1
            path.rename(rollover_to())
            fd = secure_open_owner_only_append(path).fd
            size = 0
            separator = b""
        try:
            _write_all(fd, separator + payload)
            os.fsync(fd)
        except BaseException:
            os.ftruncate(fd, size)
            os.fsync(fd)
            raise
    finally:
        if fd != -1:
            os.close(fd)


def _write_all(fd: int, payload: bytes) -> None:
    remaining = memoryview(payload)
    while remaining:
        written = os.write(fd, remaining)
        if written <= 0:
            raise OSError("The memory log could not be written.")
        remaining = remaining[written:]
