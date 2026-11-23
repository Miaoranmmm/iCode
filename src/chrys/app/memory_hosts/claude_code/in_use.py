# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.

"""Bounded transcript recall of memory reads, without inspecting their sources."""

from __future__ import annotations

import json
import os
import time
from pathlib import Path
from typing import TextIO

from chrys.app.memory_hosts.history import MAX_HISTORY_BYTES
from chrys.foundation.platform.files import secure_open_regular_binary
from chrys.service.memory.related_refs import read_refs
from chrys.service.memory.storage.store import (
    GLOBAL_SCOPE,
    CatalogItem,
    MemoryOperationError,
    MemoryScope,
    MemoryStore,
    parse_ref,
)

SCAN_BUDGET_SECONDS = 2.0
_CHUNK_BYTES = 64 * 1024
_UNAVAILABLE = "Memory in-use transcript is unavailable; continuing with the catalog.\n"


def _check_deadline(deadline: float) -> None:
    if time.monotonic() >= deadline:
        raise TimeoutError("Memory in-use transcript scan timed out.")


def read_memory_refs(path: str | Path, diagnostic: TextIO) -> tuple[str, ...]:
    """Skip malformed lines; return newest read refs only if the bounded scan finishes."""
    try:
        deadline = time.monotonic() + SCAN_BUDGET_SECONDS
        with secure_open_regular_binary(Path(path)) as handle:
            size = os.fstat(handle.fileno()).st_size
            offset = max(0, size - MAX_HISTORY_BYTES)
            handle.seek(offset)
            chunks: list[bytes] = []
            remaining = MAX_HISTORY_BYTES
            while remaining:
                _check_deadline(deadline)
                chunk = handle.read(min(_CHUNK_BYTES, remaining))
                if not chunk:
                    break
                chunks.append(chunk)
                remaining -= len(chunk)
            _check_deadline(deadline)
        payload = b"".join(chunks)
        refs: list[str] = []
        for line in payload.splitlines():
            _check_deadline(deadline)
            if b"memory_read" not in line:
                continue
            try:
                record = json.loads(line)
            except ValueError, UnicodeError, RecursionError:
                _check_deadline(deadline)
                continue
            _check_deadline(deadline)
            if not isinstance(record, dict) or record.get("type") != "assistant":
                continue
            if record.get("isSidechain") or record.get("agentId"):
                continue
            message = record.get("message")
            if not isinstance(message, dict) or message.get("role") != "assistant":
                continue
            content = message.get("content")
            if not isinstance(content, list):
                continue
            for block in content:
                _check_deadline(deadline)
                if not isinstance(block, dict) or block.get("type") != "tool_use":
                    continue
                name = block.get("name")
                if isinstance(name, str) and name.endswith("memory_read"):
                    refs.extend(read_refs(name, block.get("input")))
        _check_deadline(deadline)
        return tuple(dict.fromkeys(reversed(refs)))
    except OSError, ValueError, UnicodeError, RecursionError:
        diagnostic.write(_UNAVAILABLE)
        return ()


async def in_use_items(store: MemoryStore, project: MemoryScope | None, refs: tuple[str, ...]) -> list[CatalogItem]:
    """Read only the current workspace's active stored entries, keeping transcript order."""
    items: list[CatalogItem] = []
    for ref in refs:
        try:
            scope_name, _ = parse_ref(ref)
            if scope_name == "project" and project is None:
                continue
            scope = GLOBAL_SCOPE if scope_name == "global" else project
            if scope is None:
                continue
            stored = await store.get(scope, ref)
        except MemoryOperationError:
            continue
        entry = stored.entry
        if stored.archived or entry.status == "withdrawn":
            continue
        items.append(CatalogItem(entry.ref, entry.type, entry.title, entry.applies_when, entry.updated, entry.topic))
    return items
