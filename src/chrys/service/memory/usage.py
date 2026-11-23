# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.

"""Append-only ledger of which stored entries a session actually used.

One JSON object per line under the memory root: ``ref``, the entry's
``version`` when recorded (or null), ``verdict`` (``used``, ``unused`` or
``conflict`` or ``recalled``), ``at`` (UTC) and ``source`` (a session key or run id;
for recall, the MCP server instance identifies the session). Each line
is one owner-only append, so concurrent writers cannot interleave a line. A
reader skips malformed or torn lines, and a missing or unreadable ledger is an
empty one. Recording never raises: a failed append is logged and swallowed, so
a memory tool reports success and an extraction run never fails because of it.
"""

from __future__ import annotations

import asyncio
import errno
import json
import logging
import os
from collections.abc import Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Final, Literal

from chrys.foundation.platform.files import secure_open_owner_only_append, secure_open_owner_only_binary
from chrys.service.memory.storage.file_store import FileMemoryStore
from chrys.service.memory.storage.store import MemoryStore, utc_text

logger = logging.getLogger(__name__)

Verdict = Literal["used", "unused", "conflict", "recalled"]
LEDGER_NAME: Final = "usage.jsonl"
_VERDICTS: Final = ("used", "unused", "conflict", "recalled")


@dataclass(frozen=True, slots=True)
class UsageRecord:
    """One ledger line: a judgement about one entry, never its contents."""

    ref: str
    version: str | None
    verdict: Verdict
    at: str
    source: str


@dataclass(slots=True)
class UsageLedger:
    """The ledger collapsed to what its readers need."""

    # ref -> the latest ``used`` moment, as the recorded ISO text.
    latest_used: dict[str, str] = field(default_factory=dict)
    # ref -> the latest ``conflict`` moment, as the recorded ISO text.
    latest_conflict: dict[str, str] = field(default_factory=dict)
    # Every ref with a ``used`` row, however old.
    used_refs: set[str] = field(default_factory=set)
    # The earliest feedback row; recall must not change the feedback observation window.
    first_at: str | None = None
    recalled_count: dict[str, int] = field(default_factory=dict)
    recalled_sessions: dict[str, set[str]] = field(default_factory=dict)
    latest_recalled: dict[str, str] = field(default_factory=dict)
    used_count: dict[str, int] = field(default_factory=dict)
    unused_count: dict[str, int] = field(default_factory=dict)
    first_recalled_at: str | None = None
    _records: list[UsageRecord] = field(default_factory=list, repr=False)


def usage_timestamp() -> str:
    """The ledger's second-resolution UTC timestamp."""
    return utc_text(datetime.now(UTC).replace(microsecond=0))


def _moment(value: str) -> datetime | None:
    try:
        moment = datetime.fromisoformat(value)
    except ValueError:
        return None
    return moment if moment.tzinfo is not None else None


def _verdict(value: object) -> Verdict | None:
    for verdict in _VERDICTS:
        if value == verdict:
            return verdict
    return None


def _record(value: object) -> UsageRecord | None:
    if not isinstance(value, dict):
        return None
    ref, version = value.get("ref"), value.get("version")
    at, source = value.get("at"), value.get("source")
    verdict = _verdict(value.get("verdict"))
    if not isinstance(ref, str) or not ref or not isinstance(source, str):
        return None
    if version is not None and not isinstance(version, str):
        return None
    if verdict is None or not isinstance(at, str) or _moment(at) is None:
        return None
    return UsageRecord(ref, version, verdict, at, source)


def _encode(record: UsageRecord) -> bytes:
    payload = {
        "ref": record.ref,
        "version": record.version,
        "verdict": record.verdict,
        "at": record.at,
        "source": record.source,
    }
    return (json.dumps(payload, sort_keys=False, ensure_ascii=True, separators=(",", ":")) + "\n").encode("utf-8")


def _write_all(fd: int, payload: bytes) -> None:
    remaining = memoryview(payload)
    while remaining:
        written = os.write(fd, remaining)
        if written <= 0:
            raise OSError("The memory usage ledger could not be written.")
        remaining = remaining[written:]


def _keep_latest(target: dict[str, str], ref: str, at: str) -> None:
    previous = _moment(target[ref]) if ref in target else None
    moment = _moment(at)
    if previous is None or (moment is not None and moment > previous):
        target[ref] = at


class UsageLog:
    """Read and append ``<memory root>/usage.jsonl``; writes never propagate a failure."""

    def __init__(self, root: Path) -> None:
        self.path = root / LEDGER_NAME

    async def record(self, records: Sequence[UsageRecord]) -> None:
        if not records:
            return
        try:
            await asyncio.to_thread(self._append, tuple(records))
        except Exception:
            logger.warning("Memory usage feedback could not be recorded; the operation stands.")

    def _append(self, records: tuple[UsageRecord, ...]) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
        handle = secure_open_owner_only_append(self.path)
        try:
            for record in records:
                _write_all(handle.fd, _encode(record))
            os.fsync(handle.fd)
        finally:
            os.close(handle.fd)

    async def read(self) -> UsageLedger:
        try:
            return await asyncio.to_thread(self._read)
        except OSError:
            return UsageLedger()

    def _read(self) -> UsageLedger:
        ledger = UsageLedger()
        try:
            with secure_open_owner_only_binary(self.path) as handle:
                data = handle.read()
        except OSError as error:
            # The owner-only opener reports a missing file as SecureFileError(ENOENT).
            if error.errno == errno.ENOENT:
                return ledger
            raise
        for raw in data.splitlines(keepends=True):
            # An unterminated tail is a torn append, not a record.
            if not raw.endswith(b"\n"):
                continue
            try:
                record = _record(json.loads(raw))
            except ValueError, UnicodeDecodeError:
                continue
            if record is None:
                continue
            ledger._records.append(record)
            if record.verdict == "recalled":
                ledger.recalled_count[record.ref] = ledger.recalled_count.get(record.ref, 0) + 1
                ledger.recalled_sessions.setdefault(record.ref, set()).add(record.source)
                _keep_latest(ledger.latest_recalled, record.ref, record.at)
                first = _moment(ledger.first_recalled_at) if ledger.first_recalled_at is not None else None
                moment = _moment(record.at)
                if first is None or (moment is not None and moment < first):
                    ledger.first_recalled_at = record.at
                continue
            first = _moment(ledger.first_at) if ledger.first_at is not None else None
            moment = _moment(record.at)
            if first is None or (moment is not None and moment < first):
                ledger.first_at = record.at
            if record.verdict == "used":
                ledger.used_count[record.ref] = ledger.used_count.get(record.ref, 0) + 1
                ledger.used_refs.add(record.ref)
                _keep_latest(ledger.latest_used, record.ref, record.at)
            elif record.verdict == "unused":
                ledger.unused_count[record.ref] = ledger.unused_count.get(record.ref, 0) + 1
            elif record.verdict == "conflict":
                _keep_latest(ledger.latest_conflict, record.ref, record.at)
        return ledger

    async def carry(self, dropped: Sequence[str], keep_ref: str, keep_version: str) -> None:
        """Carry feedback and recalls without replacing the original recall session identities."""
        ledger = await self.read()
        dropped_refs = set(dropped) - {keep_ref}
        records = tuple(
            UsageRecord(keep_ref, keep_version, record.verdict, record.at, record.source)
            for record in ledger._records
            if record.ref in dropped_refs and record.verdict in ("used", "unused", "recalled")
        )
        await self.record(records)


def usage_for(store: MemoryStore) -> UsageLog | None:
    """The ledger beside the store, when the backend has a file layout."""
    return UsageLog(store.root) if isinstance(store, FileMemoryStore) else None
