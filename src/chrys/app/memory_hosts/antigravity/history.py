# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.

"""Antigravity root-session index and read-only history reader for memory extraction."""

from __future__ import annotations

import asyncio
import json
import time
from collections.abc import Mapping
from datetime import UTC, datetime
from pathlib import Path

from chrys.app.memory_hosts.antigravity.conversation import extract_session_messages
from chrys.app.memory_hosts.history import HistoryError, read_snapshot
from chrys.app.memory_hosts.runtime_files import ensure_private_directory
from chrys.foundation.platform.files import secure_open_owner_only_binary
from chrys.service.memory.extraction import ScanDiagnostic, ScanResult, SessionKey, SourceSession
from chrys.service.memory.storage.append_log import append_owner_only_jsonl
from chrys.service.memory.storage.store import MemoryScope

SESSIONS_INDEX_NAME = "sessions.jsonl"
IDLE_SECONDS = 60.0
_HOST = "antigravity"


def sessions_index_path(memory_root: Path) -> Path:
    return memory_root / "hosts" / _HOST / SESSIONS_INDEX_NAME


def record_session(
    memory_root: Path,
    *,
    conversation_id: str,
    project_id: str,
    project_dir: str,
    transcript_path: str,
) -> None:
    """Append one root-conversation project binding so background extraction can scan by project."""
    path = sessions_index_path(memory_root)
    ensure_private_directory(path.parent)
    row = {
        "conversation_id": conversation_id,
        "project_id": project_id,
        "project_dir": project_dir,
        "transcript_path": transcript_path,
        "recorded_at": datetime.now(UTC).isoformat().replace("+00:00", "Z"),
    }
    payload = (json.dumps(row, ensure_ascii=False) + "\n").encode("utf-8")
    append_owner_only_jsonl(path, payload)


def _read_index(index_path: Path, project_id: str | None) -> dict[str, Path]:
    """Latest transcript path per conversation_id for *project_id* (or all projects when None)."""
    if not index_path.is_file():
        return {}
    try:
        with secure_open_owner_only_binary(index_path) as handle:
            raw = handle.read()
    except OSError:
        return {}
    entries: dict[str, Path] = {}
    for line in raw.splitlines():
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except ValueError, UnicodeDecodeError:
            continue
        if not isinstance(row, dict):
            continue
        cid = row.get("conversation_id")
        pid = row.get("project_id")
        transcript = row.get("transcript_path")
        if not (isinstance(cid, str) and cid and isinstance(pid, str) and isinstance(transcript, str) and transcript):
            continue
        if project_id is not None and pid != project_id:
            continue
        entries[cid] = Path(transcript)
    return entries


def _is_active(path: Path, *, now: float | None = None) -> bool:
    try:
        mtime = path.stat().st_mtime
    except OSError:
        return False
    current = time.time() if now is None else now
    return 0 <= current - mtime < IDLE_SECONDS


class AntigravityHistoryReader:
    """Read Antigravity root transcripts recorded in the session index."""

    def __init__(
        self,
        source: Path,
        *,
        sessions: frozenset[str] = frozenset(),
        replay: bool = False,
    ) -> None:
        self._source = source
        self._sessions = sessions
        self._replay = replay
        self._paths: dict[SessionKey, Path] = {}

    @property
    def paths(self) -> Mapping[SessionKey, Path]:
        return self._paths

    def _index_file(self) -> Path:
        return self._source / SESSIONS_INDEX_NAME if self._source.is_dir() else self._source

    def _read_one(
        self,
        project: MemoryScope,
        conversation_id: str,
        path: Path,
        *,
        skip_active: bool,
    ) -> tuple[SourceSession | None, ScanDiagnostic | None]:
        key = SessionKey(_HOST, conversation_id)
        if skip_active and _is_active(path):
            return None, ScanDiagnostic("active_session", session=key)
        try:
            snapshot = read_snapshot(path)
        except HistoryError as error:
            return None, ScanDiagnostic(error.kind, session=key, details=error.details)
        messages, read_refs = extract_session_messages(snapshot.records, conversation_id)
        dialogue = tuple(message for message in messages if message.kind != "tool_result")
        if not any(message.kind == "user" for message in dialogue):
            return None, ScanDiagnostic("no_user_messages", session=key)
        self._paths[key] = path
        return SourceSession(key, project, snapshot.revision, dialogue, read_refs=read_refs), None

    def _scan_sync(self, project: MemoryScope) -> ScanResult:
        entries = _read_index(self._index_file(), project.project_id)
        sessions: list[SourceSession] = []
        diagnostics: list[ScanDiagnostic] = []
        for cid, path in sorted(entries.items()):
            if self._sessions and cid not in self._sessions:
                continue
            source, diagnostic = self._read_one(project, cid, path, skip_active=not self._replay)
            if diagnostic is not None:
                diagnostics.append(diagnostic)
            if source is not None:
                sessions.append(source)
        return ScanResult(tuple(sessions), tuple(diagnostics))

    async def scan(self, project: MemoryScope) -> ScanResult:
        return await asyncio.to_thread(self._scan_sync, project)

    def _read_files_sync(self, project: MemoryScope, paths: tuple[Path, ...]) -> ScanResult:
        sessions: list[SourceSession] = []
        diagnostics: list[ScanDiagnostic] = []
        for path in paths:
            cid = path.parents[2].name if len(path.parents) >= 3 else path.stem
            source, diagnostic = self._read_one(project, cid, path, skip_active=False)
            if diagnostic is not None:
                diagnostics.append(diagnostic)
            if source is not None:
                sessions.append(source)
        return ScanResult(tuple(sessions), tuple(diagnostics))

    async def read_files(self, project: MemoryScope, paths: tuple[Path, ...]) -> ScanResult:
        return await asyncio.to_thread(self._read_files_sync, project, paths)

    def _revalidate_sync(self, source: SourceSession, *, require_idle: bool) -> str | None:
        path = self._paths.get(source.key)
        if path is None:
            return "source_unavailable"
        if require_idle and _is_active(path):
            return "active_session"
        try:
            snapshot = read_snapshot(path)
        except HistoryError as error:
            return error.kind
        if snapshot.revision.sha256 != source.revision.sha256:
            return "source_changed"
        return None

    async def revalidate(self, source: SourceSession, *, require_idle: bool) -> str | None:
        return await asyncio.to_thread(self._revalidate_sync, source, require_idle=require_idle)
