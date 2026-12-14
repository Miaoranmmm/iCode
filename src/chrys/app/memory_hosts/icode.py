# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.

"""Authorized snapshots of completed native iCode conversations."""

from __future__ import annotations

import asyncio
import json
import time
from pathlib import Path
from typing import TYPE_CHECKING

from chrys.app.memory_hosts.antigravity.history import (
    IDLE_SECONDS,
    Authorization,
    AuthorizationError,
    authorization_route,
    latest_authorization,
    load_authorizations,
    record_session,
    revoke_session,
)
from chrys.app.memory_hosts.history import HistoryError, object_value, read_content
from chrys.foundation.models.session_surface import SessionSurface
from chrys.foundation.util.lock import FileLock
from chrys.foundation.util.session_ids import session_short_id
from chrys.service.memory.extraction import ScanDiagnostic, ScanResult, SessionKey, SourceSession
from chrys.service.memory.project import bind_project
from chrys.service.memory.storage.store import MemoryOperationError
from chrys.service.session.memory_sources import ICODE_MEMORY_HOST, memory_root, source_dialogue
from chrys.service.state._session_files import SESSION_FILE_NAME, SESSION_RECOVERY_FILE_NAME, session_active_lock_path
from chrys.service.state.serializers import deserialize_state

if TYPE_CHECKING:
    from collections.abc import Sequence

    from chrys.foundation.config.settings import Settings
    from chrys.service.memory.storage.store import MemoryScope
    from chrys.service.session.memory_sources import PersistedMemoryTurn


def source_busy(path: Path, session_id: str, *, require_idle: bool) -> bool:
    """An active owner or a recovery sidecar makes the primary ineligible."""
    if (path.parent / SESSION_RECOVERY_FILE_NAME).exists():
        return True
    if require_idle and time.time() - path.stat().st_mtime < IDLE_SECONDS:
        return True
    lock = FileLock(session_active_lock_path(path.parent.parent, session_id), timeout=0.0)
    try:
        with lock:
            return False
    except TimeoutError:
        return True


def read_icode_source(authorization: Authorization, project: MemoryScope, *, require_idle: bool) -> SourceSession:
    session_id = authorization.conversation_id
    path = Path(authorization.transcript_path)
    if (
        not path.is_absolute()
        or path.name != SESSION_FILE_NAME
        or path.parent.name != session_short_id(session_id)
        or authorization.project_id != project.project_id
        or not authorization.items
    ):
        raise HistoryError("unauthorized")
    if source_busy(path, session_id, require_idle=require_idle):
        raise HistoryError("active_session")
    snapshot = read_content(path)
    try:
        envelope = object_value(json.loads(snapshot.payload))
        meta = object_value(envelope.get("meta")) if envelope is not None else None
        state = object_value(envelope.get("state")) if envelope is not None else None
        if (
            meta is None
            or state is None
            or meta.get("session_id") != session_id
            or meta.get("last_surface") != SessionSurface.TUI.value
            or meta.get("primary_cwd") != authorization.project_dir
        ):
            raise HistoryError("route_changed")
        decoded = deserialize_state(state)
    except HistoryError:
        raise
    except (ValueError, KeyError, TypeError, AttributeError, RecursionError) as error:
        raise HistoryError("invalid_session") from error
    originals = [message for block in decoded["compressed_msgs"] for message in block.messages]
    originals.extend(decoded["messages"])
    allowed = frozenset(authorization.items)
    messages = tuple(message for message in source_dialogue(session_id, originals) if message.item in allowed)
    if not any(message.kind == "user" for message in messages):
        raise HistoryError("no_user_messages")
    return SourceSession(SessionKey(ICODE_MEMORY_HOST, session_id), project, snapshot.revision, messages)


class ICodeHistoryReader:
    def __init__(self, authorizations: Sequence[Authorization]) -> None:
        self._authorizations = {SessionKey(ICODE_MEMORY_HOST, item.conversation_id): item for item in authorizations}

    def authorization(self, key: SessionKey) -> Authorization | None:
        return self._authorizations.get(key)

    def _scan(self, project: MemoryScope) -> ScanResult:
        sessions: list[SourceSession] = []
        diagnostics: list[ScanDiagnostic] = []
        for key, authorization in self._authorizations.items():
            try:
                sessions.append(read_icode_source(authorization, project, require_idle=True))
            except HistoryError as error:
                diagnostics.append(ScanDiagnostic(error.kind, session=key))
            except OSError:
                diagnostics.append(ScanDiagnostic("source_unavailable", session=key))
        return ScanResult(tuple(sessions), tuple(diagnostics))

    async def scan(self, project: MemoryScope) -> ScanResult:
        return await asyncio.to_thread(self._scan, project)

    def _revalidate(
        self, source: SourceSession, memory_root: Path, model_profile: str, require_idle: bool
    ) -> str | None:
        authorization = self.authorization(source.key)
        if authorization is None:
            return "unauthorized"
        reason = authorization_route(
            memory_root, authorization, project_id=source.project.project_id or "", model_profile=model_profile
        )
        if reason is not None:
            return reason
        try:
            current = read_icode_source(authorization, source.project, require_idle=require_idle)
        except HistoryError as error:
            return error.kind
        except OSError:
            return "source_unavailable"
        return "source_changed" if current.revision != source.revision else None

    async def revalidate(
        self, source: SourceSession, *, require_idle: bool, memory_root: Path, model_profile: str
    ) -> str | None:
        return await asyncio.to_thread(self._revalidate, source, memory_root, model_profile, require_idle)


def confirm_native_idle(authorizations: Sequence[Authorization]) -> None:
    """Reject dispatch or a write if an iCode session was reopened after scanning."""
    try:
        if any(
            source_busy(Path(item.transcript_path), item.conversation_id, require_idle=False) for item in authorizations
        ):
            raise AuthorizationError("transcript_changed")
    except OSError as error:
        raise AuthorizationError("transcript_changed") from error


def register_memory_turn(turn: PersistedMemoryTurn, settings: Settings) -> None:
    """Bind only the successfully persisted turn to the model and its workspace."""
    root = memory_root(settings.memory_root_dir)
    if not settings.memory_enabled or not settings.memory_maintain_enabled:
        previous = latest_authorization(root, turn.session_id, host=ICODE_MEMORY_HOST)
        if previous is not None:
            revoke_session(
                root, conversation_id=turn.session_id, project_id=previous.project_id, host=ICODE_MEMORY_HOST
            )
        return
    try:
        project = bind_project(turn.project_dir)
    except MemoryOperationError:
        return
    if project.project_id is None or not turn.profile.id:
        return
    from chrys.app.memory_hosts.executor_icode import model_route_fingerprint

    record_session(
        root,
        conversation_id=turn.session_id,
        project_id=project.project_id,
        project_dir=turn.project_dir,
        transcript_path=str(turn.session_dir / SESSION_FILE_NAME),
        model_profile=turn.profile.id,
        profile_id=turn.profile.id,
        profile_fingerprint=model_route_fingerprint(turn.profile),
        host=ICODE_MEMORY_HOST,
        items=turn.items,
    )


def schedule_maintenance(settings: Settings, project_dir: str, active_session_id: str) -> bool:
    """Try to launch maintenance and indicate whether a session still needs to settle."""
    if not settings.memory_enabled or not settings.memory_maintain_enabled:
        return False
    root = memory_root(settings.memory_root_dir)
    try:
        project = bind_project(project_dir)
    except MemoryOperationError:
        return False
    if project.project_id is None:
        return False
    from chrys.app.memory_hosts.maintain import maybe_start

    waiting = False
    decisions = load_authorizations(root, project_id=project.project_id, host=ICODE_MEMORY_HOST)
    for item in reversed(decisions):
        if item.conversation_id == active_session_id:
            continue
        try:
            ready = not source_busy(Path(item.transcript_path), item.conversation_id, require_idle=True)
        except OSError:
            continue
        if ready:
            maybe_start(
                root,
                project_dir=Path(project_dir),
                project_id=project.project_id,
                model_profile=item.profile,
                host=ICODE_MEMORY_HOST,
            )
            return False
        waiting = True
    return waiting
