# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.

"""Antigravity's versioned authorization index and read-only history reader.

One line is one decision about one root conversation. Only a record written
by a verified root ``SessionStart`` and bound to its model route authorizes background
maintenance, and it names the iCode model configuration the user chose for
that work. Reading keeps the latest decision per conversation:

* a legacy line without a model fingerprint cannot authorize extraction;
* a ``revoked`` line withdraws the conversation;
* a line whose model configuration, project or transcript is missing is
  ignored, so a later good line is not shadowed by a malformed one.

A maintainer that took a snapshot of an authorization re-reads the index
before sending to the model and again before committing: a revocation or a
route change (another project, transcript or model configuration) drops the
session instead of writing from words the user no longer authorized.

``mtime`` within :data:`IDLE_SECONDS` only decides whether a transcript is a
candidate; it never proves authorization or freshness.
"""

from __future__ import annotations

import asyncio
import json
import time
from collections.abc import Generator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

from chrys.app.memory_hosts.antigravity.conversation import extract_session_messages
from chrys.app.memory_hosts.history import HistoryError, read_snapshot
from chrys.app.memory_hosts.runtime_files import ensure_private_directory
from chrys.foundation.platform.files import atomic_write_owner_only_bytes, read_owner_verified_bounded
from chrys.foundation.util.lock import FileLock
from chrys.service.memory.extraction import ScanDiagnostic, ScanResult, SessionKey, SourceSession
from chrys.service.memory.storage.store import PROJECT_ID_RE, MemoryScope

SESSIONS_INDEX_NAME = "sessions.jsonl"
SESSIONS_LOCK_NAME = "sessions.lock"
AUTHORIZATION_SCHEMA = 3
MAX_INDEX_BYTES = 1024 * 1024
AUTHORIZATION_LOCK_TIMEOUT = 10.0
IDLE_SECONDS = 60.0
_HOST = "antigravity"


class AuthorizationError(ValueError):
    """A caller tried to record an authorization that cannot be trusted."""


@dataclass(frozen=True, slots=True)
class Authorization:
    """The user's explicit decision to let background maintenance read one root conversation.

    ``route`` names everything the decision is bound to. A later authorization
    with another route is a different decision and must not reuse this one's
    covered watermark. ``generation`` advances on every decision for the
    conversation, ``cursor`` is the last transcript position already covered
    when the authorization took effect, and ``profile_id`` is the canonical
    model profile the decision selected.
    """

    conversation_id: str
    project_id: str
    project_dir: str
    transcript_path: str
    model_profile: str
    authorized_at: float
    profile_id: str = ""
    generation: int = 0
    cursor: int = 0
    profile_fingerprint: str = ""
    host: str = _HOST
    items: tuple[str, ...] = ()

    @property
    def profile(self) -> str:
        return self.profile_id or self.model_profile

    @property
    def route(self) -> tuple[str, str, str, str, str]:
        return (self.project_id, self.project_dir, self.transcript_path, self.profile, self.profile_fingerprint)


def sessions_index_path(memory_root: Path, *, host: str = _HOST) -> Path:
    return memory_root / "hosts" / host / SESSIONS_INDEX_NAME


def sessions_lock_path(memory_root: Path, *, host: str = _HOST) -> Path:
    return memory_root / "hosts" / host / SESSIONS_LOCK_NAME


def _now_text() -> str:
    return datetime.now(UTC).isoformat().replace("+00:00", "Z")


def _index_lock(memory_root: Path, timeout: float = AUTHORIZATION_LOCK_TIMEOUT, *, host: str = _HOST) -> FileLock:
    from chrys.app.memory_hosts.runtime_files import private_file_lock

    path = sessions_lock_path(memory_root, host=host)
    ensure_private_directory(path.parent)
    return private_file_lock(path, timeout)


def _append(memory_root: Path, row: Mapping[str, object], *, host: str = _HOST) -> None:
    path = sessions_index_path(memory_root, host=host)
    ensure_private_directory(path.parent)
    latest = {
        str(item["conversation_id"]): item for item in _rows(path) if isinstance(item.get("conversation_id"), str)
    }
    latest[str(row["conversation_id"])] = dict(row)
    payload = b"".join(
        (json.dumps(item, ensure_ascii=False, sort_keys=True) + "\n").encode("utf-8") for item in latest.values()
    )
    if len(payload) > MAX_INDEX_BYTES:
        raise AuthorizationError("Session authorization index is full")
    atomic_write_owner_only_bytes(path, payload, create_parents=False)


def _next_generation(memory_root: Path, conversation_id: str, *, host: str = _HOST) -> int:
    generation = 0
    for row in _rows(sessions_index_path(memory_root, host=host)):
        if row.get("conversation_id") != conversation_id:
            continue
        value = row.get("generation")
        if isinstance(value, int) and not isinstance(value, bool) and value > generation:
            generation = value
    return generation + 1


def _require_text(name: str, value: object) -> str:
    if not isinstance(value, str) or not value:
        raise AuthorizationError(f"{name} must be non-empty text")
    return value


def record_session(
    memory_root: Path,
    *,
    conversation_id: str,
    project_id: str,
    project_dir: str,
    transcript_path: str,
    model_profile: str,
    profile_id: str,
    profile_fingerprint: str,
    cursor: int = 0,
    host: str = _HOST,
    items: tuple[str, ...] = (),
) -> None:
    """Append one root-conversation authorization for background maintenance.

    *profile_id* is the canonical model profile id; *cursor* is the last
    transcript position covered when the authorization takes effect, so a
    re-authorization never reads messages from before the decision.
    """
    conversation = _require_text("conversation_id", conversation_id)
    project = _require_text("project_id", project_id)
    if not PROJECT_ID_RE.fullmatch(project):
        raise AuthorizationError("project_id must be 16 lowercase hex digits")
    _require_text("transcript_path", transcript_path)
    profile = _require_text("model_profile", model_profile)
    canonical = _require_text("profile_id", profile_id)
    fingerprint = _require_text("profile_fingerprint", profile_fingerprint)
    if not isinstance(cursor, int) or isinstance(cursor, bool) or cursor < 0:
        raise AuthorizationError("cursor must be a nonnegative integer")
    with _index_lock(memory_root, host=host):
        generation = _next_generation(memory_root, conversation, host=host)
        if items:
            previous = latest_authorization(memory_root, conversation, host=host)
            if previous is not None and previous.route == (
                project,
                project_dir,
                transcript_path,
                canonical,
                fingerprint,
            ):
                items = tuple(dict.fromkeys((*previous.items, *items)))
        _append(
            memory_root,
            {
                "schema": AUTHORIZATION_SCHEMA,
                "kind": "authorization",
                "conversation_id": conversation,
                "project_id": project,
                "project_dir": project_dir,
                "transcript_path": transcript_path,
                "model_profile": profile,
                "profile_id": canonical,
                "profile_fingerprint": fingerprint,
                "generation": generation,
                "cursor": cursor,
                "authorized_at": _now_text(),
                **({"items": items} if items else {}),
            },
            host=host,
        )


def revoke_session(memory_root: Path, *, conversation_id: str, project_id: str, host: str = _HOST) -> None:
    """Withdraw a conversation's authorization; the latest decision wins."""
    conversation = _require_text("conversation_id", conversation_id)
    project = _require_text("project_id", project_id)
    with _index_lock(memory_root, host=host):
        generation = _next_generation(memory_root, conversation, host=host)
        _append(
            memory_root,
            {
                "schema": AUTHORIZATION_SCHEMA,
                "kind": "revocation",
                "conversation_id": conversation,
                "project_id": project,
                "generation": generation,
                "revoked": True,
                "revoked_at": _now_text(),
            },
            host=host,
        )


def _rows(index_path: Path) -> list[dict[str, object]]:
    """Bounded, line-by-line decoding: one damaged line never hides the others."""
    if not index_path.is_file():
        return []
    try:
        raw = read_owner_verified_bounded(index_path, max_bytes=MAX_INDEX_BYTES)
    except OSError, ValueError:
        return []
    rows: list[dict[str, object]] = []
    for line in raw.splitlines():
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except ValueError, UnicodeDecodeError:
            continue
        if isinstance(row, dict):
            rows.append(row)
    return rows


def _authorization(row: Mapping[str, object], *, host: str = _HOST) -> Authorization | None:
    """One usable authorization row, or ``None`` for anything this version cannot trust."""
    if row.get("schema") != AUTHORIZATION_SCHEMA or row.get("revoked") is True:
        return None
    kind = row.get("kind", "authorization")
    if kind != "authorization":
        return None
    values = {
        key: row.get(key)
        for key in (
            "conversation_id",
            "project_id",
            "project_dir",
            "transcript_path",
            "model_profile",
            "profile_id",
            "generation",
            "cursor",
        )
    }
    conversation = values["conversation_id"]
    project = values["project_id"]
    directory = values["project_dir"]
    transcript = values["transcript_path"]
    profile = values["model_profile"]
    canonical = values["profile_id"]
    fingerprint = row.get("profile_fingerprint", "")
    generation = values["generation"]
    cursor = values["cursor"]
    if not (
        isinstance(conversation, str)
        and conversation
        and isinstance(project, str)
        and PROJECT_ID_RE.fullmatch(project)
        and isinstance(directory, str)
        and directory
        and isinstance(transcript, str)
        and transcript
        and isinstance(profile, str)
        and profile
        and isinstance(canonical, str)
        and canonical
        and isinstance(fingerprint, str)
        and isinstance(generation, int)
        and not isinstance(generation, bool)
        and generation >= 1
        and isinstance(cursor, int)
        and not isinstance(cursor, bool)
        and cursor >= 0
    ):
        return None
    raw_at = row.get("authorized_at")
    items = row.get("items", [])
    if not isinstance(items, list) or any(not isinstance(item, str) or not item for item in items):
        return None
    try:
        moment = datetime.fromisoformat(str(raw_at))
        authorized_at = moment.timestamp()
    except TypeError, ValueError:
        authorized_at = 0.0
    return Authorization(
        conversation,
        project,
        directory,
        transcript,
        profile,
        authorized_at,
        canonical,
        generation,
        cursor,
        fingerprint,
        host,
        tuple(items),
    )


def load_authorizations(
    memory_root: Path, *, project_id: str | None = None, host: str = _HOST
) -> tuple[Authorization, ...]:
    """The latest usable authorization per conversation, oldest decision first.

    A revocation or a legacy line ends the conversation's eligibility; a
    malformed later line is skipped and the previous good decision stays, so a
    damaged append cannot silently widen or narrow access.
    """
    latest: dict[str, Authorization | None] = {}
    order: list[str] = []
    for row in _rows(sessions_index_path(memory_root, host=host)):
        conversation = row.get("conversation_id")
        if not isinstance(conversation, str) or not conversation:
            continue
        if conversation not in latest:
            order.append(conversation)
            latest[conversation] = None
        if row.get("revoked") is True:
            latest[conversation] = None
            continue
        if row.get("schema") != AUTHORIZATION_SCHEMA:
            # A legacy or unknown row is not a decision this version can read;
            # skipping it keeps an earlier good decision instead of shadowing it.
            continue
        parsed = _authorization(row, host=host)
        if parsed is not None:
            latest[conversation] = parsed
    result = [authorization for conversation in order if (authorization := latest[conversation]) is not None]
    if project_id is not None:
        result = [authorization for authorization in result if authorization.project_id == project_id]
    return tuple(sorted(result, key=lambda item: (item.authorized_at, item.conversation_id)))


def latest_authorization(memory_root: Path, conversation_id: str, *, host: str = _HOST) -> Authorization | None:
    return next(
        (
            authorization
            for authorization in load_authorizations(memory_root, host=host)
            if authorization.conversation_id == conversation_id
        ),
        None,
    )


def authorization_route(
    memory_root: Path,
    authorization: Authorization,
    *,
    project_id: str,
    model_profile: str,
) -> str | None:
    """Why this authorization can no longer stand, or ``None`` while it still does."""
    latest = latest_authorization(memory_root, authorization.conversation_id, host=authorization.host)
    if latest is None:
        return "authorization_revoked"
    if latest.project_id != project_id:
        return "route_changed"
    if latest.route != authorization.route:
        return "route_changed"
    if latest.generation != authorization.generation:
        return "route_changed"
    if latest.cursor != authorization.cursor:
        return "route_changed"
    if latest.profile != model_profile:
        return "profile_changed"
    return None


@contextmanager
def authorization_commit(
    memory_root: Path,
    authorizations: Sequence[Authorization],
) -> Generator[None]:
    """Hold the index lock and prove every snapshot is still the latest decision.

    A revocation or re-authorization appends under the same lock, so a commit
    performed inside this block cannot race words the user withdrew. Raises
    :class:`AuthorizationError` when any conversation's decision changed.
    """
    host = authorizations[0].host if authorizations else _HOST
    with _index_lock(memory_root, host=host):
        latest = {item.conversation_id: item for item in load_authorizations(memory_root, host=host)}
        for item in authorizations:
            if latest.get(item.conversation_id) != item:
                raise AuthorizationError("authorization_changed")
        yield


def _is_active(path: Path, *, now: float | None = None) -> bool:
    try:
        mtime = path.stat().st_mtime
    except OSError:
        return False
    current = time.time() if now is None else now
    return 0 <= current - mtime < IDLE_SECONDS


class AntigravityHistoryReader:
    """Read the transcripts named by a snapshot of authorized sessions."""

    def __init__(
        self,
        authorizations: Sequence[Authorization],
        *,
        replay: bool = False,
    ) -> None:
        self._authorizations = {SessionKey(_HOST, item.conversation_id): item for item in authorizations}
        self._replay = replay
        self._paths: dict[SessionKey, Path] = {}

    @property
    def paths(self) -> Mapping[SessionKey, Path]:
        return self._paths

    def authorization(self, key: SessionKey) -> Authorization | None:
        return self._authorizations.get(key)

    def _read_one(
        self,
        project: MemoryScope,
        authorization: Authorization,
        *,
        skip_active: bool,
    ) -> tuple[SourceSession | None, ScanDiagnostic | None]:
        key = SessionKey(_HOST, authorization.conversation_id)
        if authorization.project_id != project.project_id:
            return None, ScanDiagnostic("wrong_project", session=key)
        path = Path(authorization.transcript_path)
        if skip_active and _is_active(path):
            return None, ScanDiagnostic("active_session", session=key)
        try:
            snapshot = read_snapshot(path)
        except HistoryError as error:
            return None, ScanDiagnostic(error.kind, session=key, details=error.details)
        messages, read_refs = extract_session_messages(snapshot.records, authorization.conversation_id)
        dialogue = tuple(
            message for message in messages if message.kind != "tool_result" and message.position > authorization.cursor
        )
        if not any(message.kind == "user" for message in dialogue):
            return None, ScanDiagnostic("no_user_messages", session=key)
        self._paths[key] = path
        return SourceSession(key, project, snapshot.revision, dialogue, read_refs=read_refs), None

    def _scan_sync(self, project: MemoryScope) -> ScanResult:
        sessions: list[SourceSession] = []
        diagnostics: list[ScanDiagnostic] = []
        for _key, authorization in sorted(self._authorizations.items(), key=lambda item: item[0].session):
            source, diagnostic = self._read_one(project, authorization, skip_active=not self._replay)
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
        by_path = {
            Path(authorization.transcript_path): authorization for authorization in self._authorizations.values()
        }
        for path in paths:
            authorization = by_path.get(path)
            if authorization is None:
                key = SessionKey(_HOST, path.stem)
                diagnostics.append(ScanDiagnostic("unauthorized", session=key))
                continue
            source, diagnostic = self._read_one(project, authorization, skip_active=False)
            if diagnostic is not None:
                diagnostics.append(diagnostic)
            if source is not None:
                sessions.append(source)
        return ScanResult(tuple(sessions), tuple(diagnostics))

    async def read_files(self, project: MemoryScope, paths: tuple[Path, ...]) -> ScanResult:
        return await asyncio.to_thread(self._read_files_sync, project, paths)

    def _revalidate_sync(
        self,
        source: SourceSession,
        *,
        require_idle: bool,
        memory_root: Path | None,
        model_profile: str | None,
    ) -> str | None:
        authorization = self._authorizations.get(source.key)
        if authorization is None:
            return "unauthorized"
        path = self._paths.get(source.key)
        if path is None:
            return "source_unavailable"
        if require_idle and _is_active(path):
            return "active_session"
        if memory_root is not None and model_profile is not None:
            reason = authorization_route(
                memory_root,
                authorization,
                project_id=source.project.project_id or "",
                model_profile=model_profile,
            )
            if reason is not None:
                return reason
        try:
            snapshot = read_snapshot(path)
        except HistoryError as error:
            return error.kind
        if snapshot.revision.sha256 != source.revision.sha256:
            return "source_changed"
        return None

    async def revalidate(
        self,
        source: SourceSession,
        *,
        require_idle: bool,
        memory_root: Path | None = None,
        model_profile: str | None = None,
    ) -> str | None:
        return await asyncio.to_thread(
            self._revalidate_sync,
            source,
            require_idle=require_idle,
            memory_root=memory_root,
            model_profile=model_profile,
        )
