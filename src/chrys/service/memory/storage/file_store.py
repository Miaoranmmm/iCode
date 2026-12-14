# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.

"""The file backend: one Markdown file per entry under the user's config directory.

Layout::

    <root>/global/<id>.md
    <root>/projects/<project id>/<id>.md
    <root>/global/deleted.json                 # retired ids and source keys
    <root>/global/.trash/                      # automatic deletion copies, 30-day TTL
    <root>/projects/<project id>/project.json  # where the project was, for display

Each scope directory has a ``.lock`` that every writer holds for the whole
check-and-write. A read takes no lock: it lists the directory, then reads the
registry, so a retirement committed in between is never served and a file
removed in between is simply absent. A writer retries removing the files of
ids a committed retirement left behind. A version is the first 16 hex digits of
the file's SHA-256, so a hand edit changes it. A file that does not parse is
quarantined: listed with its reason and deletable, never repaired, overwritten
or shown as an entry. Every file is read through the bounded owner-verified
reader before it is parsed, so a planted huge or linked file cannot exhaust
memory.
"""

from __future__ import annotations

import asyncio
import contextlib
import hashlib
import json
import logging
import secrets
import stat
import unicodedata
from collections.abc import Callable, Iterable, Sequence
from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Final

import yaml

from chrys.foundation.platform.files import (
    atomic_write_owner_only_bytes,
    read_owner_verified_bounded,
)
from chrys.foundation.util.lock import FileLock
from chrys.service.memory.render import render_entry_with_completeness
from chrys.service.memory.storage.deleted import (
    LOCK_TIMEOUT_SECONDS,
    DeletedRegistry,
    DeletedSource,
    backup_to_trash,
    is_hidden,
    is_retired,
    prune_trash,
    read_registry,
    scope_locks,
    source_is_retired,
    source_key,
    validate_registry,
    with_retired,
    write_registry,
)
from chrys.service.memory.storage.layout import scope_directory
from chrys.service.memory.storage.store import (
    ENTRY_ID_RE,
    MAX_ENTRIES_PER_SCOPE,
    MAX_ENTRY_BYTES,
    MAX_SEARCH_TERMS,
    PROJECT_ID_RE,
    SCHEMA_VERSION,
    SCOPE_NAMES,
    SEARCH_PAGE_SIZE,
    WRITERS,
    CatalogItem,
    CreateResult,
    MemoryEntry,
    MemoryEntryDraft,
    MemoryInputRejected,
    MemoryOperationError,
    MemoryScope,
    MergeResult,
    ProjectInfo,
    ScopeName,
    StoredMemory,
    UnreadableMemory,
    UserQuote,
    draft_problems,
    format_ref,
    is_zoned_timestamp,
    parse_ref,
    payload_key,
    utc_text,
    validate_draft,
    with_retained_sources,
)

logger = logging.getLogger(__name__)

_ENTRY_SUFFIX: Final = ".md"
_PROJECT_FILE: Final = "project.json"
_FIELDS: Final = (
    "schema",
    "id",
    "scope",
    "pinned",
    "title",
    "applies_when",
    "created",
    "updated",
    "written_by",
    "sources",
)


class _Unreadable(Exception):
    """Why one file is quarantined; the text is shown to the user as is."""


class FileMemoryStore:
    """``MemoryStore`` over Markdown files under *root* (normally ``<config dir>/memory``)."""

    def __init__(self, root: Path, *, before_commit: Callable[[], None] | None = None) -> None:
        self._root = root
        self._before_commit = before_commit

    def _confirm_commit(self) -> None:
        if self._before_commit is not None:
            self._before_commit()

    @property
    def root(self) -> Path:
        return self._root

    # -- reads ---------------------------------------------------------------

    async def list_entries(self, scope: MemoryScope) -> list[StoredMemory]:
        valid, _ = await _run(lambda: _scan(self._scope_dir(scope), scope.scope))
        return _newest_first(valid)

    async def get(self, scope: MemoryScope, ref: str) -> StoredMemory:
        name = _ref_name(scope, ref)
        directory = self._scope_dir(scope)

        def read() -> StoredMemory:
            registry = read_registry(directory, strict=True)
            if is_retired(registry, name) or is_hidden(registry, name):
                raise MemoryInputRejected("memory_not_found", f"No memory entry {ref}.")
            return _read_stored(directory / f"{name}{_ENTRY_SUFFIX}", scope.scope, ref)

        return await _run(read)

    async def search(
        self, scopes: Sequence[MemoryScope], query: str, cursor: str | None = None
    ) -> tuple[list[StoredMemory], str | None]:
        offset = _cursor_offset(cursor)

        def scan_all() -> list[StoredMemory]:
            found: list[StoredMemory] = []
            for each in scopes:
                valid, _ = _scan(self._scope_dir(each), each.scope)
                if len(valid) > MAX_ENTRIES_PER_SCOPE:
                    raise MemoryOperationError(
                        "memory_full",
                        f"The {each.scope} memory holds more than {MAX_ENTRIES_PER_SCOPE} entries, "
                        "too many to search; delete some first.",
                    )
                found.extend(valid)
            return found

        ranked = _rank(await _run(scan_all), query)
        page = ranked[offset : offset + SEARCH_PAGE_SIZE]
        following = offset + SEARCH_PAGE_SIZE
        return page, (str(following) if following < len(ranked) else None)

    async def catalog(self, scope: MemoryScope) -> list[CatalogItem]:
        return [
            CatalogItem(
                ref=stored.entry.ref,
                title=stored.entry.title,
                updated=stored.entry.updated,
                created=stored.entry.created,
                pinned=stored.entry.pinned,
                applies_when=stored.entry.applies_when,
                body=stored.entry.body,
            )
            for stored in await self.list_entries(scope)
        ]

    async def unreadable(self, scope: MemoryScope) -> list[UnreadableMemory]:
        _, invalid = await _run(lambda: _scan(self._scope_dir(scope), scope.scope))
        return sorted(invalid, key=lambda item: item.ref)

    async def location(self, scope: MemoryScope) -> str | None:
        return str(self._scope_dir(scope))

    async def list_projects(self) -> list[ProjectInfo]:
        return await _run(self._list_projects)

    # -- writes --------------------------------------------------------------

    async def create(self, scope: MemoryScope, draft: MemoryEntryDraft) -> CreateResult:
        validate_draft(draft, scope=scope.scope)
        result = await self.create_guarded(scope, draft)
        if result is None:
            raise MemoryOperationError(
                "memory_store_unavailable", "These words were deleted from this scope; nothing was saved."
            )
        return result

    async def create_guarded(
        self,
        scope: MemoryScope,
        draft: MemoryEntryDraft,
        other_scopes: Sequence[MemoryScope] = (),
        *,
        host: str = "",
    ) -> CreateResult | None:
        return await _run(lambda: self.create_guarded_sync(scope, draft, tuple(other_scopes), host=host))

    def create_guarded_sync(
        self,
        scope: MemoryScope,
        draft: MemoryEntryDraft,
        other_scopes: Sequence[MemoryScope] = (),
        *,
        host: str = "",
    ) -> CreateResult | None:
        """``create_guarded`` in the calling thread, for a transaction that must not span an ``await``."""
        validate_draft(draft, scope=scope.scope)
        return self._create(scope, draft, tuple(other_scopes), host)

    async def update(self, scope: MemoryScope, ref: str, version: str, draft: MemoryEntryDraft) -> str:
        name = _ref_name(scope, ref)
        validate_draft(draft, scope=scope.scope)
        return await _run(lambda: self._update(scope, name, ref, version, draft))

    async def update_guarded(
        self,
        scope: MemoryScope,
        ref: str,
        version: str,
        draft: MemoryEntryDraft,
        other_scopes: Sequence[MemoryScope] = (),
        *,
        host: str = "",
    ) -> str | None:
        """Update under the same fixed two-scope lock order as ``create_guarded``.

        ``None`` means one of the draft's source keys is retired in either
        scope; the entry is left exactly as it was.
        """
        return await _run(lambda: self.update_guarded_sync(scope, ref, version, draft, tuple(other_scopes), host=host))

    def update_guarded_sync(
        self,
        scope: MemoryScope,
        ref: str,
        version: str,
        draft: MemoryEntryDraft,
        other_scopes: Sequence[MemoryScope] = (),
        *,
        host: str = "",
    ) -> str | None:
        """``update_guarded`` in the calling thread, for a transaction that must not span an ``await``."""
        name = _ref_name(scope, ref)
        validate_draft(draft, scope=scope.scope)
        return self._update_guarded(scope, name, ref, version, draft, tuple(other_scopes), host)

    async def delete(
        self, scope: MemoryScope, ref: str, version: str, *, keep_copy: bool = False, host: str = ""
    ) -> StoredMemory:
        name = _ref_name(scope, ref)
        return await _run(lambda: self._delete(scope, name, ref, version, keep_copy, host))

    async def delete_duplicate(self, scope: MemoryScope, ref: str, version: str, *, host: str = "") -> StoredMemory:
        """Retire a duplicate only while an equivalent sibling still exists under the same lock."""
        name = _ref_name(scope, ref)
        return await _run(lambda: self._delete_duplicate(scope, name, ref, version, host))

    async def merge(
        self,
        scope: MemoryScope,
        keep_ref: str,
        keep_version: str,
        others: tuple[tuple[str, str], ...],
        keep_draft: MemoryEntryDraft,
    ) -> MergeResult:
        keep_name = _ref_name(scope, keep_ref)
        names = [(keep_name, keep_ref, keep_version)]
        names.extend((_ref_name(scope, ref), ref, version) for ref, version in others)
        if not others or len({name for name, *_ in names}) != len(names):
            raise MemoryInputRejected("memory_invalid_input", "A consolidation needs distinct other entries.")
        validate_draft(keep_draft, scope=scope.scope)
        return await _run(lambda: self._merge(scope, names, keep_draft))

    async def unpin_conflict(self, targets: Sequence[tuple[MemoryScope, str, str]]) -> int:
        """Validate all participants under their scope locks before changing a pin."""
        return await _run(lambda: self._unpin_conflict(targets))

    def _unpin_conflict(self, targets: Sequence[tuple[MemoryScope, str, str]]) -> int:
        with scope_locks(self._root, tuple(scope for scope, _, _ in targets)):
            updates = []
            for scope, ref, version in targets:
                directory = self._scope_dir(scope)
                name = _ref_name(scope, ref)
                registry = _strict_registry(directory)
                if is_retired(registry, name) or is_hidden(registry, name):
                    raise MemoryInputRejected("memory_not_found", f"No memory entry {ref}.")
                path = directory / f"{name}{_ENTRY_SUFFIX}"
                current = _read_stored(path, scope.scope, ref)
                _check_version(ref, current.version, version)
                if scope.scope == "project" and current.entry.pinned:
                    updates.append((path, _encode(replace(current.entry, pinned=False, updated=_now()))))
            self._confirm_commit()
            for path, data in updates:
                atomic_write_owner_only_bytes(path, data, create_parents=False)
            return len(updates)

    async def retire(self, scope: MemoryScope, ids: Sequence[str], sources: Sequence[DeletedSource] = ()) -> None:
        """Register retirements without touching files; the migration uses this for withdrawn entries."""
        await _run(lambda: self._retire(scope, tuple(ids), tuple(sources)))

    async def sweep_retired(self, scope: MemoryScope) -> None:
        """Retry removing files a committed retirement left behind, under the scope lock.

        Maintenance calls this before it reads the store: a file whose id is
        already retired is invisible to readers but still occupies the scope.
        """
        await _run(lambda: self._sweep_scope(scope))

    # -- transactions (run in a worker thread, under the scope's lock) ------

    def _create(
        self,
        scope: MemoryScope,
        draft: MemoryEntryDraft,
        other_scopes: tuple[MemoryScope, ...],
        host: str,
    ) -> CreateResult | None:
        directory = self._scope_dir(scope)
        with scope_locks(self._root, (scope, *other_scopes)):
            registries = [_strict_registry(self._scope_dir(each)) for each in (scope, *other_scopes)]
            _sweep_retired(directory, registries[0])
            sources = [
                source_key(source.text, host=source.host or host, session=source.session, item=source.item)
                for source in draft.sources
            ]
            if any(source_is_retired(registry, source) for registry in registries for source in sources):
                return None
            valid, _ = _scan(directory, scope.scope)
            key = payload_key(scope.scope, draft)
            for stored in valid:
                if payload_key(scope.scope, stored.entry.draft()) == key:
                    return CreateResult(ref=stored.entry.ref, version=stored.version, created=False)
            if len(valid) >= MAX_ENTRIES_PER_SCOPE:
                raise MemoryOperationError(
                    "memory_full",
                    f"The {scope.scope} memory is full ({MAX_ENTRIES_PER_SCOPE} entries); delete some first.",
                )
            registry = registries[0]
            entry_id = _unused_id(directory, registry)
            now = _now()
            entry = MemoryEntry(id=entry_id, scope=scope.scope, created=now, updated=now, **_draft_fields(draft))
            data = _encode(entry)
            self._confirm_commit()
            atomic_write_owner_only_bytes(directory / f"{entry_id}{_ENTRY_SUFFIX}", data)
            self._describe_project(scope, directory)
            return CreateResult(ref=entry.ref, version=_version(data), created=True)

    def _update(self, scope: MemoryScope, name: str, ref: str, version: str, draft: MemoryEntryDraft) -> str:
        directory = self._scope_dir(scope)
        path = directory / f"{name}{_ENTRY_SUFFIX}"
        _require_directory(directory, ref)
        with FileLock(directory / ".lock", timeout=LOCK_TIMEOUT_SECONDS):
            registry = _strict_registry(directory)
            _sweep_retired(directory, registry)
            if is_retired(registry, name) or is_hidden(registry, name):
                raise MemoryInputRejected("memory_not_found", f"No memory entry {ref}.")
            current = _read_stored(path, scope.scope, ref)
            _check_version(ref, current.version, version)
            sources = with_retained_sources(current.entry.sources, draft.sources)
            entry = replace(current.entry, updated=_now(), **_draft_fields(replace(draft, sources=sources)))
            data = _encode(entry)
            self._confirm_commit()
            atomic_write_owner_only_bytes(path, data, create_parents=False)
            self._describe_project(scope, directory)
            return _version(data)

    def _update_guarded(
        self,
        scope: MemoryScope,
        name: str,
        ref: str,
        version: str,
        draft: MemoryEntryDraft,
        other_scopes: tuple[MemoryScope, ...],
        host: str,
    ) -> str | None:
        directory = self._scope_dir(scope)
        path = directory / f"{name}{_ENTRY_SUFFIX}"
        with scope_locks(self._root, (scope, *other_scopes)):
            registries = [_strict_registry(self._scope_dir(each)) for each in (scope, *other_scopes)]
            _sweep_retired(directory, registries[0])
            registry = registries[0]
            if is_retired(registry, name) or is_hidden(registry, name):
                raise MemoryInputRejected("memory_not_found", f"No memory entry {ref}.")
            current = _read_stored(path, scope.scope, ref)
            _check_version(ref, current.version, version)
            sources = [
                source_key(source.text, host=source.host or host, session=source.session, item=source.item)
                for source in draft.sources
                if source not in current.entry.sources
            ]
            if any(source_is_retired(registry, source) for registry in registries for source in sources):
                return None
            retained = with_retained_sources(current.entry.sources, draft.sources)
            entry = replace(current.entry, updated=_now(), **_draft_fields(replace(draft, sources=retained)))
            data = _encode(entry)
            self._confirm_commit()
            atomic_write_owner_only_bytes(path, data, create_parents=False)
            self._describe_project(scope, directory)
            return _version(data)

    def _delete(
        self, scope: MemoryScope, name: str, ref: str, version: str, keep_copy: bool, host: str
    ) -> StoredMemory:
        directory = self._scope_dir(scope)
        path = directory / f"{name}{_ENTRY_SUFFIX}"
        _require_directory(directory, ref)
        with FileLock(directory / ".lock", timeout=LOCK_TIMEOUT_SECONDS):
            registry = _strict_registry(directory)
            if is_retired(registry, name) or is_hidden(registry, name):
                raise MemoryInputRejected("memory_not_found", f"No memory entry {ref}.")
            # A quarantined file is deleted the same way; only its bytes are needed.
            data = _read_bytes(path, ref)
            _check_version(ref, _version(data), version)
            stored = _stored_or_none(data, path, scope.scope, ref)
            sources = (
                []
                if stored is None
                else [
                    source_key(source.text, host=source.host or host, session=source.session, item=source.item)
                    for source in stored.entry.sources
                ]
            )
            updated_registry = with_retired(registry, (name,), sources)
            validate_registry(updated_registry)
            self._confirm_commit()
            if keep_copy:
                backup_to_trash(directory, name, data)
            # The registry replacement is the commit point; file cleanup follows it.
            self._confirm_commit()
            write_registry(directory, updated_registry)
            try:
                _unlink(path)
            except OSError:
                # The entry is already retired; a later write retries the cleanup.
                logger.warning("A deleted memory file could not be removed; a later write retries it.", exc_info=True)
            if keep_copy:
                prune_trash(directory)
            return (
                stored
                if stored is not None
                else StoredMemory(
                    entry=MemoryEntry(
                        id=name,
                        scope=scope.scope,
                        pinned=False,
                        title=ref,
                        created="",
                        updated="",
                        written_by="user",
                        body="",
                    ),
                    version=_version(data),
                )
            )

    def _delete_duplicate(self, scope: MemoryScope, name: str, ref: str, version: str, host: str) -> StoredMemory:
        """Re-prove the equivalent sibling inside the same lock as the deletion."""
        directory = self._scope_dir(scope)
        path = directory / f"{name}{_ENTRY_SUFFIX}"
        _require_directory(directory, ref)
        with FileLock(directory / ".lock", timeout=LOCK_TIMEOUT_SECONDS):
            registry = _strict_registry(directory)
            if is_retired(registry, name) or is_hidden(registry, name):
                raise MemoryInputRejected("memory_not_found", f"No memory entry {ref}.")
            data = _read_bytes(path, ref)
            _check_version(ref, _version(data), version)
            current = _stored_or_none(data, path, scope.scope, ref)
            if current is None:
                raise MemoryOperationError("memory_entry_invalid", f"{ref} cannot be read: it is not a memory entry.")
            valid, _ = _scan(directory, scope.scope)
            if not any(
                stored.entry.ref != ref
                and stored.entry.title == current.entry.title
                and stored.entry.body == current.entry.body
                and stored.entry.applies_when == current.entry.applies_when
                for stored in valid
            ):
                raise MemoryInputRejected(
                    "memory_invalid_input", "A duplicate deletion needs an equivalent sibling in this scope."
                )
            sources = [
                source_key(source.text, host=source.host or host, session=source.session, item=source.item)
                for source in current.entry.sources
            ]
            updated_registry = with_retired(registry, (name,), sources)
            validate_registry(updated_registry)
            self._confirm_commit()
            backup_to_trash(directory, name, data)
            self._confirm_commit()
            write_registry(directory, updated_registry)
            try:
                _unlink(path)
            except OSError:
                logger.warning("A deleted memory file could not be removed; a later write retries it.", exc_info=True)
            prune_trash(directory)
            return current

    def _merge(
        self, scope: MemoryScope, targets: list[tuple[str, str, str]], keep_draft: MemoryEntryDraft
    ) -> MergeResult:
        keep_name, keep_ref, keep_version = targets[0]
        directory = self._scope_dir(scope)
        _require_directory(directory, keep_ref)
        with FileLock(directory / ".lock", timeout=LOCK_TIMEOUT_SECONDS):
            registry = _strict_registry(directory)
            kept_path = directory / f"{keep_name}{_ENTRY_SUFFIX}"
            if is_retired(registry, keep_name) or is_hidden(registry, keep_name):
                raise MemoryInputRejected("memory_not_found", f"No memory entry {keep_ref}.")
            kept = _read_stored(kept_path, scope.scope, keep_ref)
            _check_version(keep_ref, kept.version, keep_version)
            dropped: list[tuple[str, str, Path, StoredMemory]] = []
            # The union comes from the stored entries, never only from the request.
            sources: list[UserQuote] = list(kept.entry.sources)
            for name, ref, version in targets[1:]:
                path = directory / f"{name}{_ENTRY_SUFFIX}"
                if is_retired(registry, name) or is_hidden(registry, name):
                    raise MemoryInputRejected("memory_not_found", f"No memory entry {ref}.")
                other = _read_stored(path, scope.scope, ref)
                _check_version(ref, other.version, version)
                dropped.append((ref, name, path, other))
                sources.extend(quote for quote in other.entry.sources if quote not in sources)
            sources = list(with_retained_sources(tuple(sources), keep_draft.sources))
            new_id = _unused_id(directory, registry)
            entry = MemoryEntry(
                id=new_id,
                scope=scope.scope,
                pinned=keep_draft.pinned,
                title=keep_draft.title,
                created=kept.entry.created,
                updated=_now(),
                written_by=keep_draft.written_by,
                body=keep_draft.body,
                applies_when=keep_draft.applies_when,
                sources=tuple(sources),
            )
            data = _encode(entry)
            _verify_encoded(entry, data)
            staged = replace(registry, hidden=registry.hidden | {new_id})
            published = with_retired(registry, tuple(name for name, _, _ in targets), ())
            validate_registry(staged)
            validate_registry(published)
            self._confirm_commit()
            write_registry(directory, staged)
            atomic_write_owner_only_bytes(directory / f"{new_id}{_ENTRY_SUFFIX}", data, create_parents=False)
            backup_to_trash(directory, keep_name, _read_bounded(kept_path))
            for _, name, path, _ in dropped:
                backup_to_trash(directory, name, _read_bounded(path))
            write_registry(directory, published)
            deleted: list[str] = []
            remaining: list[str] = []
            for ref, path in [(keep_ref, kept_path), *((ref, path) for ref, _, path, _ in dropped)]:
                try:
                    _unlink(path)
                except OSError:
                    remaining.append(ref)
                else:
                    if ref != keep_ref:
                        deleted.append(ref)
            prune_trash(directory)
            return MergeResult(entry.ref, _version(data), tuple(deleted), tuple(remaining))

    def _retire(self, scope: MemoryScope, ids: tuple[str, ...], sources: tuple[DeletedSource, ...]) -> None:
        directory = self._scope_dir(scope)
        directory.mkdir(parents=True, exist_ok=True, mode=0o700)
        with FileLock(directory / ".lock", timeout=LOCK_TIMEOUT_SECONDS):
            registry = _strict_registry(directory)
            updated_registry = with_retired(registry, ids, sources)
            validate_registry(updated_registry)
            write_registry(directory, updated_registry)
            _sweep_retired(directory, updated_registry)

    def _sweep_scope(self, scope: MemoryScope) -> None:
        directory = self._scope_dir(scope)
        directory.mkdir(parents=True, exist_ok=True, mode=0o700)
        with FileLock(directory / ".lock", timeout=LOCK_TIMEOUT_SECONDS):
            _sweep_retired(directory, _strict_registry(directory))

    def _describe_project(self, scope: MemoryScope, directory: Path) -> None:
        """Record where the project lives the first time it gets an entry; an existing record is kept."""
        if scope.scope != "project" or scope.root is None:
            return
        target = directory / _PROJECT_FILE
        if target.exists():
            return
        record = {"root": scope.root, "anchor": scope.anchor}
        try:
            atomic_write_owner_only_bytes(target, (json.dumps(record, indent=2) + "\n").encode())
        except OSError:
            # The record only labels the project in listings; the entry just written stands without it.
            logger.warning("Could not record the memory project's location", exc_info=True)

    # -- layout --------------------------------------------------------------

    def _scope_dir(self, scope: MemoryScope) -> Path:
        return scope_directory(self._root, scope)

    def _list_projects(self) -> list[ProjectInfo]:
        projects_dir = self._root / "projects"
        if not projects_dir.is_dir():
            return []
        return [
            ProjectInfo(project_id=child.name, root=_project_root(child / _PROJECT_FILE))
            for child in sorted(projects_dir.iterdir())
            if child.is_dir() and PROJECT_ID_RE.fullmatch(child.name)
        ]


# ---------------------------------------------------------------------------
# Thread hop and error mapping
# ---------------------------------------------------------------------------


async def _run[T](work: Callable[[], T]) -> T:
    """Run a file transaction off the event loop; low-level failures become ``memory_store_unavailable``."""
    try:
        return await asyncio.to_thread(work)
    except MemoryOperationError:
        raise
    except TimeoutError as exc:  # before OSError: it is one
        raise MemoryOperationError(
            "memory_store_busy", "Another process is writing to the memory store; try again."
        ) from exc
    except OSError as exc:
        raise MemoryOperationError(
            "memory_store_unavailable", "The memory store could not be read or written."
        ) from exc


# ---------------------------------------------------------------------------
# Scanning and reading
# ---------------------------------------------------------------------------


def _scan(directory: Path, scope: ScopeName) -> tuple[list[StoredMemory], list[UnreadableMemory]]:
    for _ in range(8):
        before = read_registry(directory, strict=True)
        result = _scan_snapshot(directory, scope)
        if before == read_registry(directory, strict=True):
            return result
    raise MemoryOperationError("memory_store_busy", "The memory scope changed during the read; try again.")


def _scan_snapshot(directory: Path, scope: ScopeName) -> tuple[list[StoredMemory], list[UnreadableMemory]]:
    """One point-in-time view: the directory snapshot first, the registry it must be reconciled with second.

    A writer replaces the registry atomically after it has committed, so a
    registry read that follows the snapshot cannot miss a retirement the
    snapshot still showed. A file that vanished between the two is simply not
    part of this view, not an unreadable entry.
    """
    if not directory.is_dir():
        return [], []
    try:
        snapshot = sorted(directory.iterdir())
    except FileNotFoundError:
        return [], []
    # A registry that cannot be parsed stops the read: serving its files would
    # offer entries the user already retired.
    registry = read_registry(directory, strict=True)
    valid: list[StoredMemory] = []
    invalid: list[UnreadableMemory] = []
    for path in snapshot:
        # Dot files are locks, the registry and in-flight atomic writes, never entries.
        if path.name.startswith(".") or not path.name.endswith(_ENTRY_SUFFIX) or not path.is_file():
            continue
        name = path.name.removesuffix(_ENTRY_SUFFIX)
        if is_retired(registry, name) or is_hidden(registry, name):
            continue
        try:
            data = _read_bounded(path)
        except FileNotFoundError:
            # Removed after the snapshot: a concurrent deletion, not a damaged file.
            continue
        except OSError, ValueError:
            # A damaged or unreadable file is skipped, never moved: the user may still want it.
            invalid.append(
                UnreadableMemory(ref=format_ref(scope, name), version="", reason="the file could not be read")
            )
            continue
        try:
            entry = parse_entry(data, scope=scope, name=name)
        except _Unreadable as exc:
            invalid.append(UnreadableMemory(ref=format_ref(scope, name), version=_version(data), reason=str(exc)))
            continue
        valid.append(StoredMemory(entry=entry, version=_version(data)))
    if invalid:
        logger.warning("Skipped %d unreadable memory file(s) in scope %s.", len(invalid), scope)
    return valid, invalid


def _sweep_retired(directory: Path, registry: DeletedRegistry) -> None:
    """Retry removing files whose ids are already retired; the caller holds the scope lock.

    A deletion commits by replacing the registry before it unlinks the file, so
    a failure here only leaves an invisible file. The next write or maintenance
    pass tries again.
    """
    for name in sorted(registry.ids):
        try:
            _unlink(directory / f"{name}{_ENTRY_SUFFIX}")
        except OSError:
            logger.warning("A retired memory file could not be removed; a later write retries it.", exc_info=True)


def _strict_registry(directory: Path) -> DeletedRegistry:
    """A writer's view of the registry: damage stops every write in the scope."""
    directory.mkdir(parents=True, exist_ok=True, mode=0o700)
    return read_registry(directory, strict=True)


def _require_directory(directory: Path, ref: str) -> None:
    try:
        info = directory.stat()
    except FileNotFoundError:
        raise MemoryInputRejected("memory_not_found", f"No memory entry {ref}.") from None
    if not stat.S_ISDIR(info.st_mode):
        raise MemoryOperationError("memory_store_unavailable", "The memory store could not be read or written.")


def _read_bounded(path: Path) -> bytes:
    """Read one entry file, refusing anything over the entry ceiling before parsing it."""
    return read_owner_verified_bounded(path, max_bytes=MAX_ENTRY_BYTES)


def _read_bytes(path: Path, ref: str) -> bytes:
    try:
        return _read_bounded(path)
    except FileNotFoundError as exc:
        raise MemoryInputRejected("memory_not_found", f"No memory entry {ref}.") from exc
    except ValueError as exc:
        raise MemoryOperationError("memory_entry_invalid", f"{ref} is over {MAX_ENTRY_BYTES // 1024} KiB.") from exc


def _stored_or_none(data: bytes, path: Path, scope: ScopeName, ref: str) -> StoredMemory | None:
    try:
        entry = parse_entry(data, scope=scope, name=path.name.removesuffix(_ENTRY_SUFFIX))
    except _Unreadable:
        return None
    return StoredMemory(entry=entry, version=_version(data))


def _read_stored(path: Path, scope: ScopeName, ref: str) -> StoredMemory:
    try:
        data = _read_bounded(path)
    except FileNotFoundError as exc:
        raise MemoryInputRejected("memory_not_found", f"No memory entry {ref}.") from exc
    except ValueError as exc:
        raise MemoryOperationError("memory_entry_invalid", f"{ref} is over {MAX_ENTRY_BYTES // 1024} KiB.") from exc
    try:
        entry = parse_entry(data, scope=scope, name=path.name.removesuffix(_ENTRY_SUFFIX))
    except _Unreadable as exc:
        raise MemoryOperationError("memory_entry_invalid", f"{ref} cannot be read: {exc}.") from exc
    return StoredMemory(entry=entry, version=_version(data))


def read_entry(path: Path, *, scope: ScopeName, name: str) -> MemoryEntry:
    """Read one file back through the same schema-2 parser the store uses."""
    try:
        data = read_owner_verified_bounded(path, max_bytes=MAX_ENTRY_BYTES)
    except OSError as exc:
        raise MemoryOperationError("memory_store_unavailable", "The memory entry could not be read back.") from exc
    except ValueError as exc:
        raise MemoryOperationError(
            "memory_entry_invalid", f"The memory entry is over {MAX_ENTRY_BYTES // 1024} KiB."
        ) from exc
    try:
        return parse_entry(data, scope=scope, name=name)
    except _Unreadable as exc:
        raise MemoryOperationError("memory_entry_invalid", f"The memory entry cannot be read: {exc}.") from exc


def _verify_encoded(entry: MemoryEntry, data: bytes) -> None:
    """A new entry must parse back to exactly the same content before it is published."""
    try:
        parsed = parse_entry(data, scope=entry.scope, name=entry.id)
    except _Unreadable as exc:
        raise MemoryOperationError(
            "memory_entry_invalid", f"The consolidated entry cannot be read back: {exc}."
        ) from exc
    same = (
        parsed.id == entry.id
        and parsed.scope == entry.scope
        and parsed.pinned == entry.pinned
        and parsed.title == entry.title
        and parsed.applies_when == entry.applies_when
        and parsed.body == entry.body
        and parsed.written_by == entry.written_by
        and parsed.sources == entry.sources
    )
    if not same:
        raise MemoryOperationError("memory_entry_invalid", "The consolidated entry changed when read back.")


def _unlink(path: Path) -> None:
    with contextlib.suppress(FileNotFoundError):
        path.unlink()


def _project_root(path: Path) -> str | None:
    """The root recorded in ``project.json``; a missing or damaged record only loses the display."""
    try:
        data = read_owner_verified_bounded(path, max_bytes=64 * 1024)
        record = json.loads(data.decode("utf-8"))
    except OSError, ValueError:
        return None
    root = record.get("root") if isinstance(record, dict) else None
    return root if isinstance(root, str) else None


def _ref_name(scope: MemoryScope, ref: str) -> str:
    """The file stem *ref* names in *scope*; it must stay inside the scope's directory."""
    ref_scope, name = parse_ref(ref)
    if ref_scope != scope.scope:
        raise MemoryInputRejected("memory_invalid_input", f"{ref} is not a {scope.scope} entry.")
    if name.startswith(".") or any(char in name for char in "/\\\0") or name != name.strip():
        raise MemoryInputRejected("memory_invalid_input", f"{ref!r} is not a memory ref.")
    return name


def _check_version(ref: str, current: str, expected: str) -> None:
    if current != expected:
        raise MemoryOperationError(
            "memory_version_conflict",
            f"{ref} changed since it was read (now version {current}); read it again before changing it.",
        )


def _cursor_offset(cursor: str | None) -> int:
    if cursor is None:
        return 0
    try:
        # isdigit() alone also accepts digits such as "²" that int() rejects.
        if cursor.isascii() and cursor.isdigit():
            return int(cursor)
    except ValueError:
        pass  # past the interpreter's integer-string digit limit
    raise MemoryInputRejected("memory_invalid_input", "This is not a search cursor returned by memory_search.")


def _version(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()[:16]


def _unused_id(directory: Path, registry: DeletedRegistry) -> str:
    # A quarantined file keeps its name; retired and unpublished ids stay unavailable.
    while True:
        candidate = secrets.token_hex(6)
        if (
            not (directory / f"{candidate}{_ENTRY_SUFFIX}").exists()
            and not is_retired(registry, candidate)
            and not is_hidden(registry, candidate)
        ):
            return candidate


def _now() -> str:
    return utc_text(datetime.now(UTC).replace(microsecond=0))


def _draft_fields(draft: MemoryEntryDraft) -> dict[str, Any]:
    return {
        "title": draft.title,
        "body": draft.body,
        "written_by": draft.written_by,
        "applies_when": draft.applies_when,
        "sources": draft.sources,
        "pinned": draft.pinned,
    }


# ---------------------------------------------------------------------------
# Ordering and search
# ---------------------------------------------------------------------------


def _newest_first(stored: Iterable[StoredMemory]) -> list[StoredMemory]:
    by_ref = sorted(stored, key=lambda item: (item.entry.id, item.entry.scope))
    # By time, not by text: "…:00Z" and "…:00.5Z" sort the wrong way round as strings.
    return sorted(by_ref, key=lambda item: datetime.fromisoformat(item.entry.updated), reverse=True)


def _normalize(text: str) -> str:
    return unicodedata.normalize("NFKC", text).casefold()


def _search_text(entry: MemoryEntry) -> str:
    parts = [
        entry.title,
        entry.applies_when or "",
        entry.body,
        *(source.text for source in entry.sources),
    ]
    return _normalize("\n".join(parts))


def _rank(stored: list[StoredMemory], query: str) -> list[StoredMemory]:
    """Matches for *query*: entries with every word first, then by words matched, then newest first."""
    ordered = _newest_first(stored)
    terms = _normalize(query).split()[:MAX_SEARCH_TERMS]
    if not terms:
        return ordered
    scored = []
    for item in ordered:
        text = _search_text(item.entry)
        hits = sum(term in text for term in terms)
        if hits:
            scored.append((hits, item))
    # sorted is stable, so entries with equal scores stay newest first.
    scored.sort(key=lambda pair: (pair[0] == len(terms), pair[0]), reverse=True)
    return [item for _, item in scored]


# ---------------------------------------------------------------------------
# The file format: YAML frontmatter, then the body
# ---------------------------------------------------------------------------


class _EntryDumper(yaml.SafeDumper):
    """Writes multi-line text as ``|`` blocks; PyYAML falls back to quoting when a block would not round-trip."""


def _represent_str(dumper: yaml.SafeDumper, data: str) -> yaml.ScalarNode:
    return dumper.represent_scalar("tag:yaml.org,2002:str", data, style="|" if "\n" in data else None)


_EntryDumper.add_representer(str, _represent_str)


def serialize_entry(entry: MemoryEntry) -> str:
    front = {
        "schema": SCHEMA_VERSION,
        "id": entry.id,
        "scope": entry.scope,
        "pinned": entry.pinned,
        "title": entry.title,
        "applies_when": entry.applies_when,
        "created": entry.created,
        "updated": entry.updated,
        "written_by": entry.written_by,
        "sources": [_source_record(source) for source in entry.sources],
    }
    header = yaml.dump(front, Dumper=_EntryDumper, allow_unicode=True, sort_keys=False, width=4096)
    return f"---\n{header}---\n{entry.body}\n"


def _encode(entry: MemoryEntry) -> bytes:
    try:
        data = serialize_entry(entry).encode("utf-8")
    except UnicodeEncodeError as exc:
        raise MemoryInputRejected(
            "memory_invalid_input", "The entry contains characters that cannot be saved."
        ) from exc
    if len(data) > MAX_ENTRY_BYTES:
        raise MemoryInputRejected(
            "memory_invalid_input", f"The entry is over {MAX_ENTRY_BYTES // 1024} KiB once saved; shorten it."
        )
    return data


def update_fits(entry: MemoryEntry, draft: MemoryEntryDraft) -> bool:
    """Whether *entry* rewritten with *draft* could be saved here and still read back completely in one read."""
    updated = replace(entry, **_draft_fields(draft))
    try:
        data = serialize_entry(updated).encode("utf-8")
    except UnicodeEncodeError:
        return False
    return len(data) <= MAX_ENTRY_BYTES and render_entry_with_completeness(StoredMemory(updated, version=""))[1]


def _optional(record: dict[str, Any], **fields: Any) -> dict[str, Any]:
    record.update({key: value for key, value in fields.items() if value is not None})
    return record


def _source_record(source: UserQuote) -> dict[str, Any]:
    return _optional({"text": source.text, "session": source.session}, item=source.item, at=source.at, host=source.host)


def parse_entry(data: bytes, *, scope: ScopeName, name: str) -> MemoryEntry:
    """Parse one entry file; raises ``_Unreadable`` with the reason it is quarantined."""
    if len(data) > MAX_ENTRY_BYTES:
        raise _Unreadable(f"the file is over {MAX_ENTRY_BYTES // 1024} KiB")
    if not ENTRY_ID_RE.fullmatch(name):
        raise _Unreadable("the file name is not a memory id")
    try:
        text = data.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise _Unreadable("the file is not UTF-8 text") from exc
    text = text.removeprefix("\ufeff")
    # A file saved with Windows line endings is read as one with Unix ones; a file this backend wrote has
    # "\n" line ends, so a "\r" in its body is the body's own and stays.
    if text.startswith("---\r\n"):
        text = text.replace("\r\n", "\n")
    if not text.startswith("---\n"):
        raise _Unreadable("the file does not start with a --- frontmatter line")
    end = text.find("\n---\n", 3)
    if end == -1:
        if not text.endswith("\n---"):
            raise _Unreadable("the frontmatter has no closing --- line")
        end = len(text) - 4
    try:
        front = yaml.safe_load(text[4 : end + 1])
    except (yaml.YAMLError, ValueError, RecursionError) as exc:
        # PyYAML raises ValueError for a timestamp-shaped value that is no real date (month 13).
        raise _Unreadable("the frontmatter is not valid YAML") from exc
    # The writer ends the file with one newline after the body; anything before it is the body's own.
    body = text[end + 5 :].removesuffix("\n")
    if not isinstance(front, dict):
        raise _Unreadable("the frontmatter is not a set of fields")
    entry = _entry_from_front(front, body, scope=scope, name=name)
    problems = draft_problems(entry.draft(), scope=scope)
    if problems:
        raise _Unreadable("; ".join(problems))
    return entry


def _entry_from_front(front: dict[Any, Any], body: str, *, scope: ScopeName, name: str) -> MemoryEntry:
    unknown = sorted(str(key) for key in front if key not in _FIELDS)
    if unknown:
        raise _Unreadable(f"unknown field {unknown[0]!r}")
    schema = front.get("schema")
    if isinstance(schema, int) and not isinstance(schema, bool) and schema > SCHEMA_VERSION:
        raise _Unreadable("it was written by a newer version of iCode")
    if schema != SCHEMA_VERSION or isinstance(schema, bool):
        raise _Unreadable(f"schema must be {SCHEMA_VERSION}")
    entry_id = front.get("id")
    if entry_id != name:
        raise _Unreadable("its id does not match the file name")
    stored_scope = front.get("scope")
    if stored_scope not in SCOPE_NAMES or stored_scope != scope:
        raise _Unreadable(f"its scope is not {scope}")
    pinned = front.get("pinned")
    if not isinstance(pinned, bool):
        raise _Unreadable("pinned must be true or false")
    if pinned and scope != "project":
        raise _Unreadable("only a project entry can be pinned")
    written_by = _choice(front, "written_by", WRITERS)
    return MemoryEntry(
        id=name,
        scope=scope,
        pinned=pinned,
        title=_text(front, "title"),
        created=_timestamp(front, "created"),
        updated=_timestamp(front, "updated"),
        written_by=written_by,
        body=body,
        applies_when=_text(front, "applies_when", optional=True),
        sources=tuple(_source(record, index) for index, record in enumerate(_list(front, "sources"))),
    )


def _fields(record: Any, name: str, allowed: set[str], required: set[str]) -> dict[str, Any]:
    if not isinstance(record, dict):
        raise _Unreadable(f"{name} must be a set of fields")
    unknown = sorted(str(key) for key in record if key not in allowed)
    if unknown:
        raise _Unreadable(f"{name} has an unknown field {unknown[0]!r}")
    missing = sorted(required - record.keys())
    if missing:
        raise _Unreadable(f"{name} is missing {missing[0]!r}")
    return record


def _source(record: Any, index: int) -> UserQuote:
    name = f"sources[{index}]"
    fields = _fields(record, name, {"text", "session", "item", "at", "host"}, {"text", "session"})
    return UserQuote(
        text=_text(fields, "text", name=name),
        session=_text(fields, "session", name=name),
        item=_text(fields, "item", optional=True, name=name),
        at=_optional_timestamp(fields, "at", name),
        host=_text(fields, "host", optional=True, name=name),
    )


def _list(front: dict[Any, Any], key: str) -> list[Any]:
    value = front.get(key, [])
    if value is None:
        return []
    if not isinstance(value, list):
        raise _Unreadable(f"{key} must be a list")
    return value


def _choice(front: dict[Any, Any], key: str, allowed: tuple[str, ...]) -> Any:
    value = front.get(key)
    if value not in allowed:
        raise _Unreadable(f"{key} must be one of {', '.join(allowed)}")
    return value


def _text(record: dict[Any, Any], key: str, *, optional: bool = False, name: str = "") -> Any:
    label = f"{name}.{key}" if name else key
    if key not in record and not optional:
        raise _Unreadable(f"{label} is missing")
    value = record.get(key)
    if value is None and optional:
        return None
    if not isinstance(value, str):
        raise _Unreadable(f"{label} must be text")
    return value


def _timestamp(record: dict[Any, Any], key: str, name: str = "") -> str:
    value = _optional_timestamp(record, key, name)
    if value is None:
        raise _Unreadable(f"{key} is missing")
    return value


def _optional_timestamp(record: dict[Any, Any], key: str, name: str) -> str | None:
    """A timestamp with a zone, in UTC: ``...Z`` text as written, any other zone or form converted."""
    value = record.get(key)
    label = f"{name}.{key}" if name else key
    if value is None:
        return None
    if isinstance(value, str):
        if not is_zoned_timestamp(value):
            raise _Unreadable(f"{label} must be a timestamp with a time zone")
        # This backend writes UTC as "...Z"; such a value is kept exactly, fractions of a second included.
        return value if value.endswith("Z") else utc_text(datetime.fromisoformat(value))
    # YAML turns an unquoted timestamp into a datetime; one with no zone is no moment to order by.
    if not isinstance(value, datetime) or value.tzinfo is None or value.utcoffset() is None:
        raise _Unreadable(f"{label} must be a timestamp with a time zone")
    return utc_text(value)
