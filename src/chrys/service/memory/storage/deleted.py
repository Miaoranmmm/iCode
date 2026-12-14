# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.

"""Per-scope deletion registry, fixed lock order and the invisible trash.

Each scope keeps one atomically replaced ``deleted.json``. Its replacement is
the commit point of a deletion or a merge: once it lands, ``read``, ``search``
and the catalog stop seeing the retired entries, whatever happens to their
files afterwards. A registry that cannot be parsed stops every read and write
in that scope (fail-closed): a deletion whose record is lost could silently
come back.

A registry records

* ``ids`` — entry ids that were retired, so a copied-back file cannot revive them;
* ``sources`` — ``(host, session, verified message id, quote digest)`` keys of the
  user messages those entries rested on, so a background extraction cannot
  rebuild the same rule from the same words;
* ``hidden`` — ids staged by consolidation: their files may exist, but readers
  must not serve them until the registry publishes them.

Schema 3 adds the real session to a source key and the ``hidden`` set. A schema-2
registry is still read (its keys cover every session), but every new write uses
schema 3. A damaged registry raises for readers and writers alike: an empty
registry would silently serve entries the user already deleted.

A background commit may touch both the global and a project scope. It takes
both scope locks in one fixed order — global first, then the project — and
holds them from the check through the write, so a deletion committed between
check and write cannot be overtaken.

Only automatic maintenance copies an entry to ``.trash/`` before deleting it;
the copy expires after 30 days and is never offered to the model.
"""

from __future__ import annotations

import errno
import hashlib
import json
import logging
import re
import unicodedata
from collections.abc import Generator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, replace
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import TYPE_CHECKING, Final

from chrys.foundation.platform.files import (
    atomic_write_owner_only_bytes,
    read_owner_verified_bounded,
)
from chrys.foundation.util.lock import FileLock

from .layout import scope_directory
from .store import ENTRY_ID_RE, MemoryOperationError

if TYPE_CHECKING:
    from .store import MemoryScope

logger = logging.getLogger(__name__)

REGISTRY_NAME: Final = "deleted.json"
REGISTRY_SCHEMA: Final = 3
LEGACY_REGISTRY_SCHEMA: Final = 2
MAX_REGISTRY_BYTES: Final = 256 * 1024
MAX_RETIRED_IDS: Final = 10_000
MAX_RETIRED_SOURCES: Final = 20_000
LOCK_TIMEOUT_SECONDS: Final = 5.0
TRASH_DIR: Final = ".trash"
TRASH_TTL_DAYS: Final = 30

_DIGEST_RE: Final = re.compile(r"[0-9a-f]{64}")
_TRASH_NAME: Final = re.compile(r"(\d{8}T\d{6})(\d*)Z-(?P<name>[0-9a-f]{12})\.md")


@dataclass(frozen=True, slots=True)
class DeletedSource:
    """One retired quote occurrence.

    *host* or *session* is empty when the record covers every host or session.
    A schema-2 record has no session, so reading it yields an empty one.
    """

    host: str
    item: str | None
    digest: str
    session: str = ""


@dataclass(frozen=True, slots=True)
class DeletedRegistry:
    """Everything one scope refuses to serve, rebuild or publish yet."""

    ids: frozenset[str] = frozenset()
    sources: tuple[DeletedSource, ...] = ()
    hidden: frozenset[str] = frozenset()


EMPTY_REGISTRY: Final = DeletedRegistry()


def quote_digest(text: str) -> str:
    """The stable identity of one quoted fragment: normalized whitespace, otherwise verbatim."""
    normalized = " ".join(unicodedata.normalize("NFKC", text).split())
    return hashlib.sha256(normalized.encode("utf-8")).hexdigest()


def source_key(text: str, *, host: str, session: str = "", item: str | None) -> DeletedSource:
    """The registry key of one verified quote occurrence."""
    return DeletedSource(
        host=host,
        item=item,
        digest=quote_digest(text),
        session=session,
    )


def registry_path(directory: Path) -> Path:
    return directory / REGISTRY_NAME


def read_registry(directory: Path, *, strict: bool) -> DeletedRegistry:
    """Parse one scope's registry.

    Every caller that serves entries (``get``, scans, maintenance) passes
    ``strict=True``: a damaged registry is a hard error, because serving its
    files would offer entries the user already retired. ``strict=False`` exists
    only for diagnostics and migration, which must not act on an incomplete
    registry.
    """
    path = registry_path(directory)
    try:
        data = read_owner_verified_bounded(path, max_bytes=MAX_REGISTRY_BYTES)
    except FileNotFoundError:
        return EMPTY_REGISTRY
    except OSError as error:
        if error.errno == errno.ENOENT:
            return EMPTY_REGISTRY
        return _damaged(directory, strict, "the deletion registry could not be read")
    except ValueError:
        return _damaged(directory, strict, f"the deletion registry is over {MAX_REGISTRY_BYTES // 1024} KiB")
    try:
        return _decode_registry(data)
    except ValueError:
        return _damaged(directory, strict, "the deletion registry is not valid")


def _damaged(directory: Path, strict: bool, reason: str) -> DeletedRegistry:
    if strict:
        raise MemoryOperationError(
            "memory_registry_unavailable",
            f"{reason}; write and maintenance are stopped for this scope until it is repaired.",
        )
    logger.warning("Memory scope %s: %s; deletions cannot be honored for this read.", directory.name, reason)
    return EMPTY_REGISTRY


def _decode_registry(data: bytes) -> DeletedRegistry:
    document = json.loads(data.decode("utf-8"))
    if not isinstance(document, dict) or type(document.get("schema")) is not int:
        raise ValueError("Invalid deletion registry")
    schema = document["schema"]
    if schema == LEGACY_REGISTRY_SCHEMA:
        # A schema-2 registry predates the session in its source key and the hidden set.
        if set(document) != {"schema", "ids", "sources"}:
            raise ValueError("Invalid deletion registry")
        source_fields = {"host", "item", "digest"}
        hidden_raw: object = []
    elif schema == REGISTRY_SCHEMA:
        if set(document) != {"schema", "ids", "sources", "hidden"}:
            raise ValueError("Invalid deletion registry")
        source_fields = {"host", "item", "digest", "session"}
        hidden_raw = document["hidden"]
    else:
        raise ValueError("Invalid deletion registry")
    ids = document["ids"]
    sources = document["sources"]
    if not isinstance(ids, list) or len(ids) > MAX_RETIRED_IDS:
        raise ValueError("Invalid deletion registry ids")
    if not isinstance(sources, list) or len(sources) > MAX_RETIRED_SOURCES:
        raise ValueError("Invalid deletion registry sources")
    if not isinstance(hidden_raw, list) or len(hidden_raw) > MAX_RETIRED_IDS:
        raise ValueError("Invalid deletion registry hidden ids")
    checked_ids = _ids(ids, "Invalid deletion registry id")
    checked_hidden = _ids(hidden_raw, "Invalid deletion registry hidden id")
    if checked_ids & checked_hidden:
        raise ValueError("Invalid deletion registry hidden id")
    checked_sources = []
    for value in sources:
        if not isinstance(value, dict) or set(value) != source_fields:
            raise ValueError("Invalid deletion registry source")
        host, item, digest = value["host"], value["item"], value["digest"]
        session = value.get("session")
        if not isinstance(host, str):
            raise ValueError("Invalid deletion registry source")
        if item is not None and not isinstance(item, str):
            raise ValueError("Invalid deletion registry source")
        if not isinstance(digest, str) or not _DIGEST_RE.fullmatch(digest):
            raise ValueError("Invalid deletion registry source")
        if schema == REGISTRY_SCHEMA and not isinstance(session, str):
            raise ValueError("Invalid deletion registry source")
        checked_sources.append(DeletedSource(host, item, digest, session or ""))
    return DeletedRegistry(frozenset(checked_ids), tuple(checked_sources), frozenset(checked_hidden))


def _ids(values: list[object], reason: str) -> set[str]:
    checked: set[str] = set()
    for value in values:
        if not isinstance(value, str) or not ENTRY_ID_RE.fullmatch(value):
            raise ValueError(reason)
        checked.add(value)
    return checked


def encode_registry(registry: DeletedRegistry) -> bytes:
    document = {
        "schema": REGISTRY_SCHEMA,
        "ids": sorted(registry.ids),
        "sources": [
            {
                "host": source.host,
                "session": source.session,
                "item": source.item,
                "digest": source.digest,
            }
            for source in sorted(
                registry.sources, key=lambda item: (item.host, item.session, item.item or "", item.digest)
            )
        ],
        "hidden": sorted(registry.hidden),
    }
    return (json.dumps(document, sort_keys=True, ensure_ascii=True, separators=(",", ":")) + "\n").encode("utf-8")


def write_registry(directory: Path, registry: DeletedRegistry) -> None:
    """Replace the registry atomically; the caller holds the scope lock.

    A registry that could not be read back within its own limit is never
    written: the next reader would treat it as damage and stop every write.
    """
    data = validate_registry(registry)
    atomic_write_owner_only_bytes(registry_path(directory), data, create_parents=False)


def validate_registry(registry: DeletedRegistry) -> bytes:
    """Preflight every cap before touching any entry or trash file."""
    data = encode_registry(registry)
    if (
        len(data) > MAX_REGISTRY_BYTES
        or len(registry.ids) > MAX_RETIRED_IDS
        or len(registry.hidden) > MAX_RETIRED_IDS
        or len(registry.sources) > MAX_RETIRED_SOURCES
    ):
        raise MemoryOperationError(
            "memory_full",
            f"This scope's deletion registry would exceed {MAX_REGISTRY_BYTES // 1024} KiB; "
            "remove some retired entries before writing again.",
        )
    return data


def with_retired(
    registry: DeletedRegistry,
    ids: Sequence[str],
    sources: Sequence[DeletedSource],
) -> DeletedRegistry:
    """*registry* plus *ids* and *sources*, without duplicates and within the caps."""
    merged_ids = set(registry.ids)
    for entry_id in ids:
        if not ENTRY_ID_RE.fullmatch(entry_id):
            raise MemoryOperationError("memory_invalid_input", "A deletion registry records memory ids only.")
        merged_ids.add(entry_id)
    if len(merged_ids) > MAX_RETIRED_IDS:
        raise MemoryOperationError("memory_full", "This scope's deletion registry is full.")
    merged_sources = list(registry.sources)
    seen = set(merged_sources)
    for source in sources:
        if source not in seen:
            seen.add(source)
            merged_sources.append(source)
    if len(merged_sources) > MAX_RETIRED_SOURCES:
        raise MemoryOperationError("memory_full", "This scope's deletion registry is full.")
    return replace(registry, ids=frozenset(merged_ids), sources=tuple(merged_sources))


def is_retired(registry: DeletedRegistry, entry_id: str) -> bool:
    return entry_id in registry.ids


def is_hidden(registry: DeletedRegistry, entry_id: str) -> bool:
    return entry_id in registry.hidden


def source_is_retired(registry: DeletedRegistry, source: DeletedSource) -> bool:
    """Match a retired message, or the quote digest when its identity is incomplete."""
    return any(
        (recorded.host == "" or recorded.host == source.host)
        and (recorded.session == "" or recorded.session == source.session)
        and (recorded.item is None or recorded.item == source.item)
        and (bool(recorded.host and recorded.session and recorded.item) or recorded.digest == source.digest)
        for recorded in registry.sources
    )


def registry_blocks(
    registries: Sequence[DeletedRegistry],
    ids: Sequence[str] = (),
    sources: Sequence[DeletedSource] = (),
) -> bool:
    """Whether any of *registries* retires one of these ids or sources."""
    return any(
        any(is_retired(registry, entry_id) for entry_id in ids)
        or any(source_is_retired(registry, source) for source in sources)
        for registry in registries
    )


@contextmanager
def scope_locks(root: Path, scopes: Sequence[MemoryScope]) -> Generator[None]:
    """Hold several scope locks in the one fixed order: global, then project by id.

    Locking in a single order is what makes the cross-scope check-and-write
    deadlock free. Directories are created for a writer; a read-only caller
    never reaches this function.
    """
    ordered: list[MemoryScope] = []
    for scope in scopes:
        if scope not in ordered:
            ordered.append(scope)
    ordered.sort(key=lambda scope: (0 if scope.scope == "global" else 1, scope.project_id or ""))
    directories = [scope_directory(root, scope) for scope in ordered]
    for directory in directories:
        directory.mkdir(parents=True, exist_ok=True, mode=0o700)
    held: list[FileLock] = []
    try:
        for directory in directories:
            lock = FileLock(directory / ".lock", timeout=LOCK_TIMEOUT_SECONDS)
            lock.acquire()
            held.append(lock)
        yield
    finally:
        for lock in reversed(held):
            lock.release()


# ---------------------------------------------------------------------------
# Trash: an automatic deletion's private copy, never offered to the model
# ---------------------------------------------------------------------------


def trash_directory(directory: Path) -> Path:
    return directory / TRASH_DIR


def backup_to_trash(directory: Path, name: str, data: bytes, *, when: datetime | None = None) -> Path:
    """Copy an entry into ``.trash/`` before an automatic deletion; the caller holds the scope lock."""
    if not ENTRY_ID_RE.fullmatch(name):
        raise MemoryOperationError("memory_invalid_input", "Only a memory entry can be moved to the trash.")
    trash = trash_directory(directory)
    if trash.is_symlink():
        raise MemoryOperationError("memory_store_unavailable", "The memory trash is not a directory.")
    trash.mkdir(mode=0o700, exist_ok=True)
    moment = (when or datetime.now(UTC)).astimezone(UTC)
    stamp = moment.strftime("%Y%m%dT%H%M%S") + f"{moment.microsecond:06d}"
    path = trash / f"{stamp}Z-{name}.md"
    suffix = 0
    while path.exists():
        suffix += 1
        path = trash / f"{stamp}{suffix:02d}Z-{name}.md"
    atomic_write_owner_only_bytes(path, data, create_parents=False)
    return path


def prune_trash(directory: Path, *, now: datetime | None = None, ttl_days: int = TRASH_TTL_DAYS) -> int:
    """Remove trash copies older than *ttl_days*; returns how many were removed."""
    trash = trash_directory(directory)
    if not trash.is_dir() or trash.is_symlink():
        return 0
    moment = (now or datetime.now(UTC)).astimezone(UTC)
    cutoff = moment - timedelta(days=ttl_days)
    removed = 0
    for path in trash.iterdir():
        if not path.is_file() or path.is_symlink():
            continue
        match = _TRASH_NAME.fullmatch(path.name)
        if match is not None:
            try:
                written = datetime.strptime(match.group(1), "%Y%m%dT%H%M%S").replace(tzinfo=UTC)
            except ValueError:
                written = None
        else:
            written = None
        if written is None:
            try:
                written = datetime.fromtimestamp(path.stat().st_mtime, UTC)
            except OSError:
                continue
        if written >= cutoff:
            continue
        try:
            path.unlink()
        except OSError:
            logger.warning("A memory trash copy could not be removed.")
        else:
            removed += 1
    return removed
