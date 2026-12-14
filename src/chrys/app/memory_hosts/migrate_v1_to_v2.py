# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.

"""Copy a schema-1 memory library into a separate schema-2 library.

The source is never written to. Every item is classified and listed in a
deterministic manifest:

``live``        converted to a schema-2 entry
``withdrawn``   archived under ``archive/withdrawn/`` and recorded in ``deleted.json``
``engineering`` a v1 engineering entry: not a user quote, so not converted
``context``     an entry that also carried assistant context, so not a user quote
``no_session``  a hand-written entry with no source session, so not verifiable
``unreadable``  a file that could not be parsed within the size limit
``oversize``    an entry that exceeds a schema-2 cap

Every scope's ``archive/`` is copied under its original scope-relative path
(``archive/v1/<scope>/...``) and never overwrites an existing file; an archived
withdrawn entry is inspected like an active one, and its id and quote keys join
the same ``deleted.json``. ``complete`` is false whenever any item is
unreadable, unclassifiable or could not be archived.

``rules.json`` selections for this repo become ``pinned: true``; selections that
name a global entry stay ordinary active entries.
``extraction.json`` is copied unchanged and stays a historical skip baseline:
it records what was processed, not an authorization to rewrite anything.
Running the migration twice into the same target adds nothing.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import shutil
import sys
import tempfile
from collections import Counter
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Final

import yaml

from chrys.app.memory_hosts.maintain import MaintenanceError, import_v1_watermarks
from chrys.foundation.platform.files import atomic_write_owner_only_bytes, read_owner_verified_bounded
from chrys.orchestration.startup import bootstrap_runtime
from chrys.service.memory.storage.deleted import (
    DeletedSource,
    read_registry,
    scope_locks,
    source_key,
    with_retired,
    write_registry,
)
from chrys.service.memory.storage.file_store import read_entry, serialize_entry
from chrys.service.memory.storage.layout import scope_directory
from chrys.service.memory.storage.store import (
    ENTRY_ID_RE,
    GLOBAL_SCOPE,
    MAX_BODY,
    MAX_ENTRY_BYTES,
    MAX_QUOTE,
    MAX_STORED_SOURCES,
    MAX_TITLE,
    PROJECT_ID_RE,
    WRITERS,
    MemoryEntry,
    MemoryOperationError,
    MemoryScope,
    UserQuote,
    format_ref,
)

logger = logging.getLogger(__name__)

MANIFEST_NAME: Final = "migration-v1-v2.json"
MANIFEST_SCHEMA: Final = 1
MAX_V1_ENTRY_BYTES: Final = 256 * 1024
RULES_NAME: Final = "rules.json"
WATERMARK_NAME: Final = "extraction.json"
# A manifest with any of these did not carry every source item across intact.
_INCOMPLETE_KINDS: Final = frozenset({"unreadable", "write_failed", "verify_failed", "archive_conflict"})

_V1_FIELDS: Final = frozenset(
    {
        "schema",
        "id",
        "type",
        "scope",
        "title",
        "applies_when",
        "created",
        "updated",
        "written_by",
        "quotes",
        "context",
        "evidence",
        "status",
        "status_basis",
        "merged_from",
        "topic",
    }
)


class MigrationError(Exception):
    def __init__(self, message: str) -> None:
        super().__init__(message)
        self.message = message


@dataclass(frozen=True, slots=True)
class V1Baseline:
    """One v1 success watermark, keyed by project, host, session and snapshot SHA."""

    project_id: str
    host: str
    session: str
    sha256: str


def _resolved(path: Path) -> Path:
    return path.expanduser().resolve(strict=False)


def _overlaps(left: Path, right: Path) -> bool:
    return left == right or left in right.parents or right in left.parents


def _validate_paths(source: Path, target: Path, backup_dir: Path) -> None:
    """No path may contain another: a copy could otherwise land inside its own input."""
    resolved = (_resolved(source), _resolved(target), _resolved(backup_dir))
    names = ("source", "target", "backup directory")
    for index, left in enumerate(resolved):
        for offset, right in enumerate(resolved[index + 1 :], start=index + 1):
            if _overlaps(left, right):
                raise MigrationError(
                    f"The {names[index]} and {names[offset]} must be separate directories, neither inside the other."
                )


def _empty_target(target: Path) -> None:
    if target.is_symlink():
        raise MigrationError("The target must be a real directory, not a link.")
    if target.exists():
        if not target.is_dir():
            raise MigrationError("The target must be an empty directory.")
        if any(target.iterdir()):
            raise MigrationError("The target must be empty; migrate into a fresh staging directory.")
        return
    target.parent.mkdir(parents=True, exist_ok=True, mode=0o700)


def _v1_baselines(source: Path) -> tuple[V1Baseline, ...]:
    """Read success baselines; only a missing watermark may silently yield none."""
    try:
        (source / WATERMARK_NAME).lstat()
        data = read_owner_verified_bounded(source / WATERMARK_NAME, max_bytes=MAX_V1_ENTRY_BYTES)
    except FileNotFoundError:
        return ()
    except (OSError, ValueError) as error:
        raise MigrationError("The extraction watermark could not be read.") from error
    try:
        document = json.loads(data.decode("utf-8"))
    except (UnicodeDecodeError, ValueError) as error:
        raise MigrationError("The extraction watermark could not be parsed.") from error
    if not isinstance(document, dict) or type(document.get("version")) is not int or document.get("version") != 1:
        raise MigrationError("The extraction watermark has an invalid version.")
    projects = document.get("projects")
    if not isinstance(projects, dict):
        raise MigrationError("The extraction watermark has invalid projects.")
    baselines: list[V1Baseline] = []
    for project_id, hosts in projects.items():
        if not isinstance(project_id, str) or PROJECT_ID_RE.fullmatch(project_id) is None:
            raise MigrationError("The extraction watermark has an invalid project id.")
        if not isinstance(hosts, dict):
            raise MigrationError("The extraction watermark has invalid hosts.")
        for host, sessions in hosts.items():
            if not host or not isinstance(sessions, dict):
                raise MigrationError("The extraction watermark has invalid sessions.")
            if host != "antigravity":
                continue
            for session, row in sessions.items():
                if not session or not isinstance(row, dict) or "updated" not in row:
                    raise MigrationError("The extraction watermark has an invalid session.")
                updated = row.get("updated")
                if updated is None:
                    continue  # An attempted snapshot with no successful extraction has no baseline.
                if not isinstance(updated, dict):
                    raise MigrationError("The extraction watermark has an invalid revision.")
                sha256 = updated.get("sha256")
                if (
                    not isinstance(sha256, str)
                    or len(sha256) != 64
                    or any(char not in "0123456789abcdef" for char in sha256)
                ):
                    raise MigrationError("The extraction watermark has an invalid digest.")
                updated_ns = updated.get("updated_ns")
                if type(updated_ns) is not int or updated_ns < 0:
                    raise MigrationError("The extraction watermark has an invalid timestamp.")
                baselines.append(V1Baseline(project_id, host, session, sha256))
    return tuple(baselines)


@dataclass(frozen=True, slots=True)
class V1Entry:
    """The parts of a schema-1 entry the conversion reads."""

    id: str = ""
    scope: str = ""
    type: str = ""
    title: str = ""
    body: str = ""
    applies_when: str | None = None
    created: str = ""
    updated: str = ""
    written_by: str = "extraction"
    quotes: tuple[dict[str, Any], ...] = ()
    merged_from: tuple[str, ...] = ()
    has_context: bool = False
    withdrawn: bool = False


@dataclass(frozen=True, slots=True)
class Item:
    """One source entry's fate, exactly as the manifest lists it."""

    kind: str
    scope: str
    path: str
    id: str = ""
    ref: str = ""
    reason: str | None = None
    sources_truncated: int = 0

    def payload(self) -> dict[str, object]:
        row: dict[str, object] = {"kind": self.kind, "scope": self.scope, "path": self.path}
        if self.id:
            row["id"] = self.id
        if self.ref:
            row["ref"] = self.ref
        if self.reason is not None:
            row["reason"] = self.reason
        if self.sources_truncated:
            row["sources_truncated"] = self.sources_truncated
        return row


def _frontmatter(data: bytes) -> tuple[dict[str, Any], str] | None:
    try:
        text = data.decode("utf-8")
    except UnicodeDecodeError:
        return None
    text = text.removeprefix("\ufeff")
    # A file written on Windows is read as one with Unix line endings; a v1 body keeps its own "\r".
    if text.startswith("---\r\n"):
        text = text.replace("\r\n", "\n")
    if not text.startswith("---\n"):
        return None
    end = text.find("\n---\n", 4)
    if end < 0:
        return None
    try:
        front = yaml.safe_load(text[4:end])
    except yaml.YAMLError, ValueError, RecursionError:
        return None
    if not isinstance(front, dict):
        return None
    return front, text[end + 5 :]


def _optional_text(front: dict[str, Any], key: str) -> str | None:
    value = front.get(key)
    return value if isinstance(value, str) else None


def _v1_entry(data: bytes) -> V1Entry | None:
    parsed = _frontmatter(data)
    if parsed is None:
        return None
    front, body = parsed
    schema = front.get("schema")
    entry_id, scope = front.get("id"), front.get("scope")
    if schema != 1 or not isinstance(entry_id, str) or scope not in ("project", "global"):
        return None
    # Unknown keys mean the file was written by a build this converter does not know.
    if set(front) - _V1_FIELDS:
        return None
    quotes = front.get("quotes")
    if quotes is None:
        quotes = []
    if not isinstance(quotes, list) or any(not isinstance(item, dict) or "text" not in item for item in quotes):
        return None
    merged_from = front.get("merged_from", [])
    if not isinstance(merged_from, list) or any(not isinstance(ref, str) for ref in merged_from):
        return None
    return V1Entry(
        id=entry_id,
        scope=scope,
        type=_optional_text(front, "type") or "",
        title=_optional_text(front, "title") or "",
        body=body.rstrip("\n"),
        applies_when=_optional_text(front, "applies_when"),
        created=_optional_text(front, "created") or "",
        updated=_optional_text(front, "updated") or "",
        written_by=_optional_text(front, "written_by") or "extraction",
        quotes=tuple(quotes),
        merged_from=tuple(merged_from),
        has_context=front.get("context") is not None,
        withdrawn=front.get("status") == "withdrawn",
    )


def _classify(v1: V1Entry) -> str:
    """The one kind this entry migrates as; a converted entry is always a user quote."""
    if v1.withdrawn:
        return "withdrawn"
    if v1.type != "intent":
        return "engineering"
    if not v1.quotes:
        return "no_session"
    if v1.has_context:
        return "context"
    if any(not isinstance(quote.get("session"), str) or not quote["session"] for quote in v1.quotes):
        return "no_session"
    return "live"


def _quotes(v1: V1Entry) -> tuple[UserQuote, ...]:
    return tuple(
        UserQuote(
            text=quote["text"] if isinstance(quote["text"], str) else "",
            session=quote["session"] if isinstance(quote["session"], str) else "",
            item=quote.get("item") if isinstance(quote.get("item"), str) else None,
            at=quote.get("at") if isinstance(quote.get("at"), str) else None,
        )
        for quote in v1.quotes
    )


def _convert(v1: V1Entry, scope: MemoryScope, pinned: bool) -> tuple[MemoryEntry | None, str]:
    """A schema-2 entry, or the reason it exceeds a v2 cap."""
    if len(v1.title) > MAX_TITLE:
        return None, "title is over the schema-2 limit"
    if len(v1.body) > MAX_BODY:
        return None, "body is over the schema-2 limit"
    if any(isinstance(quote.get("text"), str) and len(quote["text"]) > MAX_QUOTE for quote in v1.quotes):
        return None, f"source text is over {MAX_QUOTE} characters"
    entry = MemoryEntry(
        id=v1.id,
        scope=scope.scope,
        pinned=pinned,
        title=v1.title,
        created=v1.created,
        updated=v1.updated,
        written_by=v1.written_by if v1.written_by in WRITERS else "extraction",
        body=v1.body,
        applies_when=v1.applies_when,
        sources=_quotes(v1)[:MAX_STORED_SOURCES],
    )
    from chrys.service.memory.storage.store import draft_problems

    problems = draft_problems(entry.draft(), scope=scope.scope)
    if problems:
        return None, "; ".join(problems)
    try:
        size = len(serialize_entry(entry).encode("utf-8"))
    except UnicodeEncodeError, MemoryOperationError:
        return None, "entry cannot be saved in schema 2"
    if size > MAX_ENTRY_BYTES:
        return None, "entry is over the schema-2 size limit"
    return entry, ""


def _read_bytes(path: Path, *, limit: int = MAX_V1_ENTRY_BYTES) -> bytes | None:
    try:
        return read_owner_verified_bounded(path, max_bytes=limit)
    except OSError, ValueError:
        return None


def _scope_of(source: Path) -> Iterable[tuple[MemoryScope, Path]]:
    """Every scope directory in the source library, global first."""
    yield GLOBAL_SCOPE, source / "global"
    projects = source / "projects"
    if not projects.is_dir():
        return
    for child in sorted(projects.iterdir()):
        if child.is_dir() and PROJECT_ID_RE.fullmatch(child.name):
            yield MemoryScope("project", child.name), child


def _rules_for(directory: Path) -> frozenset[str]:
    data = _read_bytes(directory / RULES_NAME)
    if data is None:
        return frozenset()
    try:
        refs = json.loads(data.decode("utf-8"))
    except UnicodeDecodeError, ValueError:
        logger.warning("Ignoring an unreadable rules.json in %s.", directory.name)
        return frozenset()
    if not isinstance(refs, list):
        return frozenset()
    return frozenset(ref for ref in refs if isinstance(ref, str))


def _pinned_refs(rules: frozenset[str], scope: MemoryScope) -> frozenset[str]:
    """Only this repo's own selections pin; ``global:`` selections stay ordinary entries."""
    if scope.scope != "project":
        return frozenset()
    return frozenset(ref for ref in rules if ref.startswith("project:"))


def _backup(source: Path, backup_dir: Path) -> Path:
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    target = backup_dir / f"{source.name}-{stamp}"
    suffix = 1
    while target.exists():
        target = backup_dir / f"{source.name}-{stamp}-{suffix}"
        suffix += 1
    backup_dir.mkdir(parents=True, exist_ok=True, mode=0o700)
    shutil.copytree(source, target)
    return target


def _archive(root: Path, scope: MemoryScope, v1: V1Entry, data: bytes) -> bool:
    """Keep a withdrawn entry's original file; never overwrite a same-named archive."""
    directory = (
        root / "archive" / "withdrawn" / ("global" if scope.scope == "global" else f"projects/{scope.project_id}")
    )
    destination = directory / f"{v1.id}.md"
    if destination.exists():
        return False
    atomic_write_owner_only_bytes(destination, data, create_parents=True)
    return True


def _write_entry(root: Path, scope: MemoryScope, entry: MemoryEntry) -> str:
    """Write one converted entry and read it back; never claim a failed write is live."""
    directory = scope_directory(root, scope)
    path = directory / f"{entry.id}.md"
    try:
        atomic_write_owner_only_bytes(path, serialize_entry(entry).encode("utf-8"), create_parents=True)
        parsed = read_entry(path, scope=scope.scope, name=entry.id)
    except OSError, MemoryOperationError, UnicodeEncodeError:
        return "write_failed"
    if (
        parsed.id != entry.id
        or parsed.scope != entry.scope
        or parsed.pinned != entry.pinned
        or parsed.title != entry.title
        or parsed.applies_when != entry.applies_when
        or parsed.body != entry.body
        or parsed.written_by != entry.written_by
        or parsed.sources != entry.sources
    ):
        return "verify_failed"
    return "written"


def _archive_v1(root: Path, relative: Path, data: bytes) -> bool:
    """Copy one v1 archive file under its original scope-relative path; never overwrite it."""
    destination = root / "archive" / "v1" / relative
    if destination.exists():
        return False
    atomic_write_owner_only_bytes(destination, data, create_parents=True)
    return True


def _retire_withdrawn(
    root: Path,
    scopes: Sequence[MemoryScope],
    ids: dict[MemoryScope, list[str]],
    sources: dict[MemoryScope, list[DeletedSource]],
) -> None:
    writers = [
        (scope, tuple(ids.get(scope, ())), tuple(sources.get(scope, ())))
        for scope in scopes
        if ids.get(scope) or sources.get(scope)
    ]
    if not writers:
        return
    with scope_locks(root, [scope for scope, _, _ in writers]):
        for scope, retired, retired_sources in writers:
            directory = scope_directory(root, scope)
            directory.mkdir(parents=True, exist_ok=True, mode=0o700)
            registry = read_registry(directory, strict=True)
            write_registry(directory, with_retired(registry, retired, retired_sources))


def _copy_watermark(source: Path, target: Path) -> str:
    origin = source / WATERMARK_NAME
    if not origin.is_file():
        return "absent"
    destination = target / WATERMARK_NAME
    if destination.exists():
        return "kept"
    data = _read_bytes(origin)
    if data is None:
        return "unreadable"
    atomic_write_owner_only_bytes(destination, data, create_parents=True)
    return "copied"


def _record_withdrawn(
    scope: MemoryScope,
    v1: V1Entry,
    ids: dict[MemoryScope, list[str]],
    sources: dict[MemoryScope, list[DeletedSource]],
) -> None:
    """Register one withdrawn entry's id and every quote key in its scope's deletion registry."""
    ids.setdefault(scope, []).append(v1.id)
    for quote in v1.quotes:
        text = quote.get("text")
        session = quote.get("session")
        if not isinstance(text, str) or not text or not isinstance(session, str) or not session:
            continue
        item_id = quote.get("item") if isinstance(quote.get("item"), str) else None
        sources.setdefault(scope, []).append(source_key(text, host="", session=session, item=item_id))


def _starts_with_frontmatter(data: bytes) -> bool:
    return data.removeprefix(b"\xef\xbb\xbf").startswith((b"---\n", b"---\r\n"))


def _build(source: Path, target: Path, backup: Path) -> dict[str, object]:
    """Convert one library from a frozen backup; the returned manifest is what the command prints."""
    # Source identities were preflighted in the frozen backup before staging.
    items: list[Item] = []
    scopes: list[MemoryScope] = []
    retired: dict[MemoryScope, list[str]] = {}
    retired_sources: dict[MemoryScope, list[DeletedSource]] = {}
    for scope, directory in _scope_of(backup):
        scopes.append(scope)
        pinned = _pinned_refs(_rules_for(directory), scope)
        if not directory.is_dir():
            continue
        archive = directory / "archive"
        if archive.is_dir():
            for path in sorted(archive.rglob("*.md")):
                relative = path.relative_to(backup).as_posix()
                data = _read_bytes(path, limit=MAX_V1_ENTRY_BYTES)
                if data is None:
                    items.append(Item("unreadable", scope.scope, relative, reason="archive file could not be read"))
                    continue
                v1 = _v1_entry(data)
                if v1 is not None and v1.withdrawn:
                    # Archive/ entries are inspected exactly like active ones: a withdrawn rule must not
                    # come back from the words it quoted.
                    if not ENTRY_ID_RE.fullmatch(v1.id):
                        items.append(Item("unreadable", scope.scope, relative, reason="invalid entry id"))
                        continue
                    _record_withdrawn(scope, v1, retired, retired_sources)
                elif v1 is None and _starts_with_frontmatter(data):
                    items.append(Item("unreadable", scope.scope, relative, reason="not a schema-1 entry"))
                    continue
                if not _archive_v1(target, path.relative_to(backup), data):
                    items.append(
                        Item(
                            "archive_conflict",
                            scope.scope,
                            relative,
                            reason="an archived file with the same path already exists",
                        )
                    )
                    continue
                items.append(Item("archived", scope.scope, relative))
        for path in sorted(directory.glob("*.md")):
            relative = path.relative_to(backup).as_posix()
            data = _read_bytes(path)
            if data is None:
                items.append(Item("unreadable", scope.scope, relative, reason="file could not be read"))
                continue
            v1 = _v1_entry(data)
            if v1 is None:
                items.append(Item("unreadable", scope.scope, relative, reason="not a schema-1 entry"))
                continue
            if not ENTRY_ID_RE.fullmatch(v1.id):
                items.append(Item("unreadable", scope.scope, relative, reason="invalid entry id"))
                continue
            ref = format_ref(scope.scope, v1.id)
            kind = _classify(v1)
            if kind == "withdrawn":
                # Register first: the words must stay retired even when the archive copy already exists.
                _record_withdrawn(scope, v1, retired, retired_sources)
                if not _archive(target, scope, v1, data):
                    items.append(
                        Item(
                            "archive_conflict",
                            scope.scope,
                            relative,
                            v1.id,
                            ref,
                            "a withdrawn entry with this id is already archived",
                        )
                    )
                    continue
                items.append(Item(kind, scope.scope, relative, v1.id, ref))
                continue
            if kind != "live":
                items.append(Item(kind, scope.scope, relative, v1.id, ref))
                continue
            entry, reason = _convert(v1, scope, ref in pinned or not pinned.isdisjoint(v1.merged_from))
            if entry is None:
                items.append(Item("oversize", scope.scope, relative, v1.id, ref, reason))
                continue
            status = _write_entry(target, scope, entry)
            if status != "written":
                items.append(
                    Item(
                        status,
                        scope.scope,
                        relative,
                        v1.id,
                        ref,
                        "entry did not survive the schema-2 read-back",
                    )
                )
                continue
            items.append(
                Item(
                    kind,
                    scope.scope,
                    relative,
                    v1.id,
                    ref,
                    sources_truncated=max(0, len(v1.quotes) - MAX_STORED_SOURCES),
                )
            )
    _retire_withdrawn(target, scopes, retired, retired_sources)
    imported = 0
    try:
        baselines = _v1_baselines(backup)
    except MigrationError:
        watermark = "unreadable"
    else:
        imported = import_v1_watermarks(target, baselines) if baselines else 0
        watermark = _copy_watermark(backup, target)
    items.sort(key=lambda item: (item.kind, item.scope, item.ref, item.path))
    complete = watermark != "unreadable" and not any(item.kind in _INCOMPLETE_KINDS for item in items)
    manifest: dict[str, object] = {
        "schema": MANIFEST_SCHEMA,
        "source": str(source),
        "target": str(target),
        "backup": str(backup),
        "watermark": watermark,
        "watermarks_imported": imported,
        "complete": complete,
        "items": [item.payload() for item in items],
        "counts": dict(sorted(Counter(item.kind for item in items).items())),
    }
    atomic_write_owner_only_bytes(
        target / MANIFEST_NAME,
        (json.dumps(manifest, ensure_ascii=True, indent=2, sort_keys=True) + "\n").encode("utf-8"),
        create_parents=True,
    )
    return manifest


def _preflight(source: Path) -> None:
    seen: set[tuple[str, str | None, str]] = set()
    for scope, directory in _scope_of(source):
        if not directory.is_dir():
            continue
        for path in sorted(directory.rglob("*.md")):
            data = _read_bytes(path)
            entry = _v1_entry(data) if data is not None else None
            if entry is None:
                continue
            if path.stem != entry.id or entry.scope != scope.scope or not ENTRY_ID_RE.fullmatch(entry.id):
                raise MigrationError(f"Source identity does not match its path: {path.relative_to(source)}")
            identity = (scope.scope, scope.project_id, entry.id)
            if identity in seen:
                raise MigrationError(f"Duplicate source id: {entry.id}")
            seen.add(identity)
            if _classify(entry) == "live":
                _convert(entry, scope, False)


def migrate(source: Path, target: Path, backup_dir: Path) -> dict[str, object]:
    """Build and verify a private sibling library before one directory rename publishes it."""
    _validate_paths(source, target, backup_dir)
    if not source.is_dir():
        raise MigrationError("The source memory library does not exist.")
    _empty_target(target)
    backup = _backup(source, backup_dir)
    _preflight(backup)
    staging = Path(tempfile.mkdtemp(prefix=f".{target.name}-", dir=target.parent))
    try:
        manifest = _build(source, staging, backup)
        # Validate the whole live library and every deletion registry before publication.
        for scope, directory in _scope_of(staging):
            read_registry(directory, strict=True)
            if directory.is_dir():
                for path in directory.glob("*.md"):
                    read_entry(path, scope=scope.scope, name=path.stem)
        rows = manifest["items"]
        if not isinstance(rows, list):
            raise MigrationError("The staged manifest is invalid")
        if any(isinstance(row, dict) and row.get("kind") in {"write_failed", "verify_failed"} for row in rows):
            raise MigrationError("The staged library failed verification")
        manifest = {**manifest, "target": str(target)}
        atomic_write_owner_only_bytes(
            staging / MANIFEST_NAME,
            (json.dumps(manifest, ensure_ascii=True, indent=2, sort_keys=True) + "\n").encode("utf-8"),
        )
        if manifest["complete"] is not True:
            # Keep diagnostics with the backup; only complete libraries are published.
            atomic_write_owner_only_bytes(
                backup / MANIFEST_NAME,
                (json.dumps(manifest, ensure_ascii=True, indent=2, sort_keys=True) + "\n").encode("utf-8"),
            )
            return manifest
        _empty_target(target)
        os.replace(staging, target)
        return manifest
    finally:
        if staging.exists():
            shutil.rmtree(staging)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Migrate a schema-1 memory library into a new schema-2 library")
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--target", type=Path, required=True)
    parser.add_argument("--backup-dir", type=Path, required=True)
    args = parser.parse_args(argv)
    try:
        bootstrap_runtime(apply_patches=False, setup_telemetry=False, project_root=None)
        manifest = migrate(args.source, args.target, args.backup_dir)
    except MigrationError as error:
        sys.stderr.write(error.message + "\n")
        return 2
    except OSError, MemoryOperationError, MaintenanceError:
        sys.stderr.write("The migration could not complete.\n")
        return 1
    sys.stdout.write(json.dumps(manifest, ensure_ascii=True) + "\n")
    return 0 if manifest.get("complete") is True else 1


if __name__ == "__main__":
    raise SystemExit(main())
