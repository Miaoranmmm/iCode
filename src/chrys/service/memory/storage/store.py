# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.

"""Memory entries and the storage interface every backend implements.

An entry is one remembered requirement in the user's own words. This module
holds the backend-neutral part: the schema with its limits, the scope an entry
lives in, the ``MemoryStore`` protocol and the error kinds callers see. How
entries are laid out, locked and versioned is the backend's business.

``schema: 2`` keeps only what the minimal kernel needs: the rule text, when it
applies, whether it is pinned, and the user messages that support it. There is
no topic, no status and no evidence: a fact the user did not state is not a
memory.
"""

from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from typing import TYPE_CHECKING, Final, Literal, Protocol

if TYPE_CHECKING:
    from collections.abc import Sequence

SCHEMA_VERSION: Final = 2

ScopeName = Literal["project", "global"]
WrittenBy = Literal["model", "user", "extraction"]
ProjectAnchor = Literal["git", "dir"]
MemoryErrorKind = Literal[
    "memory_invalid_input",
    "memory_quote_not_found",
    "memory_source_wrong_session",
    "memory_quote_ambiguous",
    "memory_not_found",
    "memory_version_conflict",
    "memory_full",
    "memory_entry_invalid",
    "memory_store_unavailable",
    "memory_store_busy",
    "memory_registry_unavailable",
]

SCOPE_NAMES: Final[tuple[ScopeName, ...]] = ("project", "global")
WRITERS: Final[tuple[WrittenBy, ...]] = ("model", "user", "extraction")

MAX_TITLE: Final = 80
MAX_APPLIES_WHEN: Final = 200
MAX_BODY: Final = 1500
# MAX_SOURCES is what one request may carry; an entry may store more, because a
# consolidated entry keeps every original source. The stored cap is the anomaly guard.
MAX_SOURCES: Final = 3
MAX_STORED_SOURCES: Final = 12
MAX_QUOTE: Final = 500
MAX_ENTRY_BYTES: Final = 16 * 1024
MAX_ENTRIES_PER_SCOPE: Final = 500
SEARCH_PAGE_SIZE: Final = 10
MAX_SEARCH_TERMS: Final = 8

ENTRY_ID_RE: Final = re.compile(r"[0-9a-f]{12}")
PROJECT_ID_RE: Final = re.compile(r"[0-9a-f]{16}")


class MemoryOperationError(Exception):
    """A memory operation that failed in a way the caller should report; *message* names no absolute path."""

    def __init__(self, kind: MemoryErrorKind, message: str) -> None:
        super().__init__(message)
        self.kind: MemoryErrorKind = kind
        self.message = message


class MemoryInputRejected(MemoryOperationError):
    """A controlled check rejected the caller's input before changing any memory.

    Only the check that owns this guarantee may raise this type. Storage,
    concurrency and unknown failures remain ordinary ``MemoryOperationError``s.
    """


# ---------------------------------------------------------------------------
# Sources: the user's own words
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class UserQuote:
    """One user message fragment an entry rests on.

    *item* is the host's stable message id when it has one; it disambiguates a
    quote that appears in several messages of one session. *session* is
    required: a rule with no conversation behind it is not verifiable, so it
    is not stored.
    """

    text: str
    session: str
    item: str | None = None
    at: str | None = None
    host: str | None = None


# ---------------------------------------------------------------------------
# Entries
# ---------------------------------------------------------------------------


def with_retained_sources(existing: Sequence[UserQuote], incoming: Sequence[UserQuote]) -> tuple[UserQuote, ...]:
    """*existing* quotes first, then *incoming* ones not already stored.

    An update never drops the evidence an entry has already accumulated: a later
    deletion must register every source key the entry rested on, or the same
    words could rebuild it. Going over the stored cap is refused rather than
    silently trimming that history.
    """
    merged = list(existing)
    seen = set(merged)
    for quote in incoming:
        if quote not in seen:
            seen.add(quote)
            merged.append(quote)
    if len(merged) > MAX_STORED_SOURCES:
        raise MemoryInputRejected(
            "memory_invalid_input",
            f"An entry keeps at most {MAX_STORED_SOURCES} sources; save the new information as a new entry instead.",
        )
    return tuple(merged)


@dataclass(frozen=True, slots=True)
class MemoryEntryDraft:
    """An entry before the backend gives it an id and timestamps; its scope comes from the ``MemoryScope``."""

    title: str
    body: str
    written_by: WrittenBy
    applies_when: str | None = None
    sources: tuple[UserQuote, ...] = ()
    pinned: bool = False


@dataclass(frozen=True, slots=True)
class MemoryEntry:
    """A stored entry. Fields mirror the on-disk frontmatter; ``schema`` is always ``SCHEMA_VERSION``."""

    id: str
    scope: ScopeName
    pinned: bool
    title: str
    created: str
    updated: str
    written_by: WrittenBy
    body: str
    applies_when: str | None = None
    sources: tuple[UserQuote, ...] = ()

    @property
    def ref(self) -> str:
        return format_ref(self.scope, self.id)

    def draft(self) -> MemoryEntryDraft:
        """The entry's content without its identity and timestamps."""
        return MemoryEntryDraft(
            title=self.title,
            body=self.body,
            written_by=self.written_by,
            applies_when=self.applies_when,
            sources=self.sources,
            pinned=self.pinned,
        )


@dataclass(frozen=True, slots=True)
class MemoryScope:
    """Which entries an operation sees: the project's (``project_id`` set) or the global ones.

    ``root`` is used only for display; it takes no part in identity or
    versions. ``anchor`` describes whether the id came from a Git repository or
    a plain directory.
    """

    scope: ScopeName
    project_id: str | None = None
    root: str | None = field(default=None, compare=False)
    anchor: ProjectAnchor | None = field(default=None, compare=False)

    def __post_init__(self) -> None:
        if self.scope == "project":
            if self.project_id is None or not PROJECT_ID_RE.fullmatch(self.project_id):
                raise MemoryOperationError("memory_invalid_input", "A project scope needs a 16-character project id.")
        elif self.scope == "global":
            if self.project_id is not None or self.root is not None or self.anchor is not None:
                raise MemoryOperationError("memory_invalid_input", "The global scope has no project.")
        else:
            raise MemoryOperationError("memory_invalid_input", f"Unknown scope {self.scope!r}.")


GLOBAL_SCOPE: Final = MemoryScope("global")


@dataclass(frozen=True, slots=True)
class StoredMemory:
    """An entry and the version token read with it; pass the version back to update or delete it."""

    entry: MemoryEntry
    version: str


@dataclass(frozen=True, slots=True)
class CreateResult:
    """``created`` is ``False`` when an identical entry already existed; ``ref`` and ``version`` are then its."""

    ref: str
    version: str
    created: bool


@dataclass(frozen=True, slots=True)
class MergeResult:
    """The new merged entry, absorbed refs that were retired, and those still on disk."""

    kept_ref: str
    version: str
    deleted: tuple[str, ...]
    remaining: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class CatalogItem:
    """The fields the memory catalog shows for one entry."""

    ref: str
    title: str
    updated: str
    created: str
    pinned: bool = False
    applies_when: str | None = None
    body: str = ""


@dataclass(frozen=True, slots=True)
class UnreadableMemory:
    """A quarantined entry: never shown or searched, only listed and deletable with this ref and version."""

    ref: str
    version: str
    reason: str


@dataclass(frozen=True, slots=True)
class ProjectInfo:
    """A project that has stored memories; ``root`` is ``None`` when its description is missing."""

    project_id: str
    root: str | None


class MemoryStore(Protocol):
    """Where entries live. Sources are verified before an entry gets here; a backend only stores.

    Every method takes the scope it acts in. Errors are ``MemoryOperationError``.
    """

    async def list_entries(self, scope: MemoryScope) -> list[StoredMemory]:
        """Every readable entry, newest ``updated`` first, then by id."""
        ...

    async def get(self, scope: MemoryScope, ref: str) -> StoredMemory: ...

    async def search(
        self, scopes: Sequence[MemoryScope], query: str, cursor: str | None = None
    ) -> tuple[list[StoredMemory], str | None]:
        """One page of matches over the explicitly readable *scopes*, and the next cursor.

        Covered: title, applies_when, body and source text. A non-empty query is
        split into words and an entry matches when it contains at least one;
        entries containing all of them come first. An empty query lists
        everything newest first.
        """
        ...

    async def catalog(self, scope: MemoryScope) -> list[CatalogItem]: ...

    async def create(self, scope: MemoryScope, draft: MemoryEntryDraft) -> CreateResult:
        """Store *draft* with a fresh id and timestamps, or return the identical entry already stored."""
        ...

    async def create_guarded(
        self,
        scope: MemoryScope,
        draft: MemoryEntryDraft,
        other_scopes: Sequence[MemoryScope] = (),
        *,
        host: str = "",
    ) -> CreateResult | None:
        """Create *draft* unless a source it carries was retired in any guarded scope.

        The scopes' locks are taken in a fixed order (global before project)
        and held from the deleted-registry check through the write, so a
        deletion committed concurrently cannot be overtaken by this entry.
        ``None`` means the draft was skipped: one of its source keys is
        registered as deleted. *host* is the source host recorded in those keys.
        """
        ...

    async def update(self, scope: MemoryScope, ref: str, version: str, draft: MemoryEntryDraft) -> str:
        """Replace the entry's content, keeping its id, creation time and accumulated sources.

        The draft's sources are added to the ones the entry already stores; a
        later deletion registers all of them. Returns the new version.
        """
        ...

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
        """Update under the same two-scope locks and source check as ``create_guarded``.

        ``None`` means one of the draft's source keys is retired in a guarded
        scope; the entry is unchanged.
        """
        ...

    async def delete(
        self, scope: MemoryScope, ref: str, version: str, *, keep_copy: bool = False, host: str = ""
    ) -> StoredMemory:
        """Retire the entry if it is still at *version*; the returned entry is the retired one.

        The registry replacement is the commit point: once it lands, ``read``,
        ``search`` and the catalog no longer see the entry. Removing the file
        afterwards is best effort and retried by a later write. *keep_copy*
        belongs to automatic maintenance, which first copies the entry to the
        scope's invisible ``.trash/``.
        """
        ...

    async def delete_duplicate(self, scope: MemoryScope, ref: str, version: str, *, host: str = "") -> StoredMemory:
        """Retire a duplicate only while an equivalent sibling still exists under the scope lock."""
        ...

    async def merge(
        self,
        scope: MemoryScope,
        keep_ref: str,
        keep_version: str,
        others: tuple[tuple[str, str], ...],
        keep_draft: MemoryEntryDraft,
    ) -> MergeResult:
        """Consolidate *others* into the kept entry under one scope lock.

        Every participant's version is checked, the full union of their stored
        sources (within the stored cap) is read back, every replaced file is
        backed up into ``.trash/``, ``keep_ref``'s file is atomically replaced,
        and one registry replacement retires the absorbed ids — the only commit
        point readers observe for those ids. ``keep_ref`` itself stays live, so
        no unreferenced staging id is ever written. Old files are removed
        afterwards.
        """
        ...

    async def unreadable(self, scope: MemoryScope) -> list[UnreadableMemory]: ...

    async def location(self, scope: MemoryScope) -> str | None:
        """Where the scope's entries are kept, for display; ``None`` for a backend with no file layout."""
        ...

    async def list_projects(self) -> list[ProjectInfo]: ...


# ---------------------------------------------------------------------------
# Refs
# ---------------------------------------------------------------------------


def format_ref(scope: ScopeName, name: str) -> str:
    return f"{scope}:{name}"


def parse_ref(ref: str) -> tuple[ScopeName, str]:
    """Split ``project:<name>`` / ``global:<name>``; *name* is an id, or a quarantined file's name."""
    scope, sep, name = ref.partition(":")
    if not sep or scope not in SCOPE_NAMES or not name:
        raise MemoryInputRejected("memory_invalid_input", f"{ref!r} is not a memory ref (project:<id> or global:<id>).")
    return scope, name  # type: ignore[return-value]  # membership checked above


# ---------------------------------------------------------------------------
# Validation and the canonical payload
# ---------------------------------------------------------------------------


def validate_draft(draft: MemoryEntryDraft, *, scope: ScopeName | None = None) -> None:
    """Raise ``memory_invalid_input`` naming every field that breaks the schema."""
    problems = draft_problems(draft, scope=scope)
    if problems:
        raise MemoryInputRejected("memory_invalid_input", "Invalid memory entry: " + "; ".join(problems) + ".")


def draft_problems(draft: MemoryEntryDraft, *, scope: ScopeName | None = None) -> list[str]:
    """Every schema rule *draft* breaks, as short phrases; empty when it is valid."""
    problems: list[str] = []
    if draft.written_by not in WRITERS:
        problems.append(f"written_by must be one of {', '.join(WRITERS)}")
    _check_text(problems, "title", draft.title, MAX_TITLE, required=True, one_line=True)
    _check_text(problems, "applies_when", draft.applies_when, MAX_APPLIES_WHEN)
    _check_text(problems, "body", draft.body, MAX_BODY, required=True)
    if not isinstance(draft.pinned, bool):
        problems.append("pinned must be true or false")
    elif draft.pinned and scope == "global":
        problems.append("only a project entry can be pinned")
    if not draft.sources:
        problems.append("an entry needs the user's words in sources")
    if len(draft.sources) > MAX_STORED_SOURCES:
        problems.append(f"at most {MAX_STORED_SOURCES} sources")
    for index, source in enumerate(draft.sources):
        if not isinstance(source, UserQuote):
            problems.append(f"sources[{index}] must be a user quote")
            continue
        _check_text(problems, f"sources[{index}].text", source.text, MAX_QUOTE, required=True)
        _check_text(problems, f"sources[{index}].session", source.session, None, required=True)
        _check_text(problems, f"sources[{index}].item", source.item, None)
        _check_text(problems, f"sources[{index}].host", source.host, 64)
        _check_at(problems, f"sources[{index}].at", source.at)
    return problems


def is_zoned_timestamp(value: str) -> bool:
    """Whether *value* is an ISO-8601 moment with a time zone (``2026-11-02T08:05:40Z``)."""
    try:
        moment = datetime.fromisoformat(value)
    except ValueError:
        return False
    return moment.tzinfo is not None and moment.utcoffset() is not None


def utc_text(moment: datetime) -> str:
    """*moment* (zoned) in UTC as ``...Z``, with its fraction of a second only when it has one."""
    utc = moment.astimezone(UTC)
    return utc.isoformat(timespec="microseconds" if utc.microsecond else "seconds").replace("+00:00", "Z")


def _check_at(problems: list[str], name: str, value: str | None) -> None:
    # Only the "...Z" form is written, so an entry reads back exactly as it was saved and dedupes against itself.
    if value is not None and not (isinstance(value, str) and value.endswith("Z") and is_zoned_timestamp(value)):
        problems.append(f"{name} must be a UTC timestamp ending in Z")


def _check_text(
    problems: list[str],
    name: str,
    value: str | None,
    limit: int | None,
    *,
    required: bool = False,
    one_line: bool = False,
) -> None:
    if value is None:
        if required:
            problems.append(f"{name} is required")
        return
    if not isinstance(value, str):
        problems.append(f"{name} must be text")
        return
    if required and not value.strip():
        problems.append(f"{name} must not be empty")
    if limit is not None and len(value) > limit:
        problems.append(f"{name} is over {limit} characters")
    if one_line and ("\n" in value or "\r" in value):
        problems.append(f"{name} must be one line")


def payload_key(scope: ScopeName, draft: MemoryEntryDraft) -> str:
    """A canonical serialization of an entry's content; two entries are duplicates when their keys are equal.

    Identity, timestamps, who wrote it and whether it is pinned are left out on
    purpose: the same rule saved again under the same scope finds the entry
    already stored.
    """
    content = asdict(draft)
    for name in ("written_by", "pinned"):
        del content[name]
    return json.dumps({"scope": scope, **content}, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
