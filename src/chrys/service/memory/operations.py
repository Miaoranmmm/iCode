# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.

"""Host-independent memory reads, verified writes and their structured results.

Permissions are explicit. A reader is built with the scopes this call may
read; with none it returns empty pages: there is no implicit global scope. A
writer is built with the scopes this call may write, and a save or delete
outside them is refused.

The front end has four operations: search, read (which never writes), save and
delete. Deleting keeps the entry-version check and needs an explicit delete
intent; the host's tool-call approval is the other half of the authorization.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from chrys.service.memory.storage.file_store import update_fits
from chrys.service.memory.storage.store import (
    GLOBAL_SCOPE,
    MAX_APPLIES_WHEN,
    MAX_BODY,
    MAX_SOURCES,
    MAX_TITLE,
    SCOPE_NAMES,
    CatalogItem,
    MemoryEntry,
    MemoryEntryDraft,
    MemoryInputRejected,
    MemoryOperationError,
    MemoryScope,
    MemoryStore,
    ScopeName,
    StoredMemory,
    UserQuote,
    WrittenBy,
    parse_ref,
    with_retained_sources,
)
from chrys.service.memory.verification import (
    ConversationView,
    QuoteClaim,
    SourceVerificationError,
    has_new_evidence,
    verify_quotes,
)

SearchScope = Literal["project", "global", "all"]


@dataclass(frozen=True, slots=True)
class CatalogSnapshot:
    """One read of the permitted project and global catalogs."""

    project: tuple[CatalogItem, ...]
    global_: tuple[CatalogItem, ...]


@dataclass(frozen=True, slots=True)
class SearchPage:
    """A page of matches and the backend's opaque continuation token."""

    query: str
    entries: tuple[StoredMemory, ...]
    next_cursor: str | None


@dataclass(frozen=True, slots=True)
class SaveRequest:
    """The memory_save arguments; omitted sources differ from an empty list."""

    title: str
    body: str
    applies_when: str | None = None
    scope: ScopeName | None = None
    sources: tuple[QuoteClaim, ...] | None = None
    pinned: bool | None = None
    ref: str | None = None
    version: str | None = None


@dataclass(frozen=True, slots=True)
class SaveOutcome:
    """The submitted content and committed identity, without a competing reread."""

    ref: str
    version: str
    status: Literal["created", "existing", "updated"]
    title: str
    applies_when: str | None
    sources: tuple[UserQuote, ...]
    pinned: bool = False


@dataclass(frozen=True, slots=True)
class DeleteOutcome:
    """The identity and title of the entry just deleted."""

    ref: str
    title: str


@dataclass(frozen=True, slots=True)
class DeleteApproval:
    """A host-issued approval bound to one exact deletion call.

    *ticket* is the host's identity for the call (for Antigravity, its consumed
    single-use call ticket). The model cannot mint one: a connection whose host
    cannot issue a ticket has no delete tool and no way to delete.
    """

    ref: str
    version: str
    ticket: str
    user_confirmed: bool = False

    def covers(self, ref: str, version: str) -> bool:
        return bool(self.ticket) and self.ref == ref and self.version == version


class MemoryReader:
    """Read memories within an explicit set of allowed scopes; never expose a write."""

    def __init__(
        self,
        store: MemoryStore,
        scopes: Sequence[MemoryScope] = (),
        *,
        project_root: Path | None = None,
    ) -> None:
        del project_root  # Kept for callers that still pass it; reads need no project path.
        self._store = store
        self._scopes = tuple(scopes)

    @property
    def scopes(self) -> tuple[MemoryScope, ...]:
        return self._scopes

    @property
    def project(self) -> MemoryScope | None:
        return next((scope for scope in self._scopes if scope.scope == "project"), None)

    async def read(self, ref: str) -> StoredMemory:
        scope = _scope_for_ref(ref, self._scopes, permission="read")
        if scope is None:
            raise MemoryInputRejected("memory_not_found", f"No memory entry {ref}.")
        return await self._store.get(scope, ref)

    async def search(self, query: str, scope: SearchScope = "all", cursor: str | None = None) -> SearchPage:
        permitted = self._select(scope)
        if not permitted:
            return SearchPage(query=query, entries=(), next_cursor=None)
        entries, next_cursor = await self._store.search(permitted, query, cursor)
        return SearchPage(query=query, entries=tuple(entries), next_cursor=next_cursor)

    async def catalog(self) -> CatalogSnapshot:
        project = self.project
        project_items = () if project is None else tuple(await self._store.catalog(project))
        global_items = tuple(await self._store.catalog(GLOBAL_SCOPE)) if GLOBAL_SCOPE in self._scopes else ()
        return CatalogSnapshot(project=project_items, global_=global_items)

    def _select(self, scope: SearchScope) -> tuple[MemoryScope, ...]:
        if scope == "all":
            return self._scopes
        if scope == "global":
            return (GLOBAL_SCOPE,) if GLOBAL_SCOPE in self._scopes else ()
        if scope == "project":
            return tuple(item for item in self._scopes if item.scope == "project")
        raise MemoryInputRejected("memory_invalid_input", "Search scope must be project, global or all.")


class MemoryWriter:
    """Verify the user's words before committing a complete memory draft."""

    def __init__(
        self,
        store: MemoryStore,
        writable: Sequence[MemoryScope] = (),
        written_by: WrittenBy = "model",
        *,
        host: str = "",
    ) -> None:
        for scope in writable:
            if scope.scope not in SCOPE_NAMES:
                raise MemoryInputRejected("memory_invalid_input", f"Unknown writable scope {scope.scope!r}.")
        if written_by not in ("model", "user", "extraction"):
            raise MemoryInputRejected("memory_invalid_input", "Unknown memory writer.")
        self._store = store
        self._writable = tuple(writable)
        self._written_by = written_by
        self._host = host

    @property
    def writable(self) -> tuple[MemoryScope, ...]:
        return self._writable

    def _other_scopes(self, target: MemoryScope) -> tuple[MemoryScope, ...]:
        return tuple(scope for scope in self._writable if scope != target)

    async def save(self, request: SaveRequest, view: ConversationView) -> SaveOutcome:
        _validate_request(request, view)
        target = self._target_for(request)
        if request.ref is None:
            draft = await self._new_draft(request, view)
            result = await self._store.create_guarded(target, draft, self._other_scopes(target), host=self._host)
            if result is None:
                raise MemoryOperationError(
                    "memory_store_unavailable", "These words were deleted from this scope; nothing was saved."
                )
            return SaveOutcome(
                ref=result.ref,
                version=result.version,
                status="created" if result.created else "existing",
                title=draft.title,
                applies_when=draft.applies_when,
                sources=draft.sources,
                pinned=draft.pinned,
            )
        if request.version is None:
            raise MemoryInputRejected("memory_invalid_input", "Updating an entry needs version.")
        current = await self._store.get(target, request.ref)
        _check_version(request.ref, current.version, request.version)
        draft = await self._updated_draft(request, view, current.entry)
        version = await self._store.update_guarded(
            target, request.ref, request.version, draft, self._other_scopes(target), host=self._host
        )
        if version is None:
            raise MemoryOperationError(
                "memory_store_unavailable", "These words were deleted from this scope; nothing was saved."
            )
        return SaveOutcome(
            ref=request.ref,
            version=version,
            status="updated",
            title=draft.title,
            applies_when=draft.applies_when,
            sources=draft.sources,
            pinned=draft.pinned,
        )

    async def delete(
        self,
        ref: str,
        version: str,
        *,
        confirm: bool,
        keep_copy: bool = False,
        approval: DeleteApproval | None = None,
        sources: tuple[QuoteClaim, ...] | None = None,
        view: ConversationView | None = None,
    ) -> DeleteOutcome:
        if confirm is not True:
            raise MemoryInputRejected(
                "memory_invalid_input",
                "Deleting memory needs an explicit delete intent; ask the user before removing an entry.",
            )
        if approval is None or not approval.covers(ref, version):
            raise MemoryInputRejected(
                "memory_invalid_input",
                "Deleting memory needs an approval issued by the host for this exact entry and version.",
            )
        if not approval.user_confirmed:
            if not sources or view is None:
                raise MemoryInputRejected(
                    "memory_invalid_input", "Deleting memory needs the user's deletion request in sources."
                )
            verify_quotes(sources, view)
        target = _scope_for_ref(ref, self._writable, permission="write")
        if target is None:
            raise MemoryInputRejected("memory_not_found", f"No writable memory entry {ref}.")
        current = await self._store.get(target, ref)
        _check_version(ref, current.version, version)
        deleted = await self._store.delete(target, ref, version, keep_copy=keep_copy, host=self._host)
        return DeleteOutcome(ref=ref, title=deleted.entry.title)

    def _target_for(self, request: SaveRequest) -> MemoryScope:
        if not self._writable:
            raise MemoryOperationError("memory_store_unavailable", "This connection has no writable memory scope.")
        if request.ref is not None:
            target = _scope_for_ref(request.ref, self._writable, permission="write")
            if target is None:
                raise MemoryInputRejected("memory_not_found", f"No writable memory entry {request.ref}.")
            return target
        if request.scope is not None:
            target = next((scope for scope in self._writable if scope.scope == request.scope), None)
            if target is None:
                raise MemoryInputRejected(
                    "memory_invalid_input", f"This connection cannot write {request.scope} memory."
                )
            return target
        project = next((scope for scope in self._writable if scope.scope == "project"), None)
        if project is None:
            # Without a workspace there is no implicit target: global memory must be asked for by name.
            raise MemoryInputRejected(
                "memory_invalid_input", 'A save without a project workspace needs scope="global".'
            )
        return project

    async def _new_draft(self, request: SaveRequest, view: ConversationView) -> MemoryEntryDraft:
        if request.sources is None:
            raise MemoryInputRejected("memory_invalid_input", "A new memory entry needs the user's words in sources.")
        sources = verify_quotes(request.sources, view)
        return MemoryEntryDraft(
            title=request.title,
            body=request.body,
            written_by=self._written_by,
            applies_when=request.applies_when,
            sources=sources,
            pinned=bool(request.pinned),
        )

    async def _updated_draft(
        self, request: SaveRequest, view: ConversationView, current: MemoryEntry
    ) -> MemoryEntryDraft:
        semantic_change = (request.title, request.body, request.applies_when) != (
            current.title,
            current.body,
            current.applies_when,
        )
        if semantic_change and not request.sources:
            raise MemoryInputRejected(
                "memory_invalid_input", "Changing memory content needs current user words in sources."
            )
        sources = current.sources
        if request.sources is not None:
            newly: list[UserQuote] = []
            verified = verify_quotes(request.sources, view, stored=current.sources, newly_verified=newly)
            if semantic_change and not has_new_evidence(newly, current.sources):
                raise MemoryInputRejected(
                    "memory_invalid_input", "Changing memory content needs current user words in sources."
                )
            sources = with_retained_sources(current.sources, verified)
        pinned = current.pinned if request.pinned is None else request.pinned
        draft = MemoryEntryDraft(
            title=request.title,
            body=request.body,
            written_by=self._written_by,
            applies_when=request.applies_when,
            sources=sources,
            pinned=pinned,
        )
        if len(sources) > MAX_SOURCES and not update_fits(current, draft):
            raise MemoryInputRejected(
                "memory_invalid_input",
                "This entry's sources are full; save the new information as a new entry instead.",
            )
        return draft


def scope_for_ref(ref: str, scopes: Sequence[MemoryScope]) -> MemoryScope | None:
    """The permitted scope *ref* names, or ``None``: never fall back to another scope."""
    name, _ = parse_ref(ref)
    return next((scope for scope in scopes if scope.scope == name), None)


def _scope_for_ref(ref: str, scopes: Sequence[MemoryScope], *, permission: str = "read") -> MemoryScope | None:
    del permission  # Read and write share one refusal: an unpermitted ref must not disclose another scope.
    return scope_for_ref(ref, scopes)


def _validate_request(request: SaveRequest, view: ConversationView) -> None:
    problems: list[str] = []
    _text_problems(problems, "title", request.title, MAX_TITLE, required=True)
    if "\n" in request.title or "\r" in request.title:
        problems.append("title must be one line")
    _text_problems(problems, "body", request.body, MAX_BODY, required=True)
    _text_problems(problems, "applies_when", request.applies_when, MAX_APPLIES_WHEN)
    if request.scope is not None and request.scope not in SCOPE_NAMES:
        problems.append("scope must be project or global")
    if request.pinned is not None and not isinstance(request.pinned, bool):
        problems.append("pinned must be true or false")
    if request.ref is None and request.version is not None:
        problems.append("version needs ref")
    if request.ref is not None:
        if request.version is None:
            problems.append("ref needs version")
        try:
            ref_scope, _ = parse_ref(request.ref)
        except MemoryOperationError as error:
            problems.append(error.message)
        else:
            if request.scope is not None and request.scope != ref_scope:
                problems.append("scope must match ref; an entry's scope cannot change")
    if request.sources is not None:
        if not request.sources:
            problems.append("sources must be omitted or contain at least one quote")
        elif len(request.sources) > MAX_SOURCES:
            problems.append(f"sources must contain at most {MAX_SOURCES} quotes")
        if view.current_session is None:
            problems.extend(
                f"{claim.field}.session is required in batch mode" for claim in request.sources if not claim.session
            )
    _raise_invalid(problems)


def _text_problems(problems: list[str], name: str, value: str | None, limit: int, *, required: bool = False) -> None:
    if value is None:
        if required:
            problems.append(f"{name} is required")
    else:
        if required and not value.strip():
            problems.append(f"{name} must not be empty")
        if len(value) > limit:
            problems.append(f"{name} is over {limit} characters")


def _raise_invalid(problems: list[str]) -> None:
    if problems:
        raise MemoryInputRejected("memory_invalid_input", "Invalid memory input: " + "; ".join(problems) + ".")


def _check_version(ref: str, actual: str, expected: str) -> None:
    if actual != expected:
        raise MemoryOperationError(
            "memory_version_conflict",
            f"{ref} changed since it was read (now version {actual}); read it again before changing it.",
        )


__all__ = [
    "CatalogSnapshot",
    "DeleteApproval",
    "DeleteOutcome",
    "MemoryReader",
    "MemoryWriter",
    "SaveOutcome",
    "SaveRequest",
    "SearchPage",
    "SearchScope",
    "SourceVerificationError",
    "scope_for_ref",
]
