# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.

"""The context seam between the shared memory protocol and each host.

A host states which scopes one call may read and which it may write. Nothing
here defaults to global memory: a call that cannot prove its identity gets no
readable scope and no writable target.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal, Protocol, runtime_checkable

if TYPE_CHECKING:
    from chrys.service.memory.operations import DeleteApproval
    from chrys.service.memory.storage.store import MemoryScope
    from chrys.service.memory.verification import ConversationView

Mode = Literal["read-write", "read-only"]

EMPTY_CATALOG = "No saved memories are available for this workspace."
ANTIGRAVITY_SOURCE_UNAVAILABLE = (
    "Antigravity's memory source is unavailable. Submit a new prompt or start a new session before trying again."
)
ANTIGRAVITY_WORKSPACE_UNAVAILABLE = (
    "Antigravity's session workspace is unavailable. Reopen the workspace; the shell cwd is not used as a fallback."
)
ANTIGRAVITY_READ_ONLY_REASON = (
    "Saving or deleting memory needs a host that can verify your words, such as Antigravity. "
    "This connection is read-only."
)
_ANTIGRAVITY_READING = (
    "The SessionStart hook supplies the memory catalog. Call memory_search or memory_read for a fresh view, "
    "and memory_read before relying on an entry."
)
ANTIGRAVITY_INSTRUCTIONS = (
    _ANTIGRAVITY_READING + " When the user asks you to remember something, or states a preference, requirement "
    "or decision that should still guide work after the current change is finished, save it with memory_save, "
    "quoting their exact words. Make each memory_save or memory_delete the last tool call of its message; an "
    "earlier one cannot be verified. When the conversation has no workspace, save a rule that applies everywhere "
    'with scope="global".'
)
ANTIGRAVITY_READ_ONLY_INSTRUCTIONS = (
    _ANTIGRAVITY_READING + " This Antigravity connection is configured read-only. Saving and deleting are "
    "unavailable until the write-verification checks pass."
)


@dataclass(frozen=True, slots=True)
class ReadContext:
    """The scopes one read operation may see; empty when the call has no identity."""

    scopes: tuple[MemoryScope, ...]
    # The host conversation that made the call, when the request proved one.
    session_id: str | None = None


@dataclass(frozen=True, slots=True)
class WriteContext:
    """One frozen source view and the scopes this exact call may write."""

    writable: tuple[MemoryScope, ...]
    view: ConversationView
    # The source host, recorded in every deletion-registry key this call writes.
    host: str = ""
    # Present only when the host approved this exact deletion call.
    delete_approval: DeleteApproval | None = None
    before_commit: Callable[[], None] | None = None


class MemoryContextProvider(Protocol):
    """Resolve one request, without taking model-supplied source locations."""

    async def read_context(self, metadata: Mapping[str, object] | None) -> ReadContext: ...

    async def write_context(self, metadata: Mapping[str, object] | None) -> WriteContext: ...


@runtime_checkable
class VerifiedToolContextProvider(Protocol):
    """Resolve one request together with the exact tool call the host recorded."""

    async def read_tool_context(
        self, tool_name: str, arguments: object, metadata: Mapping[str, object] | None
    ) -> ReadContext: ...

    async def write_tool_context(
        self, tool_name: str, arguments: object, metadata: Mapping[str, object] | None
    ) -> WriteContext: ...


@runtime_checkable
class HostPolicyProvider(Protocol):
    """Host-specific wording and mode policy for one memory connection."""

    def instructions(self, mode: Mode) -> str: ...

    def source_unavailable_message(self) -> str: ...

    def read_only_message(self) -> str: ...


ContextProvider = MemoryContextProvider | VerifiedToolContextProvider
