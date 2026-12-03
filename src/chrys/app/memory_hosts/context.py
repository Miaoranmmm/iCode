# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.

"""The context seam between the shared memory protocol and each host."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal, Protocol, runtime_checkable

if TYPE_CHECKING:
    from chrys.service.memory.storage.store import MemoryScope
    from chrys.service.memory.tuning import MemoryTuning
    from chrys.service.memory.verification import ConversationView

Mode = Literal["read-write", "read-only"]

SOURCE_UNAVAILABLE = (
    "Claude Code's memory source is unavailable. Submit a new prompt or start a new session before trying again."
)
READ_ONLY_REASON = (
    "Saving or deleting memory needs a host that can verify your words, such as Claude Code. "
    "This connection is read-only."
)
EMPTY_CATALOG = "No saved memories are available for this workspace."
CODEX_INSTRUCTIONS = (
    "This connection is read-only because it cannot verify the user's words. At the start of a conversation, "
    "call memory_catalog before relying on saved memories. Read relevant entries with memory_read. "
    "Saving and deleting memories are unavailable here; use Claude Code for changes."
)
_READING = (
    "The hook supplies the memory catalog. Call memory_catalog if you need a fresh listing, "
    "and memory_read before relying on an entry."
)
# Where Claude Code's own auto-memory is turned off, this sentence is the only
# place the model learns where a remembered item goes.
CLAUDE_INSTRUCTIONS = (
    _READING + " When the user asks you to remember something, or states a preference, requirement or "
    "decision that should still guide work after the current change is finished, save it with memory_save, "
    "quoting their exact words. Make each memory_save, memory_forget or memory_withdraw the last tool call of "
    "its message; an earlier one cannot be verified."
)
CLAUDE_READ_ONLY_INSTRUCTIONS = (
    _READING + " This Claude Code connection is configured read-only. Saving and deleting are "
    "unavailable until the write-verification checks pass."
)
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
    "The SessionStart hook supplies the memory catalog. Call memory_catalog if you need a fresh listing, "
    "and memory_read before relying on an entry."
)
ANTIGRAVITY_INSTRUCTIONS = (
    _ANTIGRAVITY_READING + " On a resumed or long conversation, and after saving a change, refresh the listing "
    "with memory_catalog before relying on it. When the user asks you to remember something, or states a "
    "preference, requirement or decision that should still guide work after the current change is finished, "
    "save it with memory_save, quoting their exact words. Make each memory_save, memory_forget or "
    "memory_withdraw the last tool call of its message; an earlier one cannot be verified. When the "
    'conversation has no workspace, save a rule that applies everywhere with scope="global".'
)
ANTIGRAVITY_READ_ONLY_INSTRUCTIONS = (
    _ANTIGRAVITY_READING + " On a resumed or long conversation, refresh the listing with memory_catalog before "
    "relying on it. This Antigravity connection is configured read-only. Saving and deleting are unavailable "
    "until the write-verification checks pass."
)


@dataclass(frozen=True, slots=True)
class ReadContext:
    """The project visible to one read operation; global scope is always available."""

    project: MemoryScope | None
    # The host conversation that made the call, when the request proved one.
    session_id: str | None = None


@dataclass(frozen=True, slots=True)
class WriteContext:
    """One frozen source view and the project belonging to that same source."""

    project: MemoryScope | None
    view: ConversationView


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


def apply_guidance_strength(text: str, tuning: MemoryTuning) -> str:
    """Drop the read-first sentence where the active tuning only describes entries."""
    if tuning.guidance_strength != "describe":
        return text
    return text.replace("Read relevant entries with memory_read. ", "").replace(
        ", and memory_read before relying on an entry.", "."
    )
