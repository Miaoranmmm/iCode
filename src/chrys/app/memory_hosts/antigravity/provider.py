# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.

"""Freeze each Antigravity call's ticket and source before any context is built."""

from __future__ import annotations

import asyncio
import os
import re
from collections.abc import Mapping
from dataclasses import dataclass
from functools import partial

from chrys.app.memory_hosts.antigravity.conversation import (
    TranscriptSignature,
    build_anchored_view,
    transcript_signature,
    validate_anchor,
)
from chrys.app.memory_hosts.antigravity.registry import (
    AntigravityRegistry,
    CallTicket,
    canonical_args_digest,
    is_antigravity_process,
)
from chrys.app.memory_hosts.context import (
    ANTIGRAVITY_INSTRUCTIONS,
    ANTIGRAVITY_READ_ONLY_INSTRUCTIONS,
    ANTIGRAVITY_READ_ONLY_REASON,
    ANTIGRAVITY_SOURCE_UNAVAILABLE,
    ANTIGRAVITY_WORKSPACE_UNAVAILABLE,
    Mode,
    ReadContext,
    WriteContext,
)
from chrys.app.memory_hosts.host_process import (
    HostKey,
    ProcessTree,
    SystemProcessTree,
    find_host_matching,
    verify_host_matching,
)
from chrys.service.memory.operations import DeleteApproval
from chrys.service.memory.project import bind_project
from chrys.service.memory.storage.store import GLOBAL_SCOPE, MemoryOperationError, MemoryScope

_HOST = "antigravity"
_CONVERSATION = "antigravity.google/conversation_id"
_ROOT_CONVERSATION = "antigravity.google/root_conversation_id"
_ARTIFACTS_DIR = "antigravity.google/artifacts_dir"
_STEP = re.compile(r"0|[1-9][0-9]*\Z")


@dataclass(frozen=True, slots=True)
class _Call:
    """The metadata one request proved, before anything touches the filesystem."""

    conversation_id: str
    root_conversation_id: str
    artifacts_dir: str
    step_idx: int

    @property
    def key(self) -> tuple[str, int]:
        return self.conversation_id, self.step_idx


def _source_error() -> MemoryOperationError:
    return MemoryOperationError("memory_store_unavailable", ANTIGRAVITY_SOURCE_UNAVAILABLE)


def _workspace_error() -> MemoryOperationError:
    return MemoryOperationError("memory_store_unavailable", ANTIGRAVITY_WORKSPACE_UNAVAILABLE)


def _text(metadata: Mapping[str, object], key: str) -> str:
    value = metadata.get(key)
    if not isinstance(value, str) or not value:
        raise _source_error()
    return value


def _step_index(metadata: Mapping[str, object]) -> int:
    token = metadata.get("progressToken")
    if not isinstance(token, str):
        raise _source_error()
    prefix, separator, suffix = token.rpartition(":")
    if not separator or not prefix or _STEP.fullmatch(suffix) is None:
        raise _source_error()
    return int(suffix)


def _delete_approval(ticket: CallTicket, tool_name: str, arguments: object) -> DeleteApproval | None:
    """The host-issued half of a deletion: a consumed ticket bound to this exact call.

    The ticket's argument digest was checked against *arguments* by
    ``consume_ticket``; this only names the ref and version that digest covers.
    """
    if tool_name != "memory_delete":
        return None
    if not isinstance(arguments, dict):
        raise _source_error()
    ref, version = arguments.get("ref"), arguments.get("version")
    if not isinstance(ref, str) or not ref or not isinstance(version, str) or not version:
        raise _source_error()
    token = (
        f"{ticket.host.pid}:{ticket.host.started_us}:{ticket.conversation_id}:{ticket.step_idx}:{ticket.args_sha256}"
    )
    return DeleteApproval(ref=ref, version=version, ticket=token)


class AntigravityProvider:
    """Use one startup HostKey and one single-use ticket per request.

    Construction probes the process tree and prunes dead host directories; async
    callers run it in a thread.
    """

    def __init__(self, registry: AntigravityRegistry, tree: ProcessTree | None = None) -> None:
        self.registry = registry
        self.tree = SystemProcessTree() if tree is None else tree
        self.host: HostKey | None = find_host_matching(self.tree, matches=is_antigravity_process)
        self.registry.prune_dead_hosts(self.tree, self.host)
        self._in_flight: set[tuple[str, int]] = set()

    def instructions(self, mode: Mode) -> str:
        return ANTIGRAVITY_READ_ONLY_INSTRUCTIONS if mode == "read-only" else ANTIGRAVITY_INSTRUCTIONS

    def source_unavailable_message(self) -> str:
        return ANTIGRAVITY_SOURCE_UNAVAILABLE

    def read_only_message(self) -> str:
        return ANTIGRAVITY_READ_ONLY_REASON

    def _admit(self, metadata: Mapping[str, object] | None, *, writing: bool) -> ReadContext | _Call:
        """The synchronous admission gate: nothing here touches the filesystem or awaits."""
        if metadata is None:
            if writing:
                raise _source_error()
            # No identity, no readable scope: the reader never falls back to global memory.
            return ReadContext(())
        call = _Call(
            _text(metadata, _CONVERSATION),
            _text(metadata, _ROOT_CONVERSATION),
            _text(metadata, _ARTIFACTS_DIR),
            _step_index(metadata),
        )
        if self.host is None:
            raise _source_error()
        if writing and call.conversation_id != call.root_conversation_id:
            raise _source_error()
        if call.key in self._in_flight:
            raise _source_error()
        self._in_flight.add(call.key)
        return call

    def _consume(self, call: _Call, tool_name: str, arguments: object) -> CallTicket:
        host = self.host
        if host is None:
            raise _source_error()
        try:
            digest = canonical_args_digest(arguments)
        except TypeError, ValueError, RecursionError:
            raise _source_error() from None
        return self.registry.consume_ticket(
            self.tree,
            host,
            conversation_id=call.conversation_id,
            step_idx=call.step_idx,
            tool_name=tool_name,
            args_sha256=digest,
            artifacts_dir=call.artifacts_dir,
        )

    def _project(self, ticket: CallTicket) -> MemoryScope | None:
        directory = ticket.project_dir
        if directory is None:
            # Only a host ticket that explicitly authorized a no-project session
            # may use global memory; an absent workspace is never silently global.
            if ticket.allow_global_without_project:
                return None
            raise _workspace_error()
        if not os.path.isabs(directory) or not os.path.isdir(directory):
            raise _workspace_error()
        try:
            return bind_project(directory)
        except MemoryOperationError, OSError:
            # A failed binding is an unavailable workspace, never a global fallback.
            raise _workspace_error() from None

    def _recheck(self, ticket: CallTicket) -> None:
        host = self.host
        if host is None or not verify_host_matching(self.tree, host, matches=is_antigravity_process):
            raise _source_error()
        if ticket.project_dir is not None and not os.path.isdir(ticket.project_dir):
            raise _workspace_error()

    def _confirm_transcript(self, ticket: CallTicket, signature: TranscriptSignature) -> None:
        """A view only holds while the file it came from is the same file, unchanged.

        The anchor wait and the recheck take time; a rewind or truncation in
        that window leaves the view quoting a branch that no longer exists.
        """
        if transcript_signature(ticket.transcript_path) != signature:
            raise _source_error()

    def _confirm_write(self, ticket: CallTicket, signature: TranscriptSignature, project: MemoryScope | None) -> None:
        self._recheck(ticket)
        rebound = self._project(ticket)
        if (rebound.project_id if rebound else None) != (project.project_id if project else None):
            raise _workspace_error()
        self._confirm_transcript(ticket, signature)

    def _read(self, call: _Call, tool_name: str, arguments: object) -> ReadContext:
        ticket = self._consume(call, tool_name, arguments)
        project = self._project(ticket)
        validate_anchor(ticket)
        self._recheck(ticket)
        scopes = (GLOBAL_SCOPE,) if project is None else (project, GLOBAL_SCOPE)
        return ReadContext(scopes, session_id=ticket.conversation_id)

    def _write(self, call: _Call, tool_name: str, arguments: object) -> WriteContext:
        ticket = self._consume(call, tool_name, arguments)
        project = self._project(ticket)
        try:
            anchored = build_anchored_view(ticket)
        except MemoryOperationError as error:
            if error.kind == "memory_invalid_input":
                raise _source_error() from error
            raise
        self._recheck(ticket)
        self._confirm_transcript(ticket, anchored.signature)
        writable = (GLOBAL_SCOPE,) if project is None else (project, GLOBAL_SCOPE)
        approval = _delete_approval(ticket, tool_name, arguments)
        return WriteContext(
            writable,
            anchored.view,
            host=_HOST,
            delete_approval=approval,
            before_commit=partial(self._confirm_write, ticket, anchored.signature, project),
        )

    async def read_tool_context(
        self, tool_name: str, arguments: object, metadata: Mapping[str, object] | None
    ) -> ReadContext:
        """Metadata-bearing reads prove the same anchor as writes."""
        admitted = self._admit(metadata, writing=False)
        if isinstance(admitted, ReadContext):
            return admitted
        try:
            return await asyncio.to_thread(self._read, admitted, tool_name, arguments)
        finally:
            self._in_flight.discard(admitted.key)

    async def write_tool_context(
        self, tool_name: str, arguments: object, metadata: Mapping[str, object] | None
    ) -> WriteContext:
        """The view, project and session all come from the exact call this request proved."""
        admitted = self._admit(metadata, writing=True)
        if isinstance(admitted, ReadContext):
            raise _source_error()
        try:
            return await asyncio.to_thread(self._write, admitted, tool_name, arguments)
        finally:
            self._in_flight.discard(admitted.key)
