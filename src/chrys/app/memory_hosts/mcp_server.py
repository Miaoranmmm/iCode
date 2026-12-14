# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.

"""Shared stdio memory tools with explicit, isolated host context providers."""

from __future__ import annotations

import argparse
import asyncio
import logging
import sys
from collections.abc import Mapping, Sequence

from mcp.server.lowlevel import Server
from mcp.server.stdio import stdio_server
from mcp.types import CallToolResult, TextContent, Tool

from chrys.app.memory_hosts.context import (
    ANTIGRAVITY_INSTRUCTIONS,
    ANTIGRAVITY_READ_ONLY_INSTRUCTIONS,
    ANTIGRAVITY_READ_ONLY_REASON,
    ANTIGRAVITY_SOURCE_UNAVAILABLE,
    ContextProvider,
    HostPolicyProvider,
    Mode,
    ReadContext,
    VerifiedToolContextProvider,
    WriteContext,
)
from chrys.app.memory_hosts.schemas import (
    DeleteRequest,
    ReadRequest,
    SaveRequest,
    SearchRequest,
    decode_request,
    tool_definitions,
)
from chrys.foundation.platform import get_platform
from chrys.orchestration.startup import bootstrap_runtime
from chrys.service.memory.names import MEMORY_TOOL_NAMES, READ_ONLY_TOOL_NAMES
from chrys.service.memory.operations import MemoryReader, MemoryWriter
from chrys.service.memory.render import render_deleted, render_entry, render_error, render_saved, render_search
from chrys.service.memory.storage.file_store import FileMemoryStore
from chrys.service.memory.storage.store import MemoryOperationError, MemoryStore

logger = logging.getLogger(__name__)


def _result(text: str, *, error: bool = False) -> CallToolResult:
    return CallToolResult(content=[TextContent(type="text", text=text)], isError=error)


class MemoryTools:
    """One dispatch boundary for the SDK and typed in-process tests."""

    def __init__(self, store: MemoryStore, mode: Mode, context: ContextProvider) -> None:
        self.store = store
        self.mode = mode
        self.context = context

    async def _read_context(self, name: str, arguments: object, metadata: Mapping[str, object] | None) -> ReadContext:
        context = self.context
        if isinstance(context, VerifiedToolContextProvider):
            return await context.read_tool_context(name, arguments, metadata)
        return await context.read_context(metadata)

    async def _write_context(self, name: str, arguments: object, metadata: Mapping[str, object] | None) -> WriteContext:
        context = self.context
        if isinstance(context, VerifiedToolContextProvider):
            return await context.write_tool_context(name, arguments, metadata)
        return await context.write_context(metadata)

    def _policy(self) -> tuple[str, str]:
        """The host's own refusal texts, or the Antigravity defaults other hosts share."""
        if isinstance(self.context, HostPolicyProvider):
            return self.context.source_unavailable_message(), self.context.read_only_message()
        return ANTIGRAVITY_SOURCE_UNAVAILABLE, ANTIGRAVITY_READ_ONLY_REASON

    async def call(self, name: str, arguments: object, metadata: Mapping[str, object] | None) -> CallToolResult:
        """Keep claim errors separate from source construction and unexpected failures."""
        source_message, read_only_message = self._policy()
        try:
            if name not in MEMORY_TOOL_NAMES:
                raise MemoryOperationError("memory_invalid_input", f"Unknown memory tool {name!r}.")
            if self.mode == "read-only" and name not in READ_ONLY_TOOL_NAMES:
                return _result("Error: " + read_only_message, error=True)
            request = decode_request(name, arguments)
            if isinstance(request, SaveRequest | DeleteRequest):
                try:
                    context = await self._write_context(name, arguments, metadata)
                except MemoryOperationError as error:
                    if error.kind == "memory_invalid_input":
                        raise MemoryOperationError("memory_store_unavailable", source_message) from error
                    raise
                store = self.store
                if context.before_commit is not None:
                    if not isinstance(store, FileMemoryStore):
                        raise MemoryOperationError("memory_store_unavailable", "This store cannot revalidate commits.")
                    store = FileMemoryStore(store.root, before_commit=context.before_commit)
                writer = MemoryWriter(store, context.writable, "model", host=context.host)
                if isinstance(request, SaveRequest):
                    text = render_saved(await writer.save(request, context.view))
                else:
                    text = render_deleted(
                        await writer.delete(
                            request.ref,
                            request.version,
                            confirm=request.confirm,
                            approval=context.delete_approval,
                            sources=request.sources,
                            view=context.view,
                        )
                    )
            else:
                try:
                    reading = await self._read_context(name, arguments, metadata)
                except MemoryOperationError as error:
                    if error.kind == "memory_invalid_input":
                        raise MemoryOperationError("memory_store_unavailable", source_message) from error
                    raise
                reader = MemoryReader(self.store, reading.scopes)
                if isinstance(request, ReadRequest):
                    text = render_entry(await reader.read(request.ref))
                elif isinstance(request, SearchRequest):
                    text = render_search(await reader.search(request.query, request.scope, request.cursor))
                else:
                    raise MemoryOperationError("memory_invalid_input", "Unhandled memory request.")
            return _result(text)
        except MemoryOperationError as error:
            return _result("Error: " + render_error(error, name), error=True)
        except Exception:
            return _result("Error: Memory operation failed. Try again later.", error=True)


def create_server(
    store: MemoryStore, mode: Mode, context: ContextProvider, *, ticket_argument: str | None = None
) -> Server:
    """Build the shared protocol; no writer exists on a read-only connection."""
    dispatch = MemoryTools(store, mode, context)
    if isinstance(context, HostPolicyProvider):
        instructions = context.instructions(mode)
    elif mode == "read-only":
        instructions = ANTIGRAVITY_READ_ONLY_INSTRUCTIONS
    else:
        instructions = ANTIGRAVITY_INSTRUCTIONS
    server = Server("chrys-memory", instructions=instructions)

    @server.list_tools()
    async def list_tools() -> list[Tool]:
        return tool_definitions(
            writable=mode == "read-write",
            allow_delete=(
                mode == "read-write" and ticket_argument is None and isinstance(context, VerifiedToolContextProvider)
            ),
        )

    @server.call_tool(validate_input=False)
    async def call_tool(name: str, arguments: dict[str, object]) -> CallToolResult:
        if ticket_argument is not None:
            public = dict(arguments)
            ticket = public.pop(ticket_argument, None)
            return await dispatch.call(name, public, {ticket_argument: ticket})
        # Copy custom _meta now; None and an explicitly empty object have different contracts.
        meta = server.request_context.meta
        metadata = None if meta is None else meta.model_dump(by_alias=True, exclude_unset=True)
        return await dispatch.call(name, arguments, metadata)

    return server


async def _run(host: str, mode: Mode) -> None:
    config_dir = get_platform().config_dir
    root = config_dir / "memory-v2"
    provider: ContextProvider
    ticket_argument = None
    if host == "codex":
        from chrys.app.memory_hosts.codex import TICKET_ARGUMENT, CodexProvider

        provider = CodexProvider(root)
        ticket_argument = TICKET_ARGUMENT
    else:
        from chrys.app.memory_hosts.antigravity.provider import AntigravityProvider
        from chrys.app.memory_hosts.antigravity.registry import AntigravityRegistry

        provider = await asyncio.to_thread(AntigravityProvider, AntigravityRegistry(root))
    server = create_server(FileMemoryStore(root), mode, provider, ticket_argument=ticket_argument)
    async with stdio_server() as (reader, writer):
        await server.run(reader, writer, server.create_initialization_options())


def main(argv: Sequence[str] | None = None) -> int:
    """Run only the explicitly selected host and public interactive mode."""
    parser = argparse.ArgumentParser(description="Memory MCP stdio server")
    parser.add_argument("--host", required=True, choices=("antigravity", "codex"))
    parser.add_argument("--mode", required=True, choices=("read-write", "read-only"))
    args = parser.parse_args(argv)
    try:
        bootstrap_runtime(configure_stdio=True, apply_patches=False, setup_telemetry=False, project_root=None)
        asyncio.run(_run(args.host, args.mode))
    except Exception:
        sys.stderr.write("Memory MCP server could not start.\n")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
