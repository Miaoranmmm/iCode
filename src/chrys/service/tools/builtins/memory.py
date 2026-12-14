# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.

"""Native conversation tools backed by the shared memory operations."""

from __future__ import annotations

import asyncio
import hashlib
import logging
import os
from typing import TYPE_CHECKING, Annotated

from chrys.foundation.tool_approval import USER_APPROVAL_KEY, UserToolApproval, declare_requires_user_approval
from chrys.kernel import FunctionInvocationContext, tool
from chrys.service.memory.operations import DeleteApproval, MemoryReader, MemoryWriter, SaveRequest
from chrys.service.memory.project import bind_project
from chrys.service.memory.render import (
    render_catalog,
    render_deleted,
    render_entry,
    render_error,
    render_saved,
    render_search,
)
from chrys.service.memory.storage.file_store import FileMemoryStore
from chrys.service.memory.storage.store import GLOBAL_SCOPE, MemoryOperationError
from chrys.service.memory.verification import ConversationView, QuoteClaim
from chrys.service.session.memory_sources import (
    ICODE_MEMORY_HOST,
    LIVE_USER_MESSAGES_KEY,
    MEMORY_CATALOG_PREFIX,
    memory_root,
    source_dialogue,
)
from chrys.service.tools.result_metadata import tool_error

if TYPE_CHECKING:
    from chrys.kernel import FunctionTool
    from chrys.service.memory.storage.store import MemoryScope

logger = logging.getLogger(__name__)


class NativeMemoryTools:
    def __init__(self, store: FileMemoryStore, project: MemoryScope, session_id: str) -> None:
        self.session_id = session_id
        root_id = hashlib.sha256(os.fsencode(store.root)).hexdigest()[:16]
        self.catalog_name = f"{MEMORY_CATALOG_PREFIX}{root_id}.{project.project_id}"
        self.reader = MemoryReader(store, (project, GLOBAL_SCOPE))
        self.writer = MemoryWriter(store, (project, GLOBAL_SCOPE), host=ICODE_MEMORY_HOST)

    def tools(self) -> list[FunctionTool]:
        delete = self.delete
        declare_requires_user_approval(delete)
        return [self.read, self.search, self.save, delete]

    async def catalog(self) -> str | None:
        try:
            return render_catalog(await self.reader.catalog())
        except MemoryOperationError, OSError:
            logger.warning("Native memory catalog unavailable", exc_info=True)
            return None

    @tool(name="memory_read")
    async def read(self, ref: Annotated[str, "Memory reference from the catalog or search"]) -> str:
        """Read a saved memory and its current version."""
        try:
            return render_entry(await self.reader.read(ref))
        except MemoryOperationError as error:
            return tool_error(error.kind, render_error(error, "memory_read"))

    @tool(name="memory_search")
    async def search(
        self,
        query: Annotated[str, "Words to search in saved memories"],
        cursor: Annotated[str | None, "Continuation cursor from a previous search"] = None,
    ) -> str:
        """Search the memories authorized for this workspace."""
        try:
            return render_search(await self.reader.search(query, cursor=cursor))
        except MemoryOperationError as error:
            return tool_error(error.kind, render_error(error, "memory_search"))

    @tool(name="memory_save")
    async def save(
        self,
        title: Annotated[str, "Short title of the rule or decision"],
        body: Annotated[str, "What to remember"],
        quote: Annotated[str, "An exact excerpt from a user message in this conversation"],
        context: FunctionInvocationContext,
        applies_when: Annotated[str | None, "When this rule applies"] = None,
        ref: Annotated[str | None, "Existing memory reference when updating"] = None,
        version: Annotated[str | None, "Current version when updating"] = None,
        item: Annotated[str | None, "User message id when the quote is ambiguous"] = None,
    ) -> str:
        """Save or update a project memory supported by the user's own words."""
        if context.session is None:
            return tool_error("memory_invalid_input", "This call has no active conversation.")
        prior = context.session.state.get("chrys_history", {}).get("messages", ())
        live = context.session.state.get(LIVE_USER_MESSAGES_KEY, ())
        messages = source_dialogue(self.session_id, [*prior, *live])
        view = ConversationView(messages, self.session_id, ICODE_MEMORY_HOST)
        try:
            result = await self.writer.save(
                SaveRequest(
                    title,
                    body,
                    applies_when,
                    "project",
                    sources=(QuoteClaim("quote", quote, item=item),),
                    ref=ref,
                    version=version,
                ),
                view,
            )
            return render_saved(result)
        except MemoryOperationError as error:
            return tool_error(error.kind, render_error(error, "memory_save"))

    @tool(name="memory_delete")
    async def delete(
        self,
        ref: Annotated[str, "Memory reference to delete"],
        version: Annotated[str, "Exact current version from memory_read"],
        context: FunctionInvocationContext,
    ) -> str:
        """Forget a saved memory after the user approves this exact deletion."""
        grant = context.metadata.pop(USER_APPROVAL_KEY, None)
        if not isinstance(grant, UserToolApproval) or dict(grant.arguments) != {"ref": ref, "version": version}:
            return tool_error("memory_invalid_input", "Deletion needs one-time approval of this entry and version.")
        try:
            result = await self.writer.delete(
                ref, version, confirm=True, approval=DeleteApproval(ref, version, grant.request_id, user_confirmed=True)
            )
            return render_deleted(result)
        except MemoryOperationError as error:
            return tool_error(error.kind, render_error(error, "memory_delete"))


async def bind_native_memory(cwd: str, override: str, session_id: str) -> NativeMemoryTools | None:
    try:
        project = await asyncio.to_thread(bind_project, cwd)
        return NativeMemoryTools(FileMemoryStore(memory_root(override)), project, session_id)
    except MemoryOperationError, OSError, ValueError:
        logger.warning("Native memory unavailable for this workspace", exc_info=True)
        return None
