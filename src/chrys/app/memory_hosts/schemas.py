# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.

"""Strict public memory schemas and typed decoding of model arguments.

The front end offers four tools: search, read, save and delete. Reads never
write. A delete carries an explicit confirmation flag and the entry version
the caller read; the host's tool-call approval is the other half of the
authorization.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from mcp.types import Tool

from chrys.service.memory.operations import SaveRequest, SearchScope
from chrys.service.memory.storage.store import (
    MAX_APPLIES_WHEN,
    MAX_BODY,
    MAX_SOURCES,
    MAX_TITLE,
    MemoryInputRejected,
    MemoryOperationError,
)
from chrys.service.memory.verification import QuoteClaim

_REF_DESCRIPTION = "Copy the complete ref returned by a tool, including its project: or global: prefix."
_SOURCE_DESCRIPTION = (
    "The user's words. Copy one continuous fragment of one user message verbatim: no edits, no joining across "
    "messages, at most 500 characters."
)
_ITEM_DESCRIPTION = (
    "The message id shown by the material or by memory_read. Set it only when the same words appear in several "
    "messages of the session."
)
_PINNED_DESCRIPTION = (
    "Pin the entry so the catalog always shows its summary. Only a project entry can be pinned; use it for a "
    "rule that must not be missed."
)
_UPDATE_DESCRIPTION = (
    "Omit ref and version to create. For an update submit the complete entry and pass the version returned by "
    "memory_read unchanged; the scope cannot change. Changing title, body or applies_when needs sources with at least one quote verified in the current conversation. Only a pin-only update may omit sources."
)

SEARCH_DESCRIPTION = (
    "Find entries by words in their title, applies_when, text or quoted user words. An empty query lists "
    "entries newest first."
)
READ_DESCRIPTION = "Read one memory entry in full: its text and the user's words behind it. Read before relying on it."
SAVE_DESCRIPTION = (
    "Save a lasting preference, requirement or decision the user stated that later conversations will need. "
    "Save when the user asks you to remember something. Quote their words verbatim. Do not save task progress, "
    "to-dos, one-off instructions, facts already stated in reference files, or your own analysis. To change an "
    "entry, pass its ref and version."
)
DELETE_DESCRIPTION = (
    "Delete a memory entry permanently, only when the user explicitly asks for it. Pass the version returned by "
    "memory_read, confirm=true and sources quoting the user's deletion request verbatim. Deleting records the entry id and its source messages so the same rule is "
    "not rebuilt by background extraction."
)


def _string(description: str | None = None, *, limit: int | None = None, minimum: int | None = None) -> dict[str, Any]:
    schema: dict[str, Any] = {"type": "string"}
    if description is not None:
        schema["description"] = description
    if limit is not None:
        schema["maxLength"] = limit
    if minimum is not None:
        schema["minLength"] = minimum
    return schema


def _object(properties: dict[str, Any], required: tuple[str, ...] = ()) -> dict[str, Any]:
    return {"type": "object", "properties": properties, "required": list(required), "additionalProperties": False}


def _source_schema() -> dict[str, Any]:
    return _object(
        {
            "text": _string(_SOURCE_DESCRIPTION, limit=500, minimum=1),
            "session": _string("Optional full session id. Omit to use the current conversation."),
            "item": _string(_ITEM_DESCRIPTION),
        },
        ("text",),
    )


def _save_schema() -> dict[str, Any]:
    schema = _object(
        {
            "title": {
                **_string('State the conclusion itself, not "about X".', limit=MAX_TITLE, minimum=1),
                "not": {"pattern": r"[\r\n]"},
            },
            "body": _string(
                "The rule and the conditions under which it holds; keep it short.", limit=MAX_BODY, minimum=1
            ),
            "applies_when": _string(
                'When to look at this entry: which task, files or situation. Omit rather than write "always".',
                limit=MAX_APPLIES_WHEN,
            ),
            "scope": {
                "type": "string",
                "enum": ["project", "global"],
                "default": "project",
                "description": (
                    "Default project. Use global only when the user explicitly said it applies across projects; "
                    '"from now on" alone does not.'
                ),
            },
            "sources": {
                "type": "array",
                "items": _source_schema(),
                "minItems": 1,
                "maxItems": MAX_SOURCES,
            },
            "pinned": {"type": "boolean", "description": _PINNED_DESCRIPTION},
            "ref": _string(_UPDATE_DESCRIPTION),
            "version": _string(_UPDATE_DESCRIPTION),
        },
        ("title", "body"),
    )
    schema["dependentRequired"] = {"ref": ["version"], "version": ["ref"]}
    return schema


def tool_definitions(*, writable: bool, allow_delete: bool = True) -> list[Tool]:
    """Fresh schema objects prevent a caller from mutating later listings."""
    tools = [
        Tool(
            name="memory_search",
            description=SEARCH_DESCRIPTION,
            inputSchema=_object(
                {
                    "query": _string(),
                    "scope": {"type": "string", "enum": ["project", "global", "all"], "default": "all"},
                    "cursor": _string(),
                },
                ("query",),
            ),
        ),
        Tool(
            name="memory_read",
            description=READ_DESCRIPTION,
            inputSchema=_object({"ref": _string(_REF_DESCRIPTION)}, ("ref",)),
        ),
    ]
    if writable:
        tools.append(Tool(name="memory_save", description=SAVE_DESCRIPTION, inputSchema=_save_schema()))
        if allow_delete:
            tools.append(
                Tool(
                    name="memory_delete",
                    description=DELETE_DESCRIPTION,
                    inputSchema=_object(
                        {
                            "ref": _string(_REF_DESCRIPTION),
                            "version": _string("The version returned by memory_read."),
                            "sources": {
                                "type": "array",
                                "items": _source_schema(),
                                "minItems": 1,
                                "maxItems": MAX_SOURCES,
                            },
                            "confirm": {
                                "const": True,
                                "type": "boolean",
                                "description": "Set true only when the user explicitly asked for permanent deletion.",
                            },
                        },
                        ("ref", "version", "confirm"),
                    ),
                )
            )
    return tools


# ---------------------------------------------------------------------------
# Typed requests
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class SearchRequest:
    query: str
    scope: SearchScope = "all"
    cursor: str | None = None


@dataclass(frozen=True, slots=True)
class ReadRequest:
    ref: str


@dataclass(frozen=True, slots=True)
class DeleteRequest:
    ref: str
    version: str
    confirm: bool
    sources: tuple[QuoteClaim, ...] | None = None


Request = SearchRequest | ReadRequest | SaveRequest | DeleteRequest


def decode_request(name: str, arguments: object) -> Request:
    """Map one tool call to a typed request; unknown names and fields are rejected."""
    fields = _fields(arguments)
    if name == "memory_search":
        allowed = {"query", "scope", "cursor"}
        _reject_unknown(fields, allowed)
        query = _text(fields, "query", required=True)
        scope = fields.get("scope", "all")
        if scope not in ("project", "global", "all"):
            raise _invalid("scope must be project, global or all")
        return SearchRequest(query=query, scope=scope, cursor=_optional_text(fields, "cursor"))
    if name == "memory_read":
        _reject_unknown(fields, {"ref"})
        return ReadRequest(ref=_text(fields, "ref", required=True))
    if name == "memory_save":
        return _save_request(fields)
    if name == "memory_delete":
        _reject_unknown(fields, {"ref", "version", "confirm", "sources"})
        confirm = fields.get("confirm")
        if confirm is not True:
            raise _invalid("Deleting memory needs confirm=true")
        return DeleteRequest(
            ref=_text(fields, "ref", required=True),
            version=_text(fields, "version", required=True),
            confirm=True,
            sources=_sources(fields),
        )
    raise MemoryOperationError("memory_invalid_input", f"Unknown memory tool {name!r}.")


def _save_request(fields: dict[str, Any]) -> SaveRequest:
    _reject_unknown(fields, {"title", "body", "applies_when", "scope", "sources", "pinned", "ref", "version"})
    scope = fields.get("scope")
    if scope is not None and scope not in ("project", "global"):
        raise _invalid("scope must be project or global")
    pinned = fields.get("pinned")
    if pinned is not None and not isinstance(pinned, bool):
        raise _invalid("pinned must be true or false")
    sources = _sources(fields)
    title = _text(fields, "title", required=True)
    body = _text(fields, "body", required=True)
    applies_when = _optional_text(fields, "applies_when")
    ref = _optional_text(fields, "ref")
    version = _optional_text(fields, "version")
    # Validation happens before any host context is resolved: a rejected argument never reads a source.
    if not title.strip():
        raise _invalid("title must not be empty")
    if "\n" in title or "\r" in title:
        raise _invalid("title must be one line")
    if len(title) > MAX_TITLE:
        raise _invalid(f"title is over {MAX_TITLE} characters")
    if not body.strip():
        raise _invalid("body must not be empty")
    if len(body) > MAX_BODY:
        raise _invalid(f"body is over {MAX_BODY} characters")
    if applies_when is not None and len(applies_when) > MAX_APPLIES_WHEN:
        raise _invalid(f"applies_when is over {MAX_APPLIES_WHEN} characters")
    if ref is not None and version is None:
        raise _invalid("ref needs version")
    if version is not None and ref is None:
        raise _invalid("version needs ref")
    return SaveRequest(
        title=title,
        body=body,
        applies_when=applies_when,
        scope=scope,
        sources=sources,
        pinned=pinned,
        ref=ref,
        version=version,
    )


def _sources(fields: dict[str, Any]) -> tuple[QuoteClaim, ...] | None:
    sources: tuple[QuoteClaim, ...] | None = None
    if "sources" in fields:
        raw = fields["sources"]
        if not isinstance(raw, list) or not raw:
            raise _invalid("sources must be a nonempty array")
        if len(raw) > MAX_SOURCES:
            raise _invalid(f"sources must contain at most {MAX_SOURCES} quotes")
        sources = tuple(_claim(index, value) for index, value in enumerate(raw))
    return sources


def _claim(index: int, value: object) -> QuoteClaim:
    if not isinstance(value, dict):
        raise _invalid(f"sources[{index}] must be an object")
    unknown = set(value) - {"text", "session", "item"}
    if unknown:
        raise _invalid(f"sources[{index}] has an unknown field {min(unknown)!r}")
    text = value.get("text")
    session = value.get("session")
    item = value.get("item")
    if not isinstance(text, str) or not text:
        raise _invalid(f"sources[{index}].text must be non-empty text")
    if "session" in value and (not isinstance(session, str) or not session):
        raise _invalid(f"sources[{index}].session must be non-empty text")
    if item is not None and (not isinstance(item, str) or not item):
        raise _invalid(f"sources[{index}].item must be non-empty text when given")
    return QuoteClaim(field=f"sources[{index}]", text=text, session=session, item=item)


def _fields(arguments: object) -> dict[str, Any]:
    if not isinstance(arguments, dict):
        raise _invalid("Arguments must be an object")
    return arguments


def _reject_unknown(fields: dict[str, Any], allowed: set[str]) -> None:
    unknown = set(fields) - allowed
    if unknown:
        raise _invalid(f"Unknown argument {min(unknown)!r}")


def _text(fields: dict[str, Any], name: str, *, required: bool = False) -> str:
    value = fields.get(name)
    if value is None:
        if required:
            raise _invalid(f"{name} is required")
        return ""
    if not isinstance(value, str):
        raise _invalid(f"{name} must be text")
    return value


def _optional_text(fields: dict[str, Any], name: str) -> str | None:
    value = fields.get(name)
    if value is None:
        return None
    if not isinstance(value, str):
        raise _invalid(f"{name} must be text")
    return value


def _invalid(message: str) -> MemoryInputRejected:
    return MemoryInputRejected("memory_invalid_input", f"Invalid memory input: {message}.")
