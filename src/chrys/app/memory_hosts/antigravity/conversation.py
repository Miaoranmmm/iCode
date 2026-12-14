# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.

"""Anchor one Antigravity tool call in its transcript and collect the sources before it."""

from __future__ import annotations

import json
import os
import re
import time
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import BinaryIO, Protocol, cast

from chrys.app.memory_hosts.context import ANTIGRAVITY_SOURCE_UNAVAILABLE
from chrys.foundation.platform.files import secure_open_regular_binary
from chrys.service.memory.storage.store import MemoryOperationError
from chrys.service.memory.verification import ConversationView, SourceMessage

from .registry import CallTicket, canonical_args_digest

MAX_LINE_BYTES = 16 * 1024 * 1024
# Displayed call arguments are bounded: they describe a step, not carry its payload.
MAX_ARGS = 400
MAX_SEGMENT_BYTES = 128 * 1024 * 1024
# PreToolUse precedes tools/call, but the planner record that holds the call may
# still be appending; an absent anchor is waited for, a wrong one never is.
ANCHOR_WAIT_SECONDS = 2.0
ANCHOR_POLL_SECONDS = 0.02
CALL_TOOL = "call_mcp_tool"

JsonObject = dict[str, object]
_KNOWN_TYPES = frozenset({"USER_INPUT", "PLANNER_RESPONSE", "GENERIC", "SYSTEM_MESSAGE", "ERROR_MESSAGE", "CHECKPOINT"})
_KNOWN_STATUSES = frozenset({"DONE", "ERROR", "RUNNING", "INVALID"})


class AnchorClock(Protocol):
    """The clock an anchor wait reads and sleeps on."""

    def monotonic(self) -> float: ...

    def sleep(self, seconds: float) -> None: ...


@dataclass(frozen=True, slots=True)
class _Active:
    """One record still reachable after every rewind; ``call`` pairs a result with its request."""

    position: int
    step: int
    record: JsonObject
    call: JsonObject | None = None


@dataclass(slots=True)
class _Snapshot:
    active: list[_Active]
    last_checkpoint: int | None = None
    bad: bool = False
    oversized: bool = False


@dataclass(frozen=True, slots=True)
class _Observation:
    signature: tuple[int, int, int, int]
    snapshot: _Snapshot | None


TranscriptSignature = tuple[int, int, int, int]


@dataclass(frozen=True, slots=True)
class AnchoredView:
    """A write view and the exact transcript file identity it was read from."""

    view: ConversationView
    signature: TranscriptSignature


def _source_error() -> MemoryOperationError:
    return MemoryOperationError("memory_store_unavailable", ANTIGRAVITY_SOURCE_UNAVAILABLE)


def _object(value: object) -> JsonObject | None:
    return cast(JsonObject, value) if isinstance(value, dict) else None


def _decode(line: bytes) -> JsonObject | None:
    try:
        return _object(json.loads(line))
    except ValueError, UnicodeError, RecursionError:
        return None


def _lines(handle: BinaryIO, size: int) -> Iterator[tuple[int, bytes | None, int]]:
    """Yield complete lines of the frozen extent, bounding each allocation."""
    remaining = size
    position = 0
    while remaining > 0:
        chunk = handle.readline(min(MAX_LINE_BYTES + 1, remaining))
        if not chunk:
            return
        remaining -= len(chunk)
        if chunk.endswith(b"\n"):
            position += 1
            yield position, None if len(chunk) > MAX_LINE_BYTES else chunk, len(chunk)
            continue
        if not remaining:
            # The writer is mid-append; a line without its newline is not a record yet.
            return
        length = len(chunk)
        ended = False
        while remaining > 0:
            extra = handle.readline(min(64 * 1024, remaining))
            if not extra:
                return
            remaining -= len(extra)
            length += len(extra)
            if extra.endswith(b"\n"):
                ended = True
                break
        if not ended:
            return
        position += 1
        yield position, None, length


def _append(snapshot: _Snapshot, record: JsonObject, position: int, step: int) -> None:
    snapshot.active.append(_Active(position, step, record))
    if record.get("type") == "CHECKPOINT":
        snapshot.last_checkpoint = step


def _rewind(snapshot: _Snapshot, step: int) -> None:
    """Pop every record at or after *step*; the surviving stack owns the checkpoint.

    A popped checkpoint must stop bounding anchors: the branch that reached it
    was replaced, so the records now ahead of the call are the live ones.
    """
    while snapshot.active and snapshot.active[-1].step >= step:
        snapshot.active.pop()
    snapshot.last_checkpoint = next(
        (item.step for item in reversed(snapshot.active) if item.record.get("type") == "CHECKPOINT"),
        None,
    )


def _parse(handle: BinaryIO, size: int) -> _Snapshot:
    snapshot = _Snapshot(active=[])
    total = 0
    pending: tuple[int, int] | None = None
    pending_calls: list[object] = []
    consumed: set[int] = set()
    for position, line, length in _lines(handle, size):
        total += length
        if total > MAX_SEGMENT_BYTES:
            snapshot.oversized = True
            return snapshot
        if line is None:
            snapshot.oversized = True
            return snapshot
        record = _decode(line)
        if record is None:
            snapshot.bad = True
            return snapshot
        record_type = record.get("type")
        status = record.get("status")
        step = record.get("step_index")
        if (
            not isinstance(record_type, str)
            or record_type not in _KNOWN_TYPES
            or not isinstance(status, str)
            or status not in _KNOWN_STATUSES
            or not isinstance(step, int)
            or isinstance(step, bool)
            or step < 0
        ):
            snapshot.bad = True
            return snapshot
        if record_type == "GENERIC":
            if pending is not None and pending[0] < step <= pending[1] and step not in consumed:
                call = _object(pending_calls[step - pending[0] - 1])
                if call is None:
                    snapshot.bad = True
                    return snapshot
                snapshot.active.append(_Active(position, step, record, call))
                consumed.add(step)
                if len(consumed) == pending[1] - pending[0]:
                    pending = None
                    pending_calls = []
                    consumed = set()
                continue
            # A result with no request of its own: the branch it belonged to was abandoned.
            snapshot.bad = True
            return snapshot
        pending = None
        pending_calls = []
        consumed = set()
        if snapshot.active and step <= snapshot.active[-1].step:
            _rewind(snapshot, step)
        _append(snapshot, record, position, step)
        if record_type == "PLANNER_RESPONSE" and status == "DONE":
            calls = record.get("tool_calls")
            if isinstance(calls, list) and calls:
                pending = (step, step + len(calls))
                pending_calls = calls
    return snapshot


def _observe(transcript_path: str, previous: tuple[int, int, int, int] | None) -> _Observation:
    try:
        with secure_open_regular_binary(Path(transcript_path)) as handle:
            info = os.fstat(handle.fileno())
            signature = (info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns)
            if signature == previous:
                return _Observation(signature, None)
            return _Observation(signature, _parse(handle, info.st_size))
    except OSError as error:
        raise _source_error() from error


def _locate(snapshot: _Snapshot, ticket: CallTicket) -> _Active | None:
    """The planner record this call belongs to, or None while that record may still land."""
    if snapshot.oversized or snapshot.bad:
        raise _source_error()
    anchor: _Active | None = None
    for item in reversed(snapshot.active):
        record_type = item.record.get("type")
        if record_type == "GENERIC":
            continue
        if record_type == "PLANNER_RESPONSE" and item.record.get("status") == "DONE":
            anchor = item
        break
    if anchor is None:
        # The newest record is not a finished planner yet; its planner may still be appending.
        return None
    if snapshot.last_checkpoint is not None and anchor.step <= snapshot.last_checkpoint:
        raise _source_error()
    if any(item.step == ticket.step_idx for item in snapshot.active):
        raise _source_error()
    if ticket.step_idx <= anchor.step:
        raise _source_error()
    calls = anchor.record.get("tool_calls")
    if not isinstance(calls, list):
        raise _source_error()
    offset = ticket.step_idx - anchor.step - 1
    if offset >= len(calls):
        return None
    call = _object(calls[offset])
    if call is None:
        raise _source_error()
    name, args = call.get("name"), _object(call.get("args"))
    if name != CALL_TOOL or args is None:
        raise _source_error()
    server, tool, arguments = args.get("ServerName"), args.get("ToolName"), args.get("Arguments")
    if not isinstance(server, str) or not isinstance(tool, str):
        raise _source_error()
    if server != ticket.server_name or tool != ticket.tool_name:
        raise _source_error()
    try:
        digest = canonical_args_digest(arguments)
    except TypeError, ValueError, RecursionError:
        raise _source_error() from None
    if digest != ticket.args_sha256:
        raise _source_error()
    return anchor


def _scan_anchor(
    ticket: CallTicket, *, clock: AnchorClock | None = None
) -> tuple[_Snapshot, _Active, tuple[int, int, int, int]]:
    timer = clock or time
    deadline = timer.monotonic() + ANCHOR_WAIT_SECONDS
    previous: tuple[int, int, int, int] | None = None
    snapshot: _Snapshot | None = None
    while True:
        observation = _observe(ticket.transcript_path, previous)
        previous = observation.signature
        if observation.snapshot is not None:
            snapshot = observation.snapshot
            anchor = _locate(snapshot, ticket)
            if anchor is not None:
                return snapshot, anchor, observation.signature
        if timer.monotonic() >= deadline:
            raise _source_error()
        timer.sleep(ANCHOR_POLL_SECONDS)


_TAG = re.compile(r"<\s*(/?)\s*([A-Za-z_][\w:.-]*)([^<>]*?)>")
_TRAILING_BLOCKS = ("USER_SETTINGS_CHANGE", "ADDITIONAL_METADATA")
_REQUEST_OPEN = "<USER_REQUEST>"
_REQUEST_CLOSE = "</USER_REQUEST>"


def _matching_open(text: str, name: str, closing_start: int) -> int | None:
    depth = 0
    opening: int | None = None
    for match in _TAG.finditer(text, 0, closing_start):
        if match.group(2) != name:
            continue
        if match.group(1):
            depth -= 1
            if depth < 0:
                return None
        elif not match.group(3).rstrip().endswith("/"):
            if depth == 0:
                opening = match.start()
            depth += 1
    return opening if depth == 1 else None


def _strip_trailing_blocks(text: str) -> str | None:
    while True:
        trimmed = text.rstrip()
        for name in _TRAILING_BLOCKS:
            suffix = f"</{name}>"
            if not trimmed.endswith(suffix):
                continue
            start = _matching_open(trimmed, name, len(trimmed) - len(suffix))
            if start is None:
                return None
            text = trimmed[:start]
            break
        else:
            return trimmed


def _user_body(content: object) -> str | None:
    """The request inside Antigravity's outer frame; nested example tags stay part of it."""
    if not isinstance(content, str):
        return None
    text = _strip_trailing_blocks(content)
    if text is None or not text.startswith(_REQUEST_OPEN) or not text.endswith(_REQUEST_CLOSE):
        return None
    depth = 0
    for match in _TAG.finditer(text):
        if match.group(2) != "USER_REQUEST":
            continue
        if match.group(1):
            depth -= 1
            if depth < 0:
                return None
        else:
            depth += 1
    if depth != 0:
        return None
    body = text[len(_REQUEST_OPEN) : -len(_REQUEST_CLOSE)]
    return body if body.strip() else None


def _args_text(value: object) -> str:
    try:
        encoded = json.dumps(value, ensure_ascii=True, separators=(",", ":"))
    except TypeError, ValueError, RecursionError:
        raise _source_error() from None
    return encoded if len(encoded) <= MAX_ARGS else encoded[: MAX_ARGS - 1] + "…"


def _attributes(call: JsonObject) -> tuple[tuple[str, str], ...]:
    name, args = call.get("name"), _object(call.get("args"))
    if not isinstance(name, str) or not name or args is None:
        raise _source_error()
    if name == CALL_TOOL:
        tool, arguments = args.get("ToolName"), args.get("Arguments")
        if not isinstance(tool, str) or not tool:
            raise _source_error()
        return (("tool", tool), ("args", _args_text(arguments)))
    return (("tool", name), ("args", _args_text(args)))


def _utc_timestamp(value: object) -> str | None:
    if not isinstance(value, str):
        return None
    try:
        timestamp = datetime.fromisoformat(value)
        if timestamp.tzinfo is None or timestamp.utcoffset() is None:
            return None
        return timestamp.astimezone(UTC).isoformat().replace("+00:00", "Z")
    except ValueError, OverflowError:
        return None


def _source(item: _Active, session: str) -> SourceMessage | None:
    record = item.record
    record_type = record.get("type")
    item_id = f"step-{item.step}@{item.position}"
    at = _utc_timestamp(record.get("created_at"))
    if record_type == "USER_INPUT":
        if record.get("source") != "USER_EXPLICIT" or record.get("status") in {"ERROR", "INVALID"}:
            return None
        body = _user_body(record.get("content"))
        if body is None:
            return None
        return SourceMessage(session, item.position, (body,), kind="user", item=item_id, at=at)
    if record_type == "PLANNER_RESPONSE":
        if record.get("status") != "DONE":
            return None
        content = record.get("content")
        if not isinstance(content, str) or not content.strip():
            return None
        return SourceMessage(session, item.position, (content,), kind="assistant", item=item_id, at=at)
    if record_type == "GENERIC":
        # Only a finished result is evidence: a RUNNING, INVALID or ERROR one may
        # still change, and a quote must point at what the call really produced.
        if record.get("status") != "DONE" or item.call is None:
            return None
        content = record.get("content")
        if not isinstance(content, str) or not content.strip():
            return None
        return SourceMessage(
            session,
            item.position,
            (content,),
            kind="tool_result",
            item=item_id,
            at=at,
            attributes=_attributes(item.call),
        )
    return None


def _messages(snapshot: _Snapshot, anchor: _Active, session: str) -> tuple[SourceMessage, ...]:
    messages: list[SourceMessage] = []
    for item in snapshot.active:
        if item.step >= anchor.step:
            continue
        source = _source(item, session)
        if source is not None:
            messages.append(source)
    return tuple(messages)


def validate_anchor(ticket: CallTicket, *, clock: AnchorClock | None = None) -> None:
    """Validate this call's source without constructing a write view."""
    _scan_anchor(ticket, clock=clock)


def build_conversation(ticket: CallTicket, *, clock: AnchorClock | None = None) -> ConversationView:
    """Collect only sources strictly before the planner that made this call."""
    return build_anchored_view(ticket, clock=clock).view


def build_anchored_view(ticket: CallTicket, *, clock: AnchorClock | None = None) -> AnchoredView:
    """Collect the sources before this call's planner and the file identity they came from."""
    snapshot, anchor, signature = _scan_anchor(ticket, clock=clock)
    try:
        messages = _messages(snapshot, anchor, ticket.conversation_id)
    except MemoryOperationError:
        raise _source_error() from None
    return AnchoredView(ConversationView(messages=messages, current_session=ticket.conversation_id), signature)


def extract_session_messages(
    records: Sequence[tuple[int, JsonObject]],
    session: str,
) -> tuple[tuple[SourceMessage, ...], tuple[str, ...]]:
    """Replay complete transcript records into verified messages and memory_read refs."""
    snapshot = _Snapshot(active=[])
    pending: tuple[int, int] | None = None
    pending_calls: list[object] = []
    consumed: set[int] = set()
    for position, record in records:
        record_type = record.get("type")
        status = record.get("status")
        step = record.get("step_index")
        if (
            not isinstance(record_type, str)
            or record_type not in _KNOWN_TYPES
            or not isinstance(status, str)
            or status not in _KNOWN_STATUSES
            or not isinstance(step, int)
            or isinstance(step, bool)
            or step < 0
        ):
            continue
        if record_type == "GENERIC":
            if pending is not None and pending[0] < step <= pending[1] and step not in consumed:
                call = _object(pending_calls[step - pending[0] - 1])
                if call is not None:
                    snapshot.active.append(_Active(position, step, record, call))
                consumed.add(step)
                if len(consumed) == pending[1] - pending[0]:
                    pending = None
                    pending_calls = []
                    consumed = set()
            continue
        pending = None
        pending_calls = []
        consumed = set()
        if snapshot.active and step <= snapshot.active[-1].step:
            _rewind(snapshot, step)
        _append(snapshot, record, position, step)
        if record_type == "PLANNER_RESPONSE" and status == "DONE":
            calls = record.get("tool_calls")
            if isinstance(calls, list) and calls:
                pending = (step, step + len(calls))
                pending_calls = calls
    messages: list[SourceMessage] = []
    read_refs: list[str] = []
    seen_refs: set[str] = set()
    for item in snapshot.active:
        source = _source(item, session)
        if source is not None:
            messages.append(source)
        if item.record.get("type") == "PLANNER_RESPONSE" and item.record.get("status") == "DONE":
            calls = item.record.get("tool_calls")
            if isinstance(calls, list):
                for raw_call in calls:
                    call = _object(raw_call)
                    if call is None or call.get("name") != "call_mcp_tool":
                        continue
                    call_args = _object(call.get("args"))
                    if call_args is None or call_args.get("ToolName") != "memory_read":
                        continue
                    tool_args = _object(call_args.get("Arguments"))
                    ref = tool_args.get("ref") if tool_args is not None else None
                    if isinstance(ref, str) and ref and ref not in seen_refs:
                        seen_refs.add(ref)
                        read_refs.append(ref)
    return tuple(messages), tuple(read_refs)


def transcript_signature(transcript_path: str) -> TranscriptSignature:
    """The current identity of one transcript file, read through a no-follow open.

    The caller compares it with the signature its view was built from: a file
    replaced, truncated or appended to after that read no longer holds the
    records the view quotes.
    """
    try:
        with secure_open_regular_binary(Path(transcript_path)) as handle:
            info = os.fstat(handle.fileno())
    except OSError as error:
        raise _source_error() from error
    return (info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns)
