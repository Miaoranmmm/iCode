# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.

"""Antigravity transcripts anchor one call and offer only the sources before it."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import pytest

from chrys.app.memory_hosts.antigravity import conversation
from chrys.app.memory_hosts.antigravity.conversation import build_conversation, validate_anchor
from chrys.app.memory_hosts.antigravity.registry import CallTicket, canonical_args_digest
from chrys.app.memory_hosts.context import ANTIGRAVITY_SOURCE_UNAVAILABLE
from chrys.app.memory_hosts.host_process import HostKey
from chrys.service.memory.storage.store import MemoryOperationError
from chrys.service.memory.verification import SourceVerificationError, ToolResultClaim, verify_evidence

SESSION = "11111111-1111-4111-8111-111111111111"
SERVER = "chrys-memory_memory"


def user(step: int, text: str, *, source: str = "USER_EXPLICIT") -> dict[str, object]:
    return {
        "step_index": step,
        "source": source,
        "type": "USER_INPUT",
        "status": "DONE",
        "content": f"<USER_REQUEST>\n{text}\n</USER_REQUEST>",
    }


def planner(
    step: int,
    calls: tuple[dict[str, object], ...] = (),
    *,
    content: str | None = None,
    status: str = "DONE",
    thinking: str | None = None,
) -> dict[str, object]:
    record: dict[str, object] = {
        "step_index": step,
        "source": "MODEL",
        "type": "PLANNER_RESPONSE",
        "status": status,
        "tool_calls": list(calls),
    }
    if content is not None:
        record["content"] = content
    if thinking is not None:
        record["thinking"] = thinking
    return record


def generic(step: int, content: str, *, status: str = "DONE") -> dict[str, object]:
    return {"step_index": step, "source": "MODEL", "type": "GENERIC", "status": status, "content": content}


def host_message(step: int, record_type: str, content: str) -> dict[str, object]:
    return {"step_index": step, "source": "SYSTEM", "type": record_type, "status": "DONE", "content": content}


def call(
    tool: str = "memory_read",
    arguments: object | None = None,
    *,
    server: str = SERVER,
    name: str = "call_mcp_tool",
) -> dict[str, object]:
    if name == "call_mcp_tool":
        return {"name": name, "args": {"ServerName": server, "ToolName": tool, "Arguments": arguments or {}}}
    return {"name": name, "args": arguments or {}}


def write_rows(path: Path, rows: list[dict[str, object]]) -> None:
    path.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8")


def append_rows(path: Path, rows: list[dict[str, object]]) -> None:
    with path.open("a", encoding="utf-8") as handle:
        handle.write("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows))


def ticket(
    path: Path,
    artifacts: Path,
    step: int,
    *,
    tool: str = "memory_read",
    arguments: object | None = None,
    session: str = SESSION,
    root: str | None = None,
    project: str | None = None,
    server: str = SERVER,
) -> CallTicket:
    return CallTicket(
        HostKey(20, 1_700_000),
        session,
        root or session,
        str(artifacts),
        str(path),
        project,
        step,
        server,
        tool,
        canonical_args_digest(arguments or {}),
    )


@dataclass(frozen=True, slots=True)
class Transcript:
    artifacts: Path
    path: Path


@pytest.fixture
def transcript(tmp_path: Path) -> Transcript:
    artifacts = tmp_path / "artifacts"
    path = artifacts / ".system_generated" / "logs" / "transcript_full.jsonl"
    path.parent.mkdir(parents=True)
    return Transcript(artifacts, path)


def _assert_source_failure(callable_: object) -> None:
    with pytest.raises(MemoryOperationError) as failure:
        callable_()
    assert failure.value.kind == "memory_store_unavailable"
    assert failure.value.message == ANTIGRAVITY_SOURCE_UNAVAILABLE


def test_user_frame_keeps_nested_examples_and_strips_only_trailing_host_blocks(transcript: Transcript) -> None:
    body = (
        "<USER_REQUEST>\nRemember <USER_REQUEST>example</USER_REQUEST> and\n"
        "<ADDITIONAL_METADATA>quoted</ADDITIONAL_METADATA> stays.\n</USER_REQUEST>\n"
        "<ADDITIONAL_METADATA>\nThe current local time is: 2026-12-03T10:00:00+08:00.\n</ADDITIONAL_METADATA>\n"
        "<USER_SETTINGS_CHANGE>\nThe user changed a setting.\n</USER_SETTINGS_CHANGE>"
    )
    write_rows(
        transcript.path,
        [
            {"step_index": 0, "source": "USER_EXPLICIT", "type": "USER_INPUT", "status": "DONE", "content": body},
            planner(1, (call(),)),
        ],
    )
    view = build_conversation(ticket(transcript.path, transcript.artifacts, 2))
    assert len(view.messages) == 1
    assert view.messages[0].fragments == (
        (
            "\nRemember <USER_REQUEST>example</USER_REQUEST> and\n"
            "<ADDITIONAL_METADATA>quoted</ADDITIONAL_METADATA> stays.\n"
        ),
    )
    assert view.messages[0].item == "step-0@1"


@pytest.mark.parametrize(
    "content",
    [
        "<USER_REQUEST>\n\n</USER_REQUEST>",
        "Remember this without a frame.",
        "<USER_REQUEST>unbalanced",
        "<USER_REQUEST>a</USER_REQUEST> trailing words",
        "<ADDITIONAL_METADATA>orphan</ADDITIONAL_METADATA>",
        None,
    ],
)
def test_an_empty_or_unframed_user_record_is_skipped(transcript: Transcript, content: object) -> None:
    write_rows(
        transcript.path,
        [
            {"step_index": 0, "source": "USER_EXPLICIT", "type": "USER_INPUT", "status": "DONE", "content": content},
            planner(1, (call(),)),
        ],
    )
    assert build_conversation(ticket(transcript.path, transcript.artifacts, 2)).messages == ()


def test_only_a_finished_tail_planner_can_anchor_this_call(transcript: Transcript) -> None:
    rows = [user(0, "Remember the formatter."), planner(1, (call(), call(tool="memory_save")))]
    write_rows(transcript.path, rows)
    first = ticket(transcript.path, transcript.artifacts, 2, arguments={})
    second = ticket(transcript.path, transcript.artifacts, 3, tool="memory_save", arguments={})
    assert len(build_conversation(first).messages) == 1
    assert len(build_conversation(second).messages) == 1

    # A different tool, a different argument object, and an already answered slot never anchor.
    _assert_source_failure(
        lambda: validate_anchor(ticket(transcript.path, transcript.artifacts, 2, tool="memory_save"))
    )
    _assert_source_failure(
        lambda: validate_anchor(ticket(transcript.path, transcript.artifacts, 2, arguments={"ref": "global:1"}))
    )
    append_rows(transcript.path, [generic(2, "answered")])
    _assert_source_failure(lambda: validate_anchor(first))


def test_a_planner_that_is_not_finished_or_not_the_tail_never_anchors(transcript: Transcript) -> None:
    write_rows(transcript.path, [user(0, "words"), planner(1, (call(),), status="ERROR")])
    _assert_source_failure(lambda: validate_anchor(ticket(transcript.path, transcript.artifacts, 2)))
    write_rows(transcript.path, [user(0, "words"), planner(1, (call(),)), user(2, "new turn")])
    _assert_source_failure(lambda: validate_anchor(ticket(transcript.path, transcript.artifacts, 3)))


def test_parallel_siblings_land_out_of_order_without_a_rewind_and_never_become_sources(
    transcript: Transcript,
) -> None:
    write_rows(
        transcript.path,
        [
            user(0, "Remember the formatter."),
            planner(1, (call(), call(tool="memory_save"), call(tool="memory_forget"))),
            generic(3, "third"),
            generic(2, "second"),
        ],
    )
    for step in (2, 3):
        _assert_source_failure(lambda step=step: validate_anchor(ticket(transcript.path, transcript.artifacts, step)))
    view = build_conversation(ticket(transcript.path, transcript.artifacts, 4, tool="memory_forget"))
    assert [message.kind for message in view.messages] == ["user"]


def test_a_completed_parallel_sibling_is_accepted_for_the_next_call(transcript: Transcript) -> None:
    write_rows(
        transcript.path,
        [
            user(0, "Remember the formatter."),
            planner(1, (call(), call(tool="memory_save"), call(tool="memory_forget"))),
            generic(2, "Formatter is configured here."),
        ],
    )
    # The answered sibling slot is not this call's, so this call still anchors.
    view = build_conversation(ticket(transcript.path, transcript.artifacts, 3, tool="memory_save"))
    assert [message.kind for message in view.messages] == ["user"]
    assert view.messages[0].item == "step-0@1"
    # The sibling that already landed can no longer be the current call.
    _assert_source_failure(lambda: validate_anchor(ticket(transcript.path, transcript.artifacts, 2)))


@pytest.mark.parametrize("status", ["RUNNING", "INVALID", "ERROR", "DONE"])
def test_only_a_finished_tool_result_is_offered_as_evidence(transcript: Transcript, status: str) -> None:
    write_rows(
        transcript.path,
        [
            user(0, "Read the file."),
            planner(1, (call(),)),
            generic(2, "Formatter is configured here.", status=status),
            planner(3, (call(tool="memory_save", arguments={}),)),
        ],
    )
    view = build_conversation(ticket(transcript.path, transcript.artifacts, 4, tool="memory_save"))
    kinds = [message.kind for message in view.messages]
    assert kinds == (["user", "tool_result"] if status == "DONE" else ["user"])


@pytest.mark.parametrize("status", ["ERROR", "INVALID", "DONE"])
def test_a_user_record_with_an_unusable_status_is_not_a_source(transcript: Transcript, status: str) -> None:
    write_rows(
        transcript.path,
        [
            {**user(0, "Remember the formatter."), "status": status},
            planner(1, (call(),)),
        ],
    )
    view = build_conversation(ticket(transcript.path, transcript.artifacts, 2))
    assert [message.kind for message in view.messages] == (["user"] if status == "DONE" else [])


def test_rewind_pops_the_old_branch_and_reused_steps_keep_physical_item_identity(transcript: Transcript) -> None:
    write_rows(
        transcript.path,
        [
            user(0, "Remember the formatter."),
            planner(1, (call(),)),
            generic(2, "Calling the tool."),
            user(0, "Remember the linter instead."),
            planner(1, (call(arguments={"ref": "global:1"}),)),
        ],
    )
    view = build_conversation(ticket(transcript.path, transcript.artifacts, 2, arguments={"ref": "global:1"}))
    assert len(view.messages) == 1
    message = view.messages[0]
    assert message.fragments == ("\nRemember the linter instead.\n",)
    assert message.item == "step-0@4"


def test_a_rewind_past_the_checkpoint_clears_it(transcript: Transcript) -> None:
    write_rows(
        transcript.path,
        [
            user(0, "First attempt."),
            host_message(1, "CHECKPOINT", "compaction summary"),
            planner(2, (call(),)),
            user(0, "Remember the linter instead."),
            planner(1, (call(tool="memory_save", arguments={}),)),
        ],
    )
    # The checkpoint belonged to the branch this rewind replaced, so the live
    # planner after it may anchor again.
    view = build_conversation(ticket(transcript.path, transcript.artifacts, 2, tool="memory_save"))
    assert [message.kind for message in view.messages] == ["user"]
    assert view.messages[0].fragments == ("\nRemember the linter instead.\n",)
    assert view.messages[0].item == "step-0@4"


def test_an_empty_result_is_paired_but_never_offered_as_evidence(transcript: Transcript) -> None:
    write_rows(
        transcript.path,
        [
            user(0, "Read it."),
            planner(1, (call(), call())),
            generic(2, ""),
        ],
    )
    view = build_conversation(ticket(transcript.path, transcript.artifacts, 3))
    assert [message.kind for message in view.messages] == ["user"]
    assert view.messages[0].item == "step-0@1"


def test_zero_tool_answers_stay_assistant_sources_and_open_no_generic_slot(transcript: Transcript) -> None:
    write_rows(
        transcript.path,
        [
            user(0, "What next?"),
            planner(1, content="Do this next."),
            user(2, "Remember it."),
            planner(3, (call(tool="memory_save"),), thinking="private reasoning"),
        ],
    )
    view = build_conversation(ticket(transcript.path, transcript.artifacts, 4, tool="memory_save"))
    assert [message.kind for message in view.messages] == ["user", "assistant", "user"]
    assert view.messages[1].fragments == ("Do this next.",)


def test_host_records_and_errored_planners_are_never_sources(transcript: Transcript) -> None:
    write_rows(
        transcript.path,
        [
            user(0, "First words."),
            planner(1, content="Planning."),
            host_message(2, "SYSTEM_MESSAGE", "system note"),
            host_message(3, "CHECKPOINT", "compaction summary"),
            host_message(4, "ERROR_MESSAGE", "provider failed"),
            planner(5, (call(),), status="ERROR"),
            user(6, "Second words."),
            planner(7, (call(tool="memory_save"),)),
        ],
    )
    view = build_conversation(ticket(transcript.path, transcript.artifacts, 8, tool="memory_save"))
    assert [message.kind for message in view.messages] == ["user", "assistant", "user"]
    assert view.messages[-1].fragments == ("\nSecond words.\n",)


async def test_call_tool_results_carry_the_real_tool_and_arguments_and_memory_reads_are_not_evidence(
    transcript: Transcript,
) -> None:
    read_arguments = {"ref": "global:123456789abc"}
    write_rows(
        transcript.path,
        [
            user(0, "Read the formatter memory."),
            planner(1, (call(arguments=read_arguments),)),
            generic(2, "Saved rule text."),
            planner(3, content="Done reading."),
            planner(4, (call(tool="memory_save", arguments={"type": "intent"}),)),
        ],
    )
    view = build_conversation(
        ticket(transcript.path, transcript.artifacts, 5, tool="memory_save", arguments={"type": "intent"})
    )
    assert [message.kind for message in view.messages] == ["user", "tool_result", "assistant"]
    result = view.messages[1]
    assert result.attributes == (("tool", "memory_read"), ("args", '{"ref":"global:123456789abc"}'))
    with pytest.raises(SourceVerificationError):
        await verify_evidence(
            [ToolResultClaim("Saved rule text.", session=SESSION)],
            view,
            project=None,
            project_root=transcript.artifacts,
        )


async def test_a_plain_tool_result_is_quotable_evidence_with_its_tool_attributes(transcript: Transcript) -> None:
    write_rows(
        transcript.path,
        [
            user(0, "Read the file."),
            planner(1, (call(name="read_file", arguments={"Path": "notes.txt"}),)),
            generic(2, "Formatter is configured here."),
            planner(3, (call(tool="memory_save", arguments={}),)),
        ],
    )
    view = build_conversation(ticket(transcript.path, transcript.artifacts, 4, tool="memory_save"))
    assert view.messages[1].attributes == (("tool", "read_file"), ("args", '{"Path":"notes.txt"}'))
    verified = await verify_evidence(
        [ToolResultClaim("Formatter is configured here.", session=SESSION)],
        view,
        project=None,
        project_root=transcript.artifacts,
    )
    assert verified[0].tool == "read_file"


def test_oversized_lines_and_segments_fail_closed(transcript: Transcript, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(conversation, "MAX_SEGMENT_BYTES", 200)
    write_rows(transcript.path, [user(0, "words"), planner(1, (call(),))])
    _assert_source_failure(lambda: build_conversation(ticket(transcript.path, transcript.artifacts, 2)))

    monkeypatch.setattr(conversation, "MAX_SEGMENT_BYTES", 1024 * 1024 * 1024)
    monkeypatch.setattr(conversation, "MAX_LINE_BYTES", 64)
    _assert_source_failure(lambda: build_conversation(ticket(transcript.path, transcript.artifacts, 2)))


def test_bad_json_and_a_duplicate_result_slot_fail_closed(transcript: Transcript) -> None:
    write_rows(transcript.path, [user(0, "words"), planner(1, (call(),))])
    with transcript.path.open("a", encoding="utf-8") as handle:
        handle.write("{not json}\n")
    _assert_source_failure(lambda: build_conversation(ticket(transcript.path, transcript.artifacts, 2)))

    write_rows(transcript.path, [planner(1, (call(),)), generic(2, "first"), generic(2, "again")])
    _assert_source_failure(lambda: build_conversation(ticket(transcript.path, transcript.artifacts, 2)))


def test_a_trailing_partial_line_is_not_a_record(transcript: Transcript) -> None:
    write_rows(transcript.path, [user(0, "words"), planner(1, (call(),))])
    with transcript.path.open("a", encoding="utf-8") as handle:
        handle.write('{"step_index": 2, "type": "GENERIC"')
    assert len(build_conversation(ticket(transcript.path, transcript.artifacts, 2)).messages) == 1


class _AppendingClock:
    """Append the missing planner on the first sleep; the file only changes once."""

    def __init__(self, path: Path, rows: list[dict[str, object]]) -> None:
        self.path = path
        self.rows = rows
        self.now = 0.0
        self.sleeps = 0

    def monotonic(self) -> float:
        return self.now

    def sleep(self, seconds: float) -> None:
        self.sleeps += 1
        self.now += seconds
        if self.rows:
            append_rows(self.path, self.rows)
            self.rows = []


def test_an_absent_anchor_is_waited_for_and_a_rewritten_file_is_rescanned(
    transcript: Transcript, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(conversation, "ANCHOR_WAIT_SECONDS", 1.0)
    write_rows(transcript.path, [user(0, "words")])
    clock = _AppendingClock(transcript.path, [planner(1, (call(),))])
    view = build_conversation(ticket(transcript.path, transcript.artifacts, 2), clock=clock)
    assert len(view.messages) == 1
    assert clock.sleeps == 1


def test_an_unchanging_file_waits_out_the_deadline(transcript: Transcript, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(conversation, "ANCHOR_WAIT_SECONDS", 0.1)
    write_rows(transcript.path, [user(0, "words")])
    clock = _AppendingClock(transcript.path, [])
    with pytest.raises(MemoryOperationError) as failure:
        build_conversation(ticket(transcript.path, transcript.artifacts, 2), clock=clock)
    assert failure.value.message == ANTIGRAVITY_SOURCE_UNAVAILABLE
    assert 0 < clock.sleeps <= 10
