# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.

"""Quote verification: exact contiguous user words, stable ids, no candidate tokens."""

from __future__ import annotations

import pytest

from chrys.service.memory.storage.store import UserQuote
from chrys.service.memory.verification import (
    ConversationView,
    QuoteClaim,
    SourceFailure,
    SourceMessage,
    SourceVerificationError,
    verify_quotes,
)


def view(*messages: SourceMessage, current: str | None = "s") -> ConversationView:
    return ConversationView(messages, current)


def claim(text: str, *, session: str = "s", item: str | None = None) -> QuoteClaim:
    return QuoteClaim("sources[0]", text, session=session, item=item)


def test_a_contiguous_fragment_of_one_user_message_is_accepted() -> None:
    message = SourceMessage("s", 1, ("Use SQLite.\nKeep quotes.",), item="u1", at="2026-12-01T00:00:00Z")
    verified = verify_quotes((claim("SQLite"),), view(message))
    assert verified == (UserQuote("SQLite", "s", item="u1", at="2026-12-01T00:00:00Z"),)


def test_joining_fragments_or_splitting_a_message_is_rejected() -> None:
    message = SourceMessage("s", 1, ("Only first", "separate"), item="u1")
    for text in ("Only firstseparate", "first separate"):
        with pytest.raises(SourceVerificationError) as failure:
            verify_quotes((claim(text),), view(message))
        assert failure.value.failures[0].reason == "not_found"


def test_assistant_and_tool_messages_are_never_sources() -> None:
    messages = (
        SourceMessage("s", 1, ("Assistant words",), kind="assistant"),
        SourceMessage("s", 2, ("Tool output",), kind="tool_result"),
    )
    with pytest.raises(SourceVerificationError) as failure:
        verify_quotes((claim("Assistant words"),), view(*messages))
    assert failure.value.failures[0].reason == "not_found"


def test_a_quote_from_another_visible_session_names_the_sessions() -> None:
    message = SourceMessage("other", 1, ("Use SQLite.",), item="u1")
    with pytest.raises(SourceVerificationError) as failure:
        verify_quotes((claim("Use SQLite.", session="s"),), view(message, current=None))
    result = failure.value.failures[0]
    assert result.reason == "wrong_session" and result.sessions == ("other",)
    assert failure.value.kind == "memory_source_wrong_session"


def test_an_ambiguous_quote_lists_visible_message_ids() -> None:
    messages = (
        SourceMessage("s", 1, ("same words",), item="a"),
        SourceMessage("s", 2, ("same words",), item="b"),
    )
    with pytest.raises(SourceVerificationError) as failure:
        verify_quotes((claim("same words"),), view(*messages))
    result = failure.value.failures[0]
    assert result.reason == "ambiguous" and result.items == ("a", "b")
    assert failure.value.kind == "memory_quote_ambiguous"


def test_naming_the_message_id_resolves_an_ambiguous_quote() -> None:
    messages = (
        SourceMessage("s", 1, ("same words",), item="a"),
        SourceMessage("s", 2, ("same words",), item="b"),
    )
    verified = verify_quotes((claim("same words", item="b"),), view(*messages))
    assert verified[0].item == "b"


def test_a_longer_excerpt_resolves_an_ambiguous_quote() -> None:
    messages = (
        SourceMessage("s", 1, ("same words",), item="a"),
        SourceMessage("s", 2, ("same words, more",), item="b"),
    )
    verified = verify_quotes((claim("same words, more"),), view(*messages))
    assert verified[0].item == "b"


def test_a_stored_quote_is_retained_when_the_view_no_longer_shows_it() -> None:
    stored = UserQuote("older words", "s", item="u0")
    verified = verify_quotes((claim("older words"),), view(), stored=(stored,))
    assert verified == (stored,)


def test_failure_priority_is_not_found_then_wrong_session_then_ambiguous() -> None:
    messages = (
        SourceMessage("s", 1, ("same",), item="a"),
        SourceMessage("s", 2, ("same",), item="b"),
    )
    with pytest.raises(SourceVerificationError) as failure:
        verify_quotes((claim("future"), claim("same"), claim("elsewhere")), view(*messages, current="s"))
    assert tuple(item.reason for item in failure.value.failures) == ("not_found", "ambiguous", "not_found")
    assert SourceFailure("sources[0]", "x", "not_found").sessions == ()


def test_explicit_source_identity_is_never_ignored() -> None:
    current = ConversationView((SourceMessage("current", 1, ("Same words",), item="one"),), "current")
    with pytest.raises(SourceVerificationError) as error:
        verify_quotes((QuoteClaim("sources[0]", "Same words", "other"),), current)
    assert error.value.failures[0].reason == "wrong_session"
    with pytest.raises(SourceVerificationError):
        verify_quotes(
            (QuoteClaim("sources[0]", "Stored words", "current", "wrong"),),
            current,
            stored=(UserQuote("Stored words", "current", "right"),),
        )
