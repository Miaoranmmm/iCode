# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.

"""Verify the user's own words against an immutable, host-neutral conversation view.

A quote is accepted only when it is one contiguous fragment of one user
message. When the same text appears in several messages of one session the
caller must name the message it meant by its stable id (``item``) or quote a
longer, unique excerpt; no round-trip token is minted, and nothing is saved
from an ambiguous claim.
"""

from __future__ import annotations

import unicodedata
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal

from .storage.store import (
    MAX_QUOTE,
    MemoryErrorKind,
    MemoryInputRejected,
    MemoryOperationError,
    UserQuote,
    is_zoned_timestamp,
)

SourceKind = Literal["user", "assistant", "tool_result"]


def has_new_evidence(verified: Sequence[UserQuote], stored: Sequence[UserQuote]) -> bool:
    """A quote already retained from the same message cannot justify another rewrite."""

    def normalized(text: str) -> str:
        return " ".join(unicodedata.normalize("NFKC", text).split())

    existing = tuple((quote.session, quote.item, normalized(quote.text)) for quote in stored)
    return any(
        not any(
            quote.session == session and quote.item == item and normalized(quote.text) in text
            for session, item, text in existing
        )
        for quote in verified
    )


@dataclass(frozen=True, slots=True)
class SourceMessage:
    """One original host record or block; kind and part are part of its identity."""

    session: str
    position: int
    fragments: tuple[str, ...]
    kind: SourceKind = "user"
    part: int = 0
    item: str | None = None
    at: str | None = None
    attributes: tuple[tuple[str, str], ...] = ()

    def __post_init__(self) -> None:
        problems: list[str] = []
        if not isinstance(self.session, str) or not self.session:
            problems.append("session must not be empty")
        if self.kind not in ("user", "assistant", "tool_result"):
            problems.append("kind must be user, assistant or tool_result")
        if not isinstance(self.part, int) or isinstance(self.part, bool) or self.part < 0:
            problems.append("part must be a nonnegative integer")
        if not self.fragments or any(not isinstance(fragment, str) or not fragment for fragment in self.fragments):
            problems.append("fragments must contain at least one nonempty text fragment")
        if self.at is not None and not (
            isinstance(self.at, str) and self.at.endswith("Z") and is_zoned_timestamp(self.at)
        ):
            problems.append("at must be a UTC timestamp ending in Z")
        if not isinstance(self.attributes, tuple) or any(
            not isinstance(pair, tuple) or len(pair) != 2 or any(not isinstance(value, str) for value in pair)
            for pair in self.attributes
        ):
            problems.append("attributes must contain text pairs")
        if problems:
            raise MemoryOperationError("memory_invalid_input", "Invalid source message: " + "; ".join(problems) + ".")


@dataclass(frozen=True, slots=True)
class ConversationView:
    """Original sources in one conversation, or the material shown in an extraction batch."""

    messages: tuple[SourceMessage, ...]
    current_session: str | None
    source_host: str | None = None

    def __post_init__(self) -> None:
        if self.current_session == "":
            raise MemoryOperationError("memory_invalid_input", "current_session must not be empty.")
        identities: set[tuple[str, SourceKind, str, str | int, int]] = set()
        for message in self.messages:
            if self.current_session is not None and message.session != self.current_session:
                raise MemoryOperationError("memory_invalid_input", "Every message must belong to current_session.")
            identity = (message.session, *_identity(message))
            if identity in identities:
                raise MemoryOperationError(
                    "memory_invalid_input", "Message identities must be unique within a session."
                )
            identities.add(identity)


@dataclass(frozen=True, slots=True)
class QuoteClaim:
    """A quote as the model submitted it; *item* names the message when the text is not unique."""

    field: str
    text: str
    session: str | None = None
    item: str | None = None


FailureReason = Literal["not_found", "wrong_session", "ambiguous"]


@dataclass(frozen=True, slots=True)
class SourceFailure:
    """A failed claim and the sessions or message ids whose text would help the caller retry."""

    field: str
    text: str
    reason: FailureReason
    sessions: tuple[str, ...] = ()
    items: tuple[str, ...] = ()


class SourceVerificationError(MemoryInputRejected):
    """All failed claims from one verification, with a stable priority."""

    def __init__(self, failures: Sequence[SourceFailure]) -> None:
        self.failures = tuple(failures)
        for reason in ("not_found", "wrong_session", "ambiguous"):
            matching = tuple(failure for failure in self.failures if failure.reason == reason)
            if not matching:
                continue
            kind: MemoryErrorKind
            if reason == "not_found":
                kind = "memory_quote_not_found"
            elif reason == "wrong_session":
                kind = "memory_source_wrong_session"
            else:
                kind = "memory_quote_ambiguous"
            super().__init__(kind, "Some quotes could not be verified.")
            return
        raise MemoryOperationError("memory_invalid_input", "Source verification needs at least one failed claim.")


def _validate_claim(claim: QuoteClaim, view: ConversationView) -> None:
    problems: list[str] = []
    if not claim.text:
        problems.append(f"{claim.field}.text must not be empty")
    if view.current_session is None and not claim.session:
        problems.append(f"{claim.field}.session is required in batch mode")
    if len(claim.text) > MAX_QUOTE:
        problems.append(f"{claim.field}.text is over {MAX_QUOTE} characters")
    if problems:
        raise MemoryInputRejected("memory_invalid_input", "Invalid quote claims: " + "; ".join(problems) + ".")


def _user_messages(claim: QuoteClaim, view: ConversationView) -> tuple[SourceMessage, ...]:
    return tuple(
        message
        for message in view.messages
        if message.kind == "user"
        and (view.current_session is not None or message.session == claim.session)
        and any(claim.text in fragment for fragment in message.fragments)
    )


def _locate(claim: QuoteClaim, view: ConversationView) -> SourceMessage:
    if view.current_session is not None and claim.session is not None and claim.session != view.current_session:
        raise SourceVerificationError((SourceFailure(claim.field, claim.text, "wrong_session"),))
    found = _user_messages(claim, view)
    matches = found if claim.item is None else tuple(message for message in found if message.item == claim.item)
    if len(matches) == 1:
        return matches[0]
    if not found:
        elsewhere = tuple(
            message
            for message in view.messages
            if message.kind == "user"
            and any(claim.text in fragment for fragment in message.fragments)
            and (view.current_session is None or message.session != claim.session)
        )
        if elsewhere:
            sessions = tuple(dict.fromkeys(message.session for message in elsewhere))
            raise SourceVerificationError((SourceFailure(claim.field, claim.text, "wrong_session", sessions=sessions),))
        raise SourceVerificationError((SourceFailure(claim.field, claim.text, "not_found"),))
    # Several messages contain the text (or the named message does not): a stable message id or a
    # longer, unique excerpt tells them apart.
    items = tuple(dict.fromkeys(message.item for message in found if message.item is not None))
    raise SourceVerificationError((SourceFailure(claim.field, claim.text, "ambiguous", items=items),))


def verify_quotes(
    claims: Sequence[QuoteClaim],
    view: ConversationView,
    *,
    stored: Sequence[UserQuote] = (),
    occurrences: list[SourceMessage] | None = None,
    newly_verified: list[UserQuote] | None = None,
) -> tuple[UserQuote, ...]:
    """Verify user words against *view*, reusing an identical stored source when it no longer shows.

    ``newly_verified`` receives only quotes located in *view* by this call; a
    quote reused from *stored* is evidence of an earlier batch, not of this one.
    """
    verified: list[UserQuote] = []
    failures: list[SourceFailure] = []
    retained_indices: set[int] = set()
    for claim in claims:
        _validate_claim(claim, view)
        if view.current_session is not None and claim.session is not None and claim.session != view.current_session:
            failures.append(SourceFailure(claim.field, claim.text, "wrong_session"))
            continue
        retained_index = _next_retained(
            tuple(
                index
                for index, quote in enumerate(stored)
                if quote.text == claim.text and quote.session == claim.session and quote.item == claim.item
            ),
            retained_indices,
        )
        _validate_claim(claim, view)
        if retained_index is not None and newly_verified is None:
            retained_indices.add(retained_index)
            verified.append(stored[retained_index])
            continue
        try:
            message = _locate(claim, view)
        except SourceVerificationError as error:
            if all(failure.reason == "not_found" for failure in error.failures):
                previous = next(
                    (
                        quote
                        for quote in stored
                        if quote.text == claim.text
                        and quote.session == claim.session
                        and (claim.item is None or claim.item == quote.item)
                    ),
                    None,
                )
                if previous is not None:
                    verified.append(previous)
                    continue
            failures.extend(error.failures)
        else:
            located = UserQuote(claim.text, message.session, message.item, message.at, view.source_host)
            verified.append(located)
            if newly_verified is not None:
                newly_verified.append(located)
            if occurrences is not None:
                occurrences.append(message)
    if failures:
        raise SourceVerificationError(failures)
    return tuple(verified)


def _next_retained(matches: tuple[int, ...], consumed: set[int]) -> int | None:
    """Keep full stored occurrences one-to-one before reusing an identical claim's first match."""
    return next((index for index in matches if index not in consumed), matches[0] if matches else None)


def _identity(message: SourceMessage) -> tuple[SourceKind, str, str | int, int]:
    return (
        (message.kind, "item", message.item, message.part)
        if message.item is not None
        else (message.kind, "position", message.position, message.part)
    )
