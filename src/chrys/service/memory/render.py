# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.

"""Host-independent English text for memory catalogs and tool results.

The catalog shows pinned entries first. A pinned summary is either shown
whole (at most ``MAX_PINNED_SUMMARY_CHARS`` characters) or replaced by its
title and a pointer to ``memory_read``: a half sentence could drop the
condition that makes the rule correct. The pinned block may use at most two
fifths of the catalog budget; an entry that does not fit falls back to the
ordinary list instead of being cut.
"""

from __future__ import annotations

import json
import re
import unicodedata
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime
from typing import TYPE_CHECKING, Final

from chrys.foundation.text.tokenizer import TOKEN_UNITS_PER_TOKEN, MixedLanguageTokenizer

from .limits import (
    CATALOG_TOKEN_BUDGET,
    IN_USE_TOKEN_BUDGET,
    MAX_PINNED_SUMMARY_CHARS,
    pinned_budget,
)
from .storage.store import MAX_SEARCH_TERMS
from .verification import SourceVerificationError

if TYPE_CHECKING:
    from .operations import CatalogSnapshot, DeleteOutcome, SaveOutcome, SearchPage
    from .storage.store import CatalogItem, MemoryEntry, MemoryOperationError, StoredMemory

_HEADER: Final = (
    "<memory_catalog>\n"
    "Saved workspace and global memories. Follow current and static instructions first, then workspace memories, "
    "then global memories. Read an entry with memory_read before relying on it.\n"
)
_PINNED_HEADER: Final = "Pinned (always apply):\n"
_OTHERS_HEADER: Final = "Other memories:\n"
_FOOTER: Final = "</memory_catalog>"
_READ_BUDGET: Final = 4000 * TOKEN_UNITS_PER_TOKEN
_TRUNCATED: Final = "…[truncated]"
_TRUNCATION_NOTICE: Final = "Output truncated; the user can view the full entry in the stored memory file."
_CATALOG_NOTICE: Final = "New sessions see the updated catalog. memory_read and memory_search see the change now."


def _single_line(text: str) -> str:
    return re.sub(r"[\r\n\v\f\x1c-\x1e\x85\u2028\u2029]+", " ", text)


def _ordered(items: Sequence[CatalogItem]) -> list[CatalogItem]:
    """Newest first, with (scope, id) breaking a timestamp tie deterministically."""
    by_identity = sorted(items, key=lambda item: (item.ref.partition(":")[0], item.ref.partition(":")[2]))
    return sorted(by_identity, key=lambda item: datetime.fromisoformat(item.updated), reverse=True)


def render_catalog_line(item: CatalogItem) -> str:
    """One ordinary catalog-format line, also used for extraction review context."""
    line = f"- {item.ref} — {_single_line(item.title)}"
    if item.applies_when is not None:
        line += f" (applies: {_single_line(item.applies_when)})"
    return line + "\n"


def _pinned_line(item: CatalogItem) -> str:
    summary = _single_line(item.body).strip()
    title = _single_line(item.title)
    applies = "" if item.applies_when is None else _single_line(item.applies_when)
    if not summary:
        return f"- {item.ref} — {title} (applies: {applies})\n" if applies else f"- {item.ref} — {title}\n"
    # The whole-entry test covers the condition too: a short body with a long
    # applies_when is not a rule that can be shown whole.
    if len(summary) + (len(applies) + len(" (applies: )") if applies else 0) <= MAX_PINNED_SUMMARY_CHARS:
        shown = f": {summary}" + (f" (applies: {applies})" if applies else "")
        return f"- {item.ref} — {title}{shown}\n"
    return f"- {item.ref} — {title} (summary is long; read it in full with memory_read)\n"


def _omitted(count: int, total: int) -> str:
    return f"{count} more entries not listed ({total} in total). Find them with memory_search.\n"


def render_catalog(snapshot: CatalogSnapshot, *, budget: int = CATALOG_TOKEN_BUDGET) -> str | None:
    """Render the complete listing within *budget*, pinned entries first.

    The pinned block (its header, rows and omission notice) never takes more
    than two fifths of the budget. It is chosen greedily in deterministic
    order; a pinned entry that does not fit is listed as an ordinary entry.
    """
    items = _ordered([*snapshot.project, *snapshot.global_])
    if not items:
        return None
    tokenizer = MixedLanguageTokenizer()
    limit = budget * TOKEN_UNITS_PER_TOKEN
    fixed = tokenizer.count_token_units(_HEADER + _FOOTER)
    available = limit - fixed
    if available <= 0:
        return None
    # The pinned share leaves room for the "more entries" notice; the shared
    # wrapper is already outside `available`, so the catalog bound holds.
    notice_reserve = tokenizer.count_token_units(_omitted(len(items), len(items)))
    pinned_allowance = pinned_budget(budget) * TOKEN_UNITS_PER_TOKEN
    pinned_limit = max(0, min(pinned_allowance, available - notice_reserve))
    pinned_items = [item for item in items if item.pinned]
    pinned_lines: list[str] = []
    pinned_used = 0
    overflow: list[CatalogItem] = []
    if pinned_items:
        pinned_used = tokenizer.count_token_units(_PINNED_HEADER)
        for item in pinned_items:
            line = _pinned_line(item)
            units = tokenizer.count_token_units(line)
            if pinned_used + units <= pinned_limit:
                pinned_lines.append(line)
                pinned_used += units
            else:
                overflow.append(item)
    if not pinned_lines:
        pinned_used = 0
    overflow_refs = {item.ref for item in overflow}
    others = [item for item in items if item.ref in overflow_refs or not item.pinned]
    normal_available = available - pinned_used
    others_lines = [render_catalog_line(item) for item in others]
    others_units = [tokenizer.count_token_units(line) for line in others_lines]
    total = len(others_lines)
    others_header = tokenizer.count_token_units(_OTHERS_HEADER)

    def fit(lines: list[str], line_units: list[int], room: int) -> list[str]:
        """The longest prefix whose header and omission notice still fit in *room*."""
        used = sum(line_units)
        count = len(lines)
        while count:
            omitted = total - count
            notice_units = tokenizer.count_token_units(_omitted(omitted, total)) if omitted else 0
            if used + others_header + notice_units <= room:
                return lines[:count]
            count -= 1
            used -= line_units[count]
        return []

    chosen = fit(others_lines, others_units, normal_available)
    if normal_available > 0 and not chosen and others_lines:
        notice_units = tokenizer.count_token_units(_omitted(total, total))
        if notice_units > normal_available:
            # Not even the omission notice fits beside the pinned block: drop the block instead.
            pinned_lines, pinned_used = [], 0
            chosen = fit(others_lines, others_units, available)
    notice = _omitted(total - len(chosen), total) if len(chosen) < total else ""
    text = _HEADER
    if pinned_lines:
        text += _PINNED_HEADER + "".join(pinned_lines)
    if chosen:
        text += _OTHERS_HEADER + "".join(chosen)
    if notice:
        text += notice
    text += _FOOTER
    return text if tokenizer.count_token_units(text) <= limit else None


def render_workspace_catalog(snapshot: CatalogSnapshot, *, budget: int = CATALOG_TOKEN_BUDGET) -> str | None:
    """The host-facing listing: the same pinned-first catalog, without maintenance notices."""
    return render_catalog(snapshot, budget=budget)


def render_in_use(items: Sequence[CatalogItem]) -> str | None:
    """Offer pre-compaction reads as reminders to re-read, in the supplied recency order."""
    if not items:
        return None
    header = (
        "<memory_in_use>\n"
        "Entries this session read with memory_read before the conversation was compacted, most recent first. "
        "Read an entry again with memory_read before relying on it.\n"
    )
    return _bounded_listing(items, header, "</memory_in_use>", IN_USE_TOKEN_BUDGET)


def _bounded_listing(items: Sequence[CatalogItem], header: str, footer: str, budget_tokens: int) -> str:
    tokenizer = MixedLanguageTokenizer()
    budget = budget_tokens * TOKEN_UNITS_PER_TOKEN
    lines = [render_catalog_line(item) for item in items]
    units = tokenizer.count_token_units(header + footer) + sum(tokenizer.count_token_units(line) for line in lines)
    total = len(lines)
    while True:
        notice = f"{total - len(lines)} more not listed.\n" if len(lines) < total else ""
        if units + tokenizer.count_token_units(notice) <= budget:
            return header + "".join(lines) + notice + footer
        if not lines:
            return header + notice + footer
        units -= tokenizer.count_token_units(lines.pop())


def _json(text: str) -> str:
    return json.dumps(text, ensure_ascii=False)


def render_saved(outcome: SaveOutcome) -> str:
    """Include the complete version and the exact words that were saved."""
    identity = f"{outcome.ref} (version {outcome.version})"
    if outcome.status == "existing":
        first = f"Already saved as {identity}; nothing was written."
    else:
        first = f"{'Saved' if outcome.status == 'created' else 'Updated'} {identity}."
    lines = [first, f"Title: {outcome.title}"]
    if outcome.pinned:
        lines.append("Pinned: yes")
    if outcome.applies_when is not None:
        lines.append(f"Applies when: {outcome.applies_when}")
    lines.extend(f"User's words: {_json(source.text)}" for source in outcome.sources)
    if outcome.status != "existing":
        lines.append(_CATALOG_NOTICE)
    return "\n".join(lines)


@dataclass(slots=True)
class _Field:
    """A growable field, encoded only after choosing its visible prefix."""

    text: str
    quoted: bool = False

    def render(self) -> str:
        return _json(self.text) if self.quoted else self.text


@dataclass(slots=True)
class _Source:
    parts: list[str | _Field]
    fields: list[_Field]
    omitted: bool = False

    def render(self) -> str:
        return "".join(part.render() if isinstance(part, _Field) else part for part in self.parts)


class _EntryText:
    """Keep source groups removable and retain field boundaries while budgeting."""

    def __init__(self, stored: StoredMemory) -> None:
        entry = stored.entry
        self.header = f"{entry.ref} · version {stored.version}" + (" · pinned" if entry.pinned else "")
        self.title = _Field(entry.title)
        self.applies = _Field(entry.applies_when) if entry.applies_when is not None else None
        self.body = _Field(entry.body)
        writers = {"model": "the model", "user": "the user", "extraction": "extraction"}
        self.saved = f"Saved by {writers[entry.written_by]} on {entry.created.partition('T')[0]}."
        self.sources: list[_Source] = []
        for index, source in enumerate(entry.sources, 1):
            text = _Field(source.text, True)
            session = _Field(source.session)
            item = "" if source.item is None else f", message {source.item}"
            self.sources.append(
                _Source(
                    [f"{index}. ", text, " (session ", session, item, f", {source.at or 'no timestamp'})"],
                    [text, session],
                )
            )
        self.truncated = False

    def render(self) -> str:
        lines = [self.header, "Title: " + self.title.render()]
        if self.applies is not None:
            lines.append("Applies when: " + self.applies.render())
        lines.extend([self.saved, "", self.body.render()])
        visible = [source.render() for source in self.sources if not source.omitted]
        if visible:
            lines.extend(["", "User's words:", *visible])
        omitted = sum(source.omitted for source in self.sources)
        if omitted:
            lines.append(f"[{omitted} more sources omitted]")
        if self.truncated:
            lines.append(_TRUNCATION_NOTICE)
        return "\n".join(lines)

    def all_sources(self) -> list[_Source]:
        return self.sources


def _shorten(field: _Field, entry: _EntryText, tokenizer: MixedLanguageTokenizer) -> None:
    original = field.text
    # Replacing a short field by the marker must never make the output larger.
    if tokenizer.count_token_units(original) <= tokenizer.count_token_units(_TRUNCATED):
        return
    field.text = _TRUNCATED
    if tokenizer.count_token_units(entry.render()) > _READ_BUDGET:
        return
    low, high = 0, len(original)
    while low < high:
        middle = (low + high + 1) // 2
        field.text = original[:middle] + _TRUNCATED
        if tokenizer.count_token_units(entry.render()) <= _READ_BUDGET:
            low = middle
        else:
            high = middle - 1
    field.text = original[:low] + _TRUNCATED


def render_entry(stored: StoredMemory) -> str:
    """Read a memory within the whole-output budget."""
    return render_entry_with_completeness(stored)[0]


def render_entry_with_completeness(stored: StoredMemory) -> tuple[str, bool]:
    """Read a memory with round-trippable quotes and a hard whole-output budget."""
    entry = _EntryText(stored)
    tokenizer = MixedLanguageTokenizer()
    if tokenizer.count_token_units(entry.render()) <= _READ_BUDGET:
        return entry.render(), not entry.truncated
    entry.truncated = True
    for source in [*reversed(entry.all_sources())]:
        for field in source.fields:
            _shorten(field, entry, tokenizer)
            if tokenizer.count_token_units(entry.render()) <= _READ_BUDGET:
                return entry.render(), not entry.truncated
        source.omitted = True
        if tokenizer.count_token_units(entry.render()) <= _READ_BUDGET:
            return entry.render(), not entry.truncated
    for field in [entry.body, *([entry.applies] if entry.applies is not None else []), entry.title]:
        _shorten(field, entry, tokenizer)
        if tokenizer.count_token_units(entry.render()) <= _READ_BUDGET:
            return entry.render(), not entry.truncated
    return entry.render(), not entry.truncated


def _search_fields(entry: MemoryEntry) -> list[str]:
    return [entry.title, entry.applies_when or "", entry.body, *(source.text for source in entry.sources)]


def _normalize(text: str) -> str:
    return unicodedata.normalize("NFKC", text).casefold()


def _snippet(entry: MemoryEntry, terms: list[str]) -> str:
    for field in _search_fields(entry) if terms else []:
        normalized = _normalize(field)
        positions = [(normalized.find(term), len(term)) for term in terms if term in normalized]
        if not positions:
            continue
        start, length = min(positions)
        pieces = [_normalize(char) for char in field]
        # Composition across characters can change offsets; only use the map if it reproduces the search text.
        if "".join(pieces) != normalized:
            return _single_line(field[:60]) + ("…" if len(field) > 60 else "")
        offsets = [index for index, piece in enumerate(pieces) for _ in piece]
        first, last = offsets[start], offsets[start + length - 1] + 1
        left, right = max(0, first - 30), min(len(field), last + 30)
        return ("…" if left else "") + _single_line(field[left:right]) + ("…" if right < len(field) else "")
    return _single_line(entry.body[:60]) + ("…" if len(entry.body) > 60 else "")


def render_search(page: SearchPage) -> str:
    """Show this page's matches, retaining the backend's opaque continuation token."""
    if not page.entries:
        return f"No matches for {_json(page.query)}."
    lines = [f"{len(page.entries)} matches for {_json(page.query)}:"]
    terms = _normalize(page.query).split()[:MAX_SEARCH_TERMS]
    for stored in page.entries:
        entry = stored.entry
        pinned = " · pinned" if entry.pinned else ""
        lines.append(f"- {entry.ref} — {_single_line(entry.title)}{pinned} · {_snippet(entry, terms)}")
    lines.append(
        "No more results."
        if page.next_cursor is None
        else f"More results: call memory_search with cursor {_json(page.next_cursor)}."
    )
    return "\n".join(lines)


def render_deleted(outcome: DeleteOutcome) -> str:
    return f"Deleted {outcome.ref} ({outcome.title})."


def render_error(error: MemoryOperationError, tool: str) -> str:
    """Render structured source failures, leaving ordinary path-free messages intact."""
    if not isinstance(error, SourceVerificationError):
        return error.message
    first = "The quote could not be verified." if len(error.failures) == 1 else "Some quotes could not be verified."
    lines = [first + " Quotes must be copied verbatim from one user message; no edits, no joining."]
    for failure in error.failures:
        prefix = f"- {failure.field} {_json(failure.text)}: "
        if failure.reason == "not_found":
            lines.append(prefix + "not found in any user message.")
        elif failure.reason == "wrong_session":
            lines.append(prefix + "not in the given session, but found in: " + ", ".join(failure.sessions) + ".")
        else:
            where = ", ".join(failure.items) if failure.items else "several messages"
            lines.append(
                prefix + f"matches more than one user message ({where}). Call {tool} again with this source's "
                "item set to one visible message id, or quote a longer excerpt that appears only once."
            )
    return "\n".join(lines)
