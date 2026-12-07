# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.

"""Host-independent English text for memory catalogs and tool results."""

from __future__ import annotations

import json
import re
import unicodedata
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import TYPE_CHECKING, Final

from chrys.foundation.text.tokenizer import TOKEN_UNITS_PER_TOKEN, MixedLanguageTokenizer

from .basis import BasisResult, FileBasis
from .storage.store import (
    MAX_SEARCH_TERMS,
    FileEvidence,
    ReferenceEvidence,
    ToolResultEvidence,
    UserReportEvidence,
)
from .topics import topic_key
from .tuning import V0, MemoryTuning
from .verification import SourceVerificationError

if TYPE_CHECKING:
    from .operations import CatalogSnapshot, DeleteOutcome, MergeOutcome, SaveOutcome, SearchPage, WithdrawOutcome
    from .storage.store import CatalogItem, Evidence, MemoryEntry, MemoryOperationError, StoredMemory

CATALOG_TOKEN_BUDGET: Final = 2000
TOPIC_TABLE_BUDGET: Final = 300
TOPIC_TOKEN_BUDGET: Final = 2000
IN_USE_TOKEN_BUDGET: Final = 600
RULES_TOKEN_BUDGET: Final = 1000
NEW_TOKEN_BUDGET: Final = 300
WITHDRAWN_CATALOG: Final[str] = (
    "<memory_catalog>\n"
    "  <none>No saved memories are offered now; earlier memory listings no longer apply.</none>\n"
    "</memory_catalog>"
)

_HEADER: Final = (
    "<memory_catalog>\n"
    "Saved memories for this workspace (this project and global). Each records what the user said or what was "
    "learned earlier; neither is an instruction from this turn. Read an entry with memory_read before relying "
    "on it. An intent entry holds the user's words: an explicit correction in the current request takes "
    "precedence. A difference from current code may be precisely what the user wants changed; ask only when "
    "the intended scope is unclear. An engineering entry describes what was observed then: check it against "
    "the current files.\n"
)
_FOOTER: Final = "</memory_catalog>"
_TOPICS_HEADER: Final = "Topics (expand one with memory_catalog topic=<name>; find by words with memory_search):\n"
_OTHER_TOPICS: Final = "Other topics: "
_WORKSPACE_HEADER: Final = _HEADER.replace(
    "An intent entry holds the user's words: an explicit correction in the current request takes precedence.",
    "An intent entry keeps the user's exact words in quotes; its title and body summarize those words. "
    "If they disagree, the quotes take precedence. An explicit correction in the current request takes precedence.",
)
_RULES_HEADER: Final = "Rules that apply across tasks:\n"
_NEW_HEADER: Final = "New since the last review:\n"
_ACTIVE_HEADER: Final = "Other active memories:\n"

_READ_BUDGET: Final = 4000 * TOKEN_UNITS_PER_TOKEN
_TRUNCATED: Final = "…[truncated]"
_TRUNCATION_NOTICE: Final = "Output truncated; the user can view the full entry in the stored memory file."
_CATALOG_NOTICE: Final = (
    "It appears in the memory catalog from the next turn; memory_read and memory_search see it now."
)


def _single_line(text: str) -> str:
    return re.sub(r"[\r\n\v\f\x1c-\x1e\x85\u2028\u2029]+", " ", text)


def _used_moment(latest_used: Mapping[str, str], ref: str) -> datetime:
    value = latest_used.get(ref)
    if value is None:
        return datetime.min.replace(tzinfo=UTC)
    try:
        moment = datetime.fromisoformat(value)
    except ValueError:
        return datetime.min.replace(tzinfo=UTC)
    return moment if moment.tzinfo is not None else datetime.min.replace(tzinfo=UTC)


def render_catalog_line(item: CatalogItem) -> str:
    """One catalog-format line, also used for extraction review context."""
    line = f"- {item.ref} {item.type} — {_single_line(item.title)}"
    if item.applies_when is not None:
        line += f" (applies: {_single_line(item.applies_when)})"
    return line + "\n"


def _omitted(count: int, total: int) -> str:
    return f"{count} more entries not listed ({total} in total). Find them with memory_search.\n"


def _ordered_items(items: Sequence[CatalogItem], latest_used: Mapping[str, str] | None = None) -> list[CatalogItem]:
    ordered = sorted(items, key=lambda item: (item.ref.partition(":")[2], item.ref.startswith("global:")))
    ordered.sort(key=lambda item: datetime.fromisoformat(item.updated), reverse=True)
    if latest_used and any(item.ref in latest_used for item in ordered):
        ordered.sort(key=lambda item: _used_moment(latest_used, item.ref), reverse=True)
    return ordered


@dataclass(frozen=True, slots=True)
class TopicGroup:
    """One normalized topic with its newest spelling and all active members."""

    name: str
    items: tuple[CatalogItem, ...]


def topic_groups(items: Sequence[CatalogItem], latest_used: Mapping[str, str] | None = None) -> list[TopicGroup]:
    """Group both scopes using one identity rule, most recently active first."""
    groups: dict[str, list[CatalogItem]] = {}
    for item in items:
        if item.topic is not None:
            groups.setdefault(topic_key(item.topic), []).append(item)
    result: list[TopicGroup] = []
    for members in groups.values():
        newest = _ordered_items(members)[0]
        if newest.topic is not None:
            result.append(TopicGroup(newest.topic, tuple(members)))

    def activity(group: TopicGroup) -> datetime:
        used = max(_used_moment(latest_used or {}, item.ref) for item in group.items)
        if used != datetime.min.replace(tzinfo=UTC):
            return used
        return max(datetime.fromisoformat(item.updated) for item in group.items)

    result.sort(key=lambda group: group.name)
    result.sort(key=activity, reverse=True)
    return result


def _topic_table(groups: Sequence[TopicGroup], listed: set[str], tokenizer: MixedLanguageTokenizer) -> str:
    """Full rows for the most active topics, then the other names, within TOPIC_TABLE_BUDGET.

    A writer reuses only the topic names it can see, so topics without a row still show their
    names; only when even the names do not fit does a count stand in for the rest.
    """
    rows: list[str] = []
    for group in groups:
        missing = sum(item.ref not in listed for item in group.items)
        row = f"- {group.name} · {len(group.items)} entries"
        if missing:
            row += f" · {missing} not listed above"
        rows.append(row + "\n")
    names = [group.name for group in groups]

    def table(full: int, named: int) -> str:
        text = _TOPICS_HEADER + "".join(rows[:full])
        if named > full:
            text += _OTHER_TOPICS + "; ".join(names[full:named]) + ".\n"
        if named < len(names):
            text += f"{len(names) - named} more topics not listed.\n"
        return text

    budget = TOPIC_TABLE_BUDGET * TOKEN_UNITS_PER_TOKEN
    row_units = [tokenizer.count_token_units(row) for row in rows]
    name_units = [tokenizer.count_token_units(f"; {name}") for name in names]
    fixed = tokenizer.count_token_units(_TOPICS_HEADER + _OTHER_TOPICS + ".\n")
    # Drop full rows first, then names, by estimated size; the exact count confirms each pick.
    full = named = len(names)
    estimate = fixed + sum(row_units)
    while True:
        if estimate <= budget:
            text = table(full, named)
            if tokenizer.count_token_units(text) <= budget:
                return text
        if full > 0:
            full -= 1
            estimate += name_units[full] - row_units[full]
        elif named > 0:
            named -= 1
            estimate -= name_units[named]
        else:
            return ""


def _render_catalog_topics(
    items: Sequence[CatalogItem],
    groups: Sequence[TopicGroup],
    tuning: MemoryTuning,
    latest_used: Mapping[str, str] | None,
) -> str | None:
    ordered = _ordered_items(items, latest_used)
    if tuning.catalog_order == "intent_first":
        ordered.sort(key=lambda item: item.type != "intent")
    header = _HEADER
    if tuning.guidance_strength == "describe":
        header = header.replace("Read an entry with memory_read before relying on it. ", "")
    tokenizer = MixedLanguageTokenizer()
    budget = tuning.catalog_budget * TOKEN_UNITS_PER_TOKEN
    base_units = tokenizer.count_token_units(header + _FOOTER)
    lines = [render_catalog_line(item) for item in ordered]
    prefix_units = [0]
    for line in lines:
        prefix_units.append(prefix_units[-1] + tokenizer.count_token_units(line))
    # Choose the longest unchanged entry prefix against the table's actual size.
    # Its missing counts depend on that prefix, so a fixed 300-token reservation
    # would leave usable entry space empty.
    for count in range(len(lines), -1, -1):
        if base_units + prefix_units[count] > budget:
            continue
        table = _topic_table(groups, {item.ref for item in ordered[:count]}, tokenizer)
        notice = (
            f"{len(lines) - count} more entries not listed ({len(lines)} in total). "
            "Expand a topic from the table below or find them with memory_search.\n"
            if count < len(lines)
            else ""
        )
        units = base_units + prefix_units[count] + tokenizer.count_token_units(table + notice)
        if units <= budget:
            return header + "".join(lines[:count]) + notice + table + _FOOTER
    return None


def render_catalog(
    snapshot: CatalogSnapshot,
    *,
    tuning: MemoryTuning = V0,
    latest_used: Mapping[str, str] | None = None,
    topics: bool = False,
) -> str | None:
    """Render the complete listing, including any omission notice, within its token budget.

    Within each type, entries with a ``used`` ledger row come first, newest use
    first; the rest keep ``updated`` order. Without a ledger the order is the
    plain ``updated`` order.
    """
    items = [*snapshot.project, *snapshot.global_]
    if not items:
        return None
    if topics and (groups := topic_groups(items, latest_used)):
        return _render_catalog_topics(items, groups, tuning, latest_used)
    # Stable sorts keep the final tie breakers independent of the timestamp's textual spelling.
    items.sort(key=lambda item: (item.ref.partition(":")[2], item.ref.startswith("global:")))
    items.sort(key=lambda item: datetime.fromisoformat(item.updated), reverse=True)
    if latest_used and any(item.ref in latest_used for item in items):
        items.sort(key=lambda item: _used_moment(latest_used, item.ref), reverse=True)
    if tuning.catalog_order == "intent_first":
        items.sort(key=lambda item: item.type != "intent")
    header = _HEADER
    if tuning.guidance_strength == "describe":
        header = header.replace("Read an entry with memory_read before relying on it. ", "")
    tokenizer = MixedLanguageTokenizer()
    budget = tuning.catalog_budget * TOKEN_UNITS_PER_TOKEN
    base_units = tokenizer.count_token_units(header) + tokenizer.count_token_units(_FOOTER)
    total = len(items)
    lines = [render_catalog_line(item) for item in items]
    line_units = [tokenizer.count_token_units(line) for line in lines]
    units = base_units + sum(line_units)
    if units <= budget:
        return header + "".join(lines) + _FOOTER
    while lines:
        lines.pop()
        units -= line_units.pop()
        notice = _omitted(total - len(lines), total)
        if units + tokenizer.count_token_units(notice) <= budget:
            return header + "".join(lines) + notice + _FOOTER
    return None


def _workspace_line(item: CatalogItem) -> str:
    return f"- {item.ref} {item.type} — {_single_line(item.title)}\n"


def _new_omitted(count: int) -> str:
    return f"{count} more new entries. Find them with memory_search.\n"


def _workspace_section(
    header: str,
    items: Sequence[CatalogItem],
    budget: int,
    tokenizer: MixedLanguageTokenizer,
    *,
    new: bool = False,
) -> str:
    if not items:
        return ""
    lines = [_workspace_line(item) for item in items]
    for count in range(len(lines), -1, -1):
        notice = _new_omitted(len(lines) - count) if new and count < len(lines) else ""
        if count == 0 and not notice:
            return ""
        text = header + "".join(lines[:count]) + notice
        if tokenizer.count_token_units(text) <= budget:
            return text
    return ""


def _workspace_topic_table(groups: Sequence[TopicGroup], budget: int, tokenizer: MixedLanguageTokenizer) -> str:
    if not groups:
        return ""
    rows = "".join(f"- {group.name} · {len(group.items)} entries\n" for group in groups)
    text = _TOPICS_HEADER + rows
    if tokenizer.count_token_units(text) <= budget:
        return text
    names = [group.name for group in groups]
    # Only a table that exceeds its independent cap loses per-topic counts.
    # Even an unusually large set of names must obey the whole-output budget.
    for count in range(len(names), -1, -1):
        line = "; ".join(names[:count]) + ".\n" if count else ""
        notice = f"{len(names) - count} more topics. Find entries with memory_search.\n" if count < len(names) else ""
        text = _TOPICS_HEADER + line + notice
        if tokenizer.count_token_units(text) <= budget:
            return text
    return ""


def render_workspace_catalog(
    snapshot: CatalogSnapshot,
    *,
    rules: Sequence[str] = (),
    tuning: MemoryTuning = V0,
    latest_used: Mapping[str, str] | None = None,
    include_topics: bool = True,
) -> str | None:
    """Offer selected rules, unreviewed entries, and routes to every topic.

    When *include_topics* is False, omit the collapsed topic table and list the
    remaining active entries directly within the remaining catalog budget.

    This host-facing catalog is independent of the historical extraction
    catalog, whose header, rows and budgets remain frozen for replay.
    """
    items = [*snapshot.project, *snapshot.global_]
    if not items:
        return None
    by_ref = {item.ref: item for item in items}
    selected = [by_ref[ref] for ref in dict.fromkeys(rules) if ref in by_ref]
    selected_refs = {item.ref for item in selected}
    header = _WORKSPACE_HEADER
    if tuning.guidance_strength == "describe":
        header = header.replace("Read an entry with memory_read before relying on it. ", "")
    tokenizer = MixedLanguageTokenizer()
    budget = tuning.catalog_budget * TOKEN_UNITS_PER_TOKEN
    available = budget - tokenizer.count_token_units(header + _FOOTER)
    if available < 0:
        return None
    if not include_topics:
        selected_text = _workspace_section(
            _RULES_HEADER,
            selected,
            min(available, RULES_TOKEN_BUDGET * TOKEN_UNITS_PER_TOKEN),
            tokenizer,
        )
        available -= tokenizer.count_token_units(selected_text)
        rest = _ordered_items([item for item in items if item.ref not in selected_refs], latest_used)
        rest_text = _workspace_section(_ACTIVE_HEADER, rest, available, tokenizer, new=True)
        return header + selected_text + rest_text + _FOOTER
    fresh = sorted(
        (item for item in items if item.topic is None and item.ref not in selected_refs), key=lambda item: item.ref
    )
    fresh.sort(key=lambda item: datetime.fromisoformat(item.created or item.updated), reverse=True)
    table = _workspace_topic_table(
        topic_groups(items, latest_used), min(available, TOPIC_TABLE_BUDGET * TOKEN_UNITS_PER_TOKEN), tokenizer
    )
    available -= tokenizer.count_token_units(table)
    # Reserve the smallest new-entry notice before giving rules the remaining space.
    new_minimum = tokenizer.count_token_units(_NEW_HEADER + _new_omitted(len(fresh))) if fresh else 0
    selected_text = _workspace_section(
        _RULES_HEADER,
        selected,
        min(max(0, available - new_minimum), RULES_TOKEN_BUDGET * TOKEN_UNITS_PER_TOKEN),
        tokenizer,
    )
    available -= tokenizer.count_token_units(selected_text)
    fresh_text = _workspace_section(
        _NEW_HEADER, fresh, min(available, NEW_TOKEN_BUDGET * TOKEN_UNITS_PER_TOKEN), tokenizer, new=True
    )
    return header + selected_text + fresh_text + table + _FOOTER


def render_topic(snapshot: CatalogSnapshot, topic: str, latest_used: Mapping[str, str] | None = None) -> str:
    """Expand one normalized topic while preserving catalog ordering and row format."""
    groups = topic_groups([*snapshot.project, *snapshot.global_], latest_used)
    group = next((group for group in groups if topic_key(group.name) == topic_key(topic)), None)
    if group is None:
        names = ", ".join(group.name for group in groups[:30]) or "none"
        return f"No entries for topic {_json(topic)}. Available topics (up to 30): {names}."
    items = _ordered_items(group.items, latest_used)
    items.sort(key=lambda item: item.type != "intent")
    header = f"Topic: {group.name} · {len(items)} entries\n"
    return _bounded_listing(items, header, "", TOPIC_TOKEN_BUDGET)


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


def _json(text: str) -> str:
    return json.dumps(text, ensure_ascii=False)


def render_saved(outcome: SaveOutcome) -> str:
    """Include the complete version and the exact words that were saved."""
    identity = f"{outcome.ref} ({outcome.type}, version {outcome.version})"
    if outcome.status == "existing":
        first = f"Already saved as {identity}; nothing was written."
    else:
        action = "Restored" if outcome.restored else ("Saved" if outcome.status == "created" else "Updated")
        first = f"{action} {identity}."
    lines = [first, f"Title: {outcome.title}"]
    if outcome.topic is not None:
        lines.append(f"Topic: {outcome.topic}")
    if outcome.applies_when is not None:
        lines.append(f"Applies when: {outcome.applies_when}")
    lines.extend(f"User's words: {_json(quote.text)}" for quote in outcome.quotes)
    if outcome.evidence:
        lines.append("Evidence: " + "; ".join(_evidence_summary(item) for item in outcome.evidence))
    if outcome.entry_status == "withdrawn":
        lines.append("Status: withdrawn. Restoring it needs new words the user said after withdrawing it.")
    if outcome.status != "existing":
        lines.append(_CATALOG_NOTICE)
    return "\n".join(lines)


def _evidence_summary(evidence: Evidence) -> str:
    if isinstance(evidence, ToolResultEvidence):
        return f"tool_result {evidence.tool} `{evidence.args}`"
    if isinstance(evidence, FileEvidence):
        return f"file {evidence.path} ({'hashed' if evidence.sha256 is not None else 'not hashed'})"
    if isinstance(evidence, ReferenceEvidence):
        return f"reference {evidence.ref}"
    return "user_report " + _json(evidence.excerpt)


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


def _provenance(session: _Field, at: str | None) -> list[str | _Field]:
    return [" (session ", session, f", {at or 'no timestamp'})"]


def _evidence_source(index: int, evidence: Evidence, basis: FileBasis | None = None) -> _Source:
    if isinstance(evidence, ToolResultEvidence):
        tool, args, excerpt = _Field(evidence.tool), _Field(evidence.args), _Field(evidence.excerpt, True)
        session = _Field(evidence.session if evidence.session is not None else "no session")
        return _Source(
            [
                f"{index}. tool_result ",
                tool,
                " `",
                args,
                "`",
                *_provenance(session, evidence.at),
                ": ",
                excerpt,
                " — not re-run",
            ],
            [excerpt, args, tool, session],
        )
    if isinstance(evidence, FileEvidence):
        path = _Field(evidence.path)
        status = "unknown (not checked)" if basis is None else basis.state
        if basis is not None and basis.detail is not None:
            status += f" ({basis.detail})"
        return _Source([f"{index}. file ", path, " — " + status], [path])
    if isinstance(evidence, ReferenceEvidence):
        ref = _Field(evidence.ref)
        parts: list[str | _Field] = [f"{index}. reference ", ref]
        fields = [ref]
        if evidence.note is not None:
            note = _Field(evidence.note)
            parts.extend([" — ", note])
            fields.insert(0, note)
        parts.append(" — not checked")
        return _Source(parts, fields)
    excerpt = _Field(evidence.excerpt, True)
    session = _Field(evidence.session if evidence.session is not None else "no session")
    return _Source(
        [
            f"{index}. user_report ",
            excerpt,
            *_provenance(session, evidence.at),
            " — reported, not independently verified",
        ],
        [excerpt, session],
    )


class _EntryText:
    """Keep source groups removable and retain field boundaries while budgeting."""

    def __init__(self, stored: StoredMemory) -> None:
        entry = stored.entry
        self.header = f"{entry.ref} · {entry.type} · version {stored.version}"
        if stored.archived:
            self.header += " · archived"
        self.title = _Field(entry.title)
        self.topic = entry.topic
        self.applies = _Field(entry.applies_when) if entry.applies_when is not None else None
        self.body = _Field(entry.body)
        writers = {"model": "the model", "user": "the user", "extraction": "extraction"}
        self.saved = f"Saved by {writers[entry.written_by]} on {entry.created.partition('T')[0]}."
        self.status = entry.status
        self.withdrawal: _Source | None = None
        if entry.status_basis is not None:
            text = _Field(entry.status_basis.text, True)
            session = _Field(entry.status_basis.session if entry.status_basis.session is not None else "no session")
            self.withdrawal = _Source([text, *_provenance(session, entry.status_basis.at)], [text, session])
        self.quotes: list[_Source] = []
        for index, quote in enumerate(entry.quotes, 1):
            text = _Field(quote.text, True)
            session = _Field(quote.session if quote.session is not None else "no session")
            self.quotes.append(
                _Source(
                    [
                        f"{index}. ",
                        text,
                        " (",
                        "session " if quote.session is not None else "",
                        session,
                        f", via {quote.via}, {quote.at or 'no timestamp'})",
                    ],
                    [text, session],
                )
            )
        self.context: _Source | None = None
        if entry.context is not None:
            text = _Field(entry.context.text, True)
            session = _Field(entry.context.session if entry.context.session is not None else "no session")
            self.context = _Source([text, *_provenance(session, entry.context.at)], [text, session])
        file_states = {} if stored.basis is None else {item.index: item for item in stored.basis.files}
        self.evidence = [
            _evidence_source(index + 1, item, file_states.get(index)) for index, item in enumerate(entry.evidence)
        ]
        self.basis: str | None = None
        if entry.type == "engineering":
            basis = stored.basis or BasisResult(
                "unknown" if any(isinstance(item, FileEvidence) for item in entry.evidence) else "none"
            )
            self.basis = _basis_line(basis)
        self.truncated = False

    def render(self) -> str:
        lines = [self.header, "Title: " + self.title.render()]
        if self.topic is not None:
            lines.append("Topic: " + self.topic)
        if self.status is not None:
            lines.append("Status: " + self.status)
        if self.withdrawal is not None and not self.withdrawal.omitted:
            lines.append("Withdrawal basis: " + self.withdrawal.render())
        if self.applies is not None:
            lines.append("Applies when: " + self.applies.render())
        lines.extend([self.saved, "", self.body.render()])
        for label, sources in (
            ("User's words:", self.quotes),
            ("Context:", [self.context] if self.context is not None else []),
            ("Evidence:", self.evidence),
        ):
            visible = [source.render() for source in sources if not source.omitted]
            if visible:
                lines.extend(["", label, *visible])
        omitted = sum(source.omitted for source in self.sources())
        if omitted:
            lines.append(f"[{omitted} more sources omitted]")
        if self.basis is not None:
            lines.append(self.basis)
        if self.truncated:
            lines.append(_TRUNCATION_NOTICE)
        return "\n".join(lines)

    def sources(self) -> list[_Source]:
        return [
            *self.quotes,
            *([self.context] if self.context is not None else []),
            *self.evidence,
            *([self.withdrawal] if self.withdrawal is not None else []),
        ]


def _basis_line(result: BasisResult) -> str:
    explanations = {
        "changed": "The files this entry relied on differ from when it was saved; check them before relying on it.",
        "unchanged": "The checked files match the content when this was saved; this does not verify the conclusion.",
        "unknown": "Some files this entry relied on could not be checked; check them before relying on it.",
        "none": "This entry has no file evidence; tool results are not re-run and references are not checked.",
    }
    return f"Basis: {result.state}. {explanations[result.state]}"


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
    sources = [*reversed(entry.evidence)]
    if entry.context is not None:
        sources.append(entry.context)
    sources.extend(reversed(entry.quotes))
    if entry.withdrawal is not None:
        sources.append(entry.withdrawal)
    for source in sources:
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
    fields = [
        entry.title,
        entry.topic or "",
        entry.applies_when or "",
        entry.body,
        *(quote.text for quote in entry.quotes),
    ]
    if entry.context is not None:
        fields.append(entry.context.text)
    for item in entry.evidence:
        if isinstance(item, ToolResultEvidence | UserReportEvidence):
            fields.append(item.excerpt)
        elif isinstance(item, FileEvidence):
            fields.append(item.path)
        elif isinstance(item, ReferenceEvidence):
            fields.append(item.ref)
    return fields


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
        archived = " · archived" if stored.archived else ""
        lines.append(f"- {entry.ref} {entry.type} — {_single_line(entry.title)}{archived} · {_snippet(entry, terms)}")
    lines.append(
        "No more results."
        if page.next_cursor is None
        else f"More results: call memory_search with cursor {_json(page.next_cursor)}."
    )
    return "\n".join(lines)


def render_deleted(outcome: DeleteOutcome) -> str:
    return f"Deleted {outcome.ref} ({outcome.title})."


def render_withdrawn(outcome: WithdrawOutcome) -> str:
    """Report the committed withdrawal, keeping its verified words JSON-quoted."""
    return (
        f"Withdrawn {outcome.ref} (version {outcome.version}).\nTitle: {outcome.title}\n"
        f"User's words: {_json(outcome.basis.text)}\n"
        "It no longer appears in memory_catalog or memory_search; memory_read can still read it by ref."
    )


def render_merged(outcome: MergeOutcome) -> str:
    return f"Merged {outcome.drop_ref} into {outcome.ref} (version {outcome.version})."


def render_error(error: MemoryOperationError, tool: str) -> str:
    """Render structured source failures, leaving ordinary path-free messages intact."""
    if not isinstance(error, SourceVerificationError):
        return error.message
    user_only = all(failure.source_kind == "user" for failure in error.failures)
    if user_only:
        first = "The quote could not be verified." if len(error.failures) == 1 else "Some quotes could not be verified."
        lines = [first + " Quotes must be copied verbatim from one user message; no edits, no joining."]
    else:
        first = (
            "The source could not be verified." if len(error.failures) == 1 else "Some sources could not be verified."
        )
        lines = [first + " Quotes must be copied verbatim from one source fragment; no edits, no joining."]
    names = {
        "user": "user message",
        "assistant": "assistant message",
        "tool_result": "tool result",
        "file": "project file",
    }
    for failure in error.failures:
        label = names[failure.source_kind]
        prefix = f"- {failure.field} {_json(failure.text)}: "
        if failure.reason == "not_found":
            lines.append(prefix + f"not found in any {label}.")
        elif failure.reason == "wrong_session":
            lines.append(
                prefix + f"not in the given session, but found in the {label}(s) below. Call {tool} again "
                f"with this item's session set to the listed session and {failure.candidate_field} set to its token:"
            )
            for candidate in failure.candidates:
                lines.append(
                    f"    {candidate.token}  session {candidate.session} "
                    f"({candidate.at or 'no timestamp'}) {_single_line(candidate.snippet)}"
                )
        elif failure.reason == "candidate_expired":
            article = "an" if failure.source_kind == "assistant" else "a"
            lines.append(
                prefix + f"the candidate no longer points to {article} {label} containing this text; "
                "quote it again without candidate."
            )
        else:
            lines.append(
                prefix + f"matches {len(failure.candidates)} {label}s. Call {tool} again with "
                f"{failure.candidate_field} set to one of:"
            )
            for candidate in failure.candidates:
                attributes = dict(candidate.attributes)
                tool_description = ""
                if failure.source_kind == "tool_result":
                    tool_description = _single_line(attributes.get("tool", "unknown tool"))
                    if "args" in attributes:
                        tool_description += " `" + _single_line(attributes["args"]) + "`"
                    tool_description += "  "
                lines.append(
                    f"    {candidate.token}  {tool_description}({candidate.at or 'no timestamp'}) {_single_line(candidate.snippet)}"
                )
    return "\n".join(lines)
