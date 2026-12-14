# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.

"""Host-neutral extraction materials: source selection, batching, and rendering."""

from __future__ import annotations

import json
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, replace
from datetime import UTC, datetime
from html import escape
from typing import Literal, Protocol

from chrys.foundation.text.tokenizer import MixedLanguageTokenizer
from chrys.service.memory.limits import MATERIAL_TOKEN_BUDGET
from chrys.service.memory.storage.store import MemoryScope
from chrys.service.memory.verification import ConversationView, SourceKind, SourceMessage

MAX_BATCHES = 3
MAX_SESSIONS = 10
CONTEXT_MARGIN = 20_000
MAX_MESSAGE_CHARS = 2_000
PROMPT_VERSION = "1"
RENDER_VERSION = "1"


@dataclass(frozen=True, slots=True)
class SessionKey:
    """A full session identity inside one host."""

    host: str
    session: str


@dataclass(frozen=True, slots=True)
class SourceRevision:
    """The complete source snapshot, including auxiliary tail records."""

    updated_ns: int
    sha256: str


@dataclass(frozen=True, slots=True)
class SourceAnnotation:
    """Structural information; never part of the quote verification view."""

    kind: str
    position: int
    item: str | None = None
    start_position: int | None = None
    start_part: int = 0
    part: int = 0


@dataclass(frozen=True, slots=True)
class SourceSession:
    """An ended, eligible source after the host reader selected its history."""

    key: SessionKey
    project: MemoryScope
    revision: SourceRevision
    messages: tuple[SourceMessage, ...]
    annotations: tuple[SourceAnnotation, ...] = ()
    related_refs: tuple[str, ...] = ()
    # Refs named in this session's memory_read calls; feedback may judge only these.
    read_refs: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class ScanDiagnostic:
    """A content-free reason or measurement from a source reader."""

    kind: str
    session: SessionKey | None = None
    count: int = 1
    details: tuple[tuple[str, str], ...] = ()


@dataclass(frozen=True, slots=True)
class ScanResult:
    """Eligible snapshots and explicit coverage diagnostics."""

    sessions: tuple[SourceSession, ...] = ()
    diagnostics: tuple[ScanDiagnostic, ...] = ()
    fatal: bool = False


class ExtractionReader(Protocol):
    """Readers decode host formats without introducing them into the core."""

    async def scan(self, project: MemoryScope) -> ScanResult: ...


@dataclass(frozen=True, slots=True)
class SourceIndex:
    """The same displayed fragments used by the core's existing verifier."""

    view: ConversationView


@dataclass(frozen=True, slots=True)
class MaterialCount:
    """Content-free coverage for one projected source kind."""

    kind: SourceKind
    displayed: int
    omitted: int
    omitted_characters: int


@dataclass(frozen=True, slots=True)
class ExtractionBatch:
    """A single-host batch whose material and verification view agree."""

    project: MemoryScope
    sources: tuple[SourceSession, ...]
    material: str
    source_index: SourceIndex
    omitted_messages: int = 0
    omitted_characters: int = 0
    estimated_tokens: int = 0
    material_counts: tuple[MaterialCount, ...] = ()
    omitted_error_results: int = 0
    omitted_signal_neighbors: int = 0
    omitted_assistant_messages: int = 0


@dataclass(frozen=True, slots=True)
class BatchRendering:
    """Budget allocation can defer members without changing their eligibility."""

    batch: ExtractionBatch
    remaining: tuple[SourceSession, ...] = ()


class ExtractionError(Exception):
    """A stable, safe extraction error without source or model content."""

    def __init__(self, kind: str, message: str) -> None:
        super().__init__(message)
        self.kind = kind
        self.message = message


def material_budget(
    window_budget: int,
    max_output: int,
    fixed_input: str,
    *,
    context_margin: int = CONTEXT_MARGIN,
    count_tokens: Callable[[str], int] | None = None,
    max_material_tokens: int = MATERIAL_TOKEN_BUDGET,
) -> int:
    """References and fixed input must fit intact before attempts are admitted."""
    if context_margin < CONTEXT_MARGIN:
        raise ExtractionError("input_budget_exceeded", "Extraction needs at least 20000 tokens of context margin.")
    count = count_tokens or MixedLanguageTokenizer().count_tokens
    budget = min(max_material_tokens, window_budget - max_output - context_margin - count(fixed_input))
    if budget <= 0:
        raise ExtractionError("input_budget_exceeded", "Fixed extraction input exceeds the available context window.")
    return budget


@dataclass(frozen=True, slots=True)
class MaterialProfile:
    """Version the entire source-to-request contract without host dependencies."""

    name: str
    render_version: str
    prompt_version: str
    source_kinds: tuple[SourceKind, ...]
    signal_kinds: tuple[str, ...] | None
    tool_names: tuple[str, ...]
    material_limit: int = MATERIAL_TOKEN_BUDGET
    describe_refs: bool = False
    capacity_guidance: bool = False
    # A rejected extraction call leaves the store unchanged, so the model may
    # correct it within the batch instead of ending the run.
    allow_input_rejections: bool = True


ANTIGRAVITY_V1 = MaterialProfile(
    "antigravity-v1",
    RENDER_VERSION,
    PROMPT_VERSION,
    ("user",),
    None,
    (),
    describe_refs=True,
)
DEFAULT_MATERIAL_PROFILE = ANTIGRAVITY_V1
OversizeSelection = Literal["chronological", "head_tail", "signal_first"]


SourceIdentity = tuple[str, SourceKind, str, str | int, int]


def source_identity(message: SourceMessage) -> SourceIdentity:
    """Keep kind and part in every selection/omission identity."""
    return (
        message.session,
        message.kind,
        "item" if message.item is not None else "position",
        message.item if message.item is not None else message.position,
        message.part,
    )


def project_source(source: SourceSession, profile: MaterialProfile = DEFAULT_MATERIAL_PROFILE) -> SourceSession:
    """Projection precedes signal sorting, grouping, and budget allocation."""
    return replace(
        source,
        messages=tuple(message for message in source.messages if message.kind in profile.source_kinds),
        annotations=tuple(
            annotation
            for annotation in source.annotations
            if (profile.signal_kinds is None or annotation.kind in profile.signal_kinds)
        ),
        related_refs=(),
    )


def project_sources(
    sources: Sequence[SourceSession], profile: MaterialProfile = DEFAULT_MATERIAL_PROFILE
) -> tuple[SourceSession, ...]:
    return tuple(projected for source in sources if (projected := project_source(source, profile)).messages)


def _source_order(message: SourceMessage) -> tuple[int, int]:
    return message.position, message.part


def signal_neighborhood(source: SourceSession) -> frozenset[SourceIdentity]:
    """The same structural neighborhood drives priority and omission counts."""
    nonusers = tuple(sorted((message for message in source.messages if message.kind != "user"), key=_source_order))
    neighbors: set[SourceIdentity] = set()
    for annotation in source.annotations:
        if annotation.kind == "user_interrupt":
            preceding = [
                message
                for message in nonusers
                if (message.position, message.part) < (annotation.position, annotation.part)
            ]
            neighbors.update(source_identity(message) for message in preceding[-3:])
        elif annotation.kind == "tool_failures_then_success" and annotation.start_position is not None:
            first = (annotation.start_position, annotation.start_part)
            last = (annotation.position, annotation.part)
            neighbors.update(
                source_identity(message) for message in nonusers if first <= (message.position, message.part) <= last
            )
            following = next(
                (
                    message
                    for message in nonusers
                    if message.kind == "assistant" and (message.position, message.part) > last
                ),
                None,
            )
            if following is not None:
                neighbors.add(source_identity(following))
    return frozenset(neighbors)


def ordered_sources(
    sources: Sequence[SourceSession], *, profile: MaterialProfile = DEFAULT_MATERIAL_PROFILE
) -> tuple[SourceSession, ...]:
    """Stable signal priority over the specified newest-first base ordering."""
    return tuple(
        sorted(
            project_sources(sources, profile),
            key=lambda s: (not bool(s.annotations), -s.revision.updated_ns, s.key.host, s.key.session),
        )
    )


def conflicting_sessions(sources: Sequence[SourceSession]) -> frozenset[str]:
    """Cross-host session collisions cannot be repaired by prefixing quote ids."""
    hosts: dict[str, set[str]] = {}
    for source in sources:
        hosts.setdefault(source.key.session, set()).add(source.key.host)
    return frozenset(session for session, values in hosts.items() if len(values) > 1)


def select_members(
    sources: Sequence[SourceSession],
    caps: Mapping[SessionKey, int] | None = None,
    *,
    profile: MaterialProfile = DEFAULT_MATERIAL_PROFILE,
) -> tuple[tuple[SourceSession, ...], ...]:
    """Select members independently from rendering; never mix hosts in a batch."""
    groups: list[tuple[SourceSession, ...]] = []
    current: list[SourceSession] = []
    limit = MAX_SESSIONS
    for source in ordered_sources(sources, profile=profile):
        cap = min(MAX_SESSIONS, (caps or {}).get(source.key, MAX_SESSIONS))
        if cap <= 0:
            raise ExtractionError("watermark_invalid", "A batch session cap must be positive.")
        if any(message.kind == "tool_result" for message in source.messages):
            if current:
                groups.append(tuple(current))
                current = []
                limit = MAX_SESSIONS
            groups.append((source,))
            continue
        prospective_limit = min(limit, cap)
        if current and (current[0].key.host != source.key.host or len(current) >= prospective_limit):
            groups.append(tuple(current))
            current = []
            limit = MAX_SESSIONS
        limit = min(limit, cap)
        current.append(source)
    if current:
        groups.append(tuple(current))
    return tuple(groups)


def _display_message(message: SourceMessage) -> tuple[SourceMessage, int]:
    available = MAX_MESSAGE_CHARS
    fragments: list[str] = []
    original = sum(map(len, message.fragments))
    for fragment in message.fragments:
        if available <= 0:
            break
        selected = fragment[:available]
        if selected:
            fragments.append(selected)
            available -= len(selected)
    return replace(message, fragments=tuple(fragments)), original - sum(map(len, fragments))


def _annotation(annotation: SourceAnnotation) -> str:
    attrs = [f'kind="{escape(annotation.kind, quote=True)}"']
    if annotation.item is not None:
        attrs.append(f'item="{escape(annotation.item, quote=True)}"')
    attrs.append(f'position="{annotation.position}"')
    return "<structure_signal " + " ".join(attrs) + "/>"


def _render_source(source: SourceSession, messages: Sequence[SourceMessage], truncated: set[int]) -> str:
    at = next((message.at[:10] for message in messages if message.at), None)
    date = at or datetime.fromtimestamp(source.revision.updated_ns / 1_000_000_000, UTC).date().isoformat()
    lines = [f"## {source.key.session} {date}", f"Host: {source.key.host}"]
    placed: dict[int, list[SourceAnnotation]] = {}
    for annotation in source.annotations:
        successor = next((message for message in messages if message.position >= annotation.position), None)
        if successor is None:
            lines.append(_annotation(annotation))
        else:
            placed.setdefault(successor.position, []).append(annotation)
    for message in messages:
        lines.extend(_annotation(annotation) for annotation in placed.get(message.position, ()))
        lines.append(f"Message item={json.dumps(message.item, ensure_ascii=True)} position={message.position}")
        for number, fragment in enumerate(message.fragments, 1):
            lines.extend((f"Fragment {number}:", fragment, "End fragment."))
        if message.position in truncated:
            lines.append("…[truncated]")
    return "\n".join(lines)


def _material_counts(sources: Sequence[SourceSession], displayed: Sequence[SourceMessage]) -> tuple[MaterialCount, ...]:
    retained = {source_identity(message): message for message in displayed}
    counts: list[MaterialCount] = []
    for kind in ("user", "assistant", "tool_result"):
        originals = [message for source in sources for message in source.messages if message.kind == kind]
        shown = [retained[source_identity(message)] for message in originals if source_identity(message) in retained]
        omitted_characters = sum(sum(map(len, message.fragments)) for message in originals) - sum(
            sum(map(len, message.fragments)) for message in shown
        )
        counts.append(MaterialCount(kind, len(shown), len(originals) - len(shown), omitted_characters))
    return tuple(counts)


def _with_coverage(batch: ExtractionBatch) -> ExtractionBatch:
    retained = frozenset(source_identity(message) for message in batch.source_index.view.messages)
    omitted = tuple(
        message for source in batch.sources for message in source.messages if source_identity(message) not in retained
    )
    neighborhoods = frozenset(identity for source in batch.sources for identity in signal_neighborhood(source))
    counts = _material_counts(batch.sources, batch.source_index.view.messages)
    return replace(
        batch,
        material_counts=counts,
        omitted_error_results=sum(
            message.kind == "tool_result" and dict(message.attributes).get("is_error") == "true" for message in omitted
        ),
        omitted_signal_neighbors=len(neighborhoods - retained),
        omitted_assistant_messages=sum(message.kind == "assistant" for message in omitted),
    )


def render_batch(
    project: MemoryScope,
    sources: Sequence[SourceSession],
    budget: int,
    *,
    count_tokens: Callable[[str], int] | None = None,
    profile: MaterialProfile = DEFAULT_MATERIAL_PROFILE,
    oversize_selection: OversizeSelection = "chronological",
) -> BatchRendering:
    """Truncate first, then render and index exactly the same fragments."""
    sources = project_sources(sources, profile)
    if budget <= 0 or not sources:
        raise ExtractionError("input_budget_exceeded", "A batch needs enough budget for at least one displayed quote.")
    if (
        any(source.project != project or not source.messages for source in sources)
        or len({source.key.host for source in sources}) != 1
    ):
        raise ExtractionError("invalid_batch", "A batch must contain one project and one host.")
    budget = min(profile.material_limit, budget)
    count = count_tokens or MixedLanguageTokenizer().count_tokens
    members: list[SourceSession] = []
    views: list[SourceMessage] = []
    blocks: list[str] = []
    omitted_messages = omitted_characters = 0
    for source in sources:
        contiguous = []
        for original in source.messages:
            pair = _display_message(original)
            contiguous.append(pair)
            if pair[1]:
                break
        pairs = tuple(contiguous)
        messages = [message for message, _ in pairs]
        truncated = {message.position for message, omitted in pairs if omitted}
        block = _render_source(source, messages, truncated)
        proposed = "\n\n".join((*blocks, block))
        if count(proposed) > budget:
            if members:
                break
            # An oversized session owns this batch. Select whole displayed
            # messages in a deterministic direction; a resumed run walks the
            # oldest uncovered messages first so every pass makes progress.
            selected: list[SourceMessage] = []
            candidates = messages if oversize_selection == "chronological" else list(reversed(messages))
            for message in candidates:
                trial = [message, *selected] if oversize_selection != "chronological" else [*selected, message]
                trial_block = _render_source(source, trial, truncated)
                if count(trial_block) > budget:
                    break
                selected = trial
            if not selected:
                raise ExtractionError(
                    "input_budget_exceeded", "The material budget cannot fit one displayed user message."
                )
            messages = selected
            block = _render_source(source, messages, truncated)
            omitted_messages += len(source.messages) - len(messages)
        selected_positions = {message.position for message in messages}
        omitted_characters += sum(
            sum(map(len, message.fragments))
            for message in source.messages
            if message.position not in selected_positions
        )
        omitted_characters += sum(omitted for message, omitted in pairs if message.position in selected_positions)
        members.append(source)
        views.extend(messages)
        blocks.append(block)
        if len(messages) < len(source.messages):
            break
    material = "\n\n".join(blocks)
    batch = ExtractionBatch(
        project,
        tuple(members),
        material,
        SourceIndex(ConversationView(tuple(views), None, sources[0].key.host)),
        omitted_messages,
        omitted_characters,
        count(material),
    )
    return BatchRendering(_with_coverage(batch), tuple(sources[len(members) :]))


def build_batches(
    project: MemoryScope,
    sources: Sequence[SourceSession],
    budget: int,
    *,
    caps: Mapping[SessionKey, int] | None = None,
    count_tokens: Callable[[str], int] | None = None,
    max_batches: int = MAX_BATCHES,
    profile: MaterialProfile = DEFAULT_MATERIAL_PROFILE,
    oversize_selection: OversizeSelection = "chronological",
) -> tuple[ExtractionBatch, ...]:
    """Bounded serial plan; deferred members are candidates on the next run."""
    batches: list[ExtractionBatch] = []
    for members in select_members(sources, caps, profile=profile):
        remaining = members
        while remaining and len(batches) < max_batches:
            rendered = render_batch(
                project,
                remaining,
                budget,
                count_tokens=count_tokens,
                profile=profile,
                oversize_selection=oversize_selection,
            )
            batches.append(rendered.batch)
            remaining = rendered.remaining
        if len(batches) >= max_batches:
            break
    return tuple(batches)
