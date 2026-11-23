# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.

"""Model-facing topic navigation, recency, and independent output budgets."""

from __future__ import annotations

from dataclasses import replace

from chrys.foundation.text.tokenizer import TOKEN_UNITS_PER_TOKEN, MixedLanguageTokenizer
from chrys.service.memory.operations import CatalogSnapshot, SaveOutcome
from chrys.service.memory.render import (
    IN_USE_TOKEN_BUDGET,
    TOPIC_TABLE_BUDGET,
    TOPIC_TOKEN_BUDGET,
    render_catalog,
    render_catalog_line,
    render_entry,
    render_in_use,
    render_saved,
    render_topic,
)
from chrys.service.memory.storage.store import CatalogItem, MemoryEntry, StoredMemory
from chrys.service.memory.tuning import V0

AT = "2026-11-01T00:00:00Z"
TOKENIZER = MixedLanguageTokenizer()


def item(index: int, *, topic: str | None = "Memory", title: str = "A saved finding") -> CatalogItem:
    return CatalogItem(f"project:{index:012x}", "intent", title, None, AT, topic)


def units(text: str) -> int:
    return TOKENIZER.count_token_units(text)


def test_no_topics_leave_both_catalog_modes_identical() -> None:
    snapshot = CatalogSnapshot((item(1, topic=None), item(2, topic=None)), ())
    assert render_catalog(snapshot, topics=True) == render_catalog(snapshot, topics=False)
    assert render_catalog(CatalogSnapshot((), ()), topics=True) is None


def test_topic_table_combines_scopes_uses_newest_spelling_and_activity() -> None:
    old = item(1, topic="Memory")
    new = replace(item(2, topic="MEMORY"), updated="2026-11-02T00:00:00Z")
    global_item = replace(item(3, topic=" memory "), ref="global:000000000003")
    recent = replace(item(4, topic="Recent"), updated="2026-11-03T00:00:00Z")
    tied = replace(item(5, topic="A tie"), updated="2026-11-03T00:00:00Z")
    snapshot = CatalogSnapshot((old, new, recent, tied, item(6, topic=None)), (global_item,))
    plain = render_catalog(snapshot)
    text = render_catalog(snapshot, topics=True, latest_used={old.ref: "2026-11-04T00:00:00Z"})
    assert plain is not None and text is not None
    assert "Topics (" not in plain
    table = text[text.index("Topics (") : text.index("</memory_catalog>")]
    assert table.splitlines()[1:] == ["- MEMORY · 3 entries", "- A tie · 1 entries", "- Recent · 1 entries"]
    assert text.index("- project:") < text.index("Topics (") < text.index("</memory_catalog>")
    assert units(table) <= TOPIC_TABLE_BUDGET * TOKEN_UNITS_PER_TOKEN


def topic_table(text: str) -> list[str]:
    return text[text.index("Topics (") : text.index("</memory_catalog>")].splitlines()


def test_topics_without_a_row_still_show_their_names_in_activity_order() -> None:
    items = tuple(item(index, topic=f"Topic {index:03d}") for index in range(80))
    snapshot = CatalogSnapshot(items, ())
    text = render_catalog(snapshot, topics=True, latest_used={items[-1].ref: "2026-11-04T00:00:00Z"})
    assert text is not None
    table = topic_table(text)
    rows = [line.split(" · ")[0].removeprefix("- ") for line in table if line.startswith("- ")]
    assert table[-1].startswith("Other topics: ") and table[-1].endswith(".")
    names = table[-1].removeprefix("Other topics: ").removesuffix(".").split("; ")
    # Every topic is named once: the most active has a row, the rest keep the same order.
    assert rows[0] == "Topic 079"
    assert rows + names == ["Topic 079", *(f"Topic {index:03d}" for index in range(79))]
    assert "more topics not listed" not in text
    assert units("\n".join(table) + "\n") <= TOPIC_TABLE_BUDGET * TOKEN_UNITS_PER_TOKEN
    assert units(text) <= V0.catalog_budget * TOKEN_UNITS_PER_TOKEN


def test_names_that_do_not_fit_are_counted_after_the_most_active_names() -> None:
    items = tuple(item(index, topic=f"Area {index:03d} " + "x" * 15) for index in range(200))
    text = render_catalog(CatalogSnapshot(items, ()), topics=True)
    assert text is not None
    table = topic_table(text)
    assert not any(line.startswith("- ") for line in table)
    names = table[1].removeprefix("Other topics: ").removesuffix(".").split("; ")
    assert names == [items[index].topic for index in range(len(names))]
    assert table[2] == f"{200 - len(names)} more topics not listed."
    assert units("\n".join(table) + "\n") <= TOPIC_TABLE_BUDGET * TOKEN_UNITS_PER_TOKEN


def test_catalog_entries_receive_actual_remaining_budget_and_correct_topic_missing_count() -> None:
    items = tuple(item(index, title="x" * 140) for index in range(100))
    snapshot = CatalogSnapshot(items, ())
    tuning = replace(V0, catalog_budget=700)
    text = render_catalog(snapshot, tuning=tuning, topics=True)
    assert text is not None
    rows = [line + "\n" for line in text.splitlines() if line.startswith("- project:")]
    missing = 100 - len(rows)
    assert f"- Memory · 100 entries · {missing} not listed above\n" in text
    assert f"{missing} more entries not listed (100 in total). Expand a topic from the table below" in text
    assert "memory_search" in text
    assert units(text) <= 700 * TOKEN_UNITS_PER_TOKEN
    # The table is small: reserving its entire maximum would discard several fitting rows.
    assert units("".join(rows)) > (700 - 300) * TOKEN_UNITS_PER_TOKEN
    assert 700 * TOKEN_UNITS_PER_TOKEN - units(text) < units(render_catalog_line(items[len(rows)]))


def test_topic_expansion_matches_normalized_name_and_catalog_row_order() -> None:
    first = item(1, topic="Memory")
    second = replace(item(2, topic="MEMORY"), updated="2026-11-02T00:00:00Z")
    engineering = replace(item(3, topic="memory"), type="engineering", updated="2026-11-03T00:00:00Z")
    snapshot = CatalogSnapshot((second, engineering, item(4, topic="Other")), (first,))
    text = render_topic(snapshot, "  mEmOrY  ", {first.ref: "2026-11-04T00:00:00Z"})
    assert text == (
        "Topic: memory · 3 entries\n"
        + render_catalog_line(first)
        + render_catalog_line(second)
        + render_catalog_line(engineering)
    )


def test_topic_expansion_limits_output_and_explains_empty_results() -> None:
    items = tuple(item(index, title="x" * 100) for index in range(300))
    text = render_topic(CatalogSnapshot(items, ()), "Memory")
    listed = sum(line.startswith("- project:") for line in text.splitlines())
    assert f"{300 - listed} more not listed.\n" in text
    assert units(text) <= TOPIC_TOKEN_BUDGET * TOKEN_UNITS_PER_TOKEN
    available = CatalogSnapshot(tuple(item(index, topic=f"Area {index:02d}") for index in range(35)), ())
    empty = render_topic(available, "Unknown")
    assert empty.startswith('No entries for topic "Unknown".')
    assert "Area 00" in empty and "Area 29" in empty and "Area 30" not in empty
    assert "Available topics (up to 30): none." in render_topic(CatalogSnapshot((), ()), "Unknown")


def test_in_use_keeps_read_recency_and_has_its_own_budget() -> None:
    assert render_in_use(()) is None
    items = (item(2), item(1))
    text = render_in_use(items)
    assert text is not None
    assert text.startswith(
        "<memory_in_use>\nEntries this session read with memory_read before the conversation was compacted"
    )
    assert "Read an entry again with memory_read before relying on it." in text
    assert text.endswith(render_catalog_line(items[0]) + render_catalog_line(items[1]) + "</memory_in_use>")
    large = tuple(item(index, title="x" * 150) for index in range(100))
    text = render_in_use(large)
    assert text is not None
    count = sum(line.startswith("- project:") for line in text.splitlines())
    assert f"{100 - count} more not listed.\n</memory_in_use>" in text
    assert units(text) <= IN_USE_TOKEN_BUDGET * TOKEN_UNITS_PER_TOKEN


def test_read_and_save_echo_optional_topic_without_changing_untagged_text() -> None:
    entry = MemoryEntry("000000000001", "project", AT, AT, "engineering", "Title", "Body", "model")
    stored = StoredMemory(entry, "v1")
    plain = render_entry(stored)
    tagged = render_entry(replace(stored, entry=replace(entry, topic="Memory")))
    assert tagged == plain.replace("Title: Title\n", "Title: Title\nTopic: Memory\n")
    outcome = SaveOutcome(entry.ref, "v1", "created", entry.type, entry.title, None, ())
    assert render_saved(replace(outcome, topic="Memory")) == render_saved(outcome).replace(
        "Title: Title\n", "Title: Title\nTopic: Memory\n"
    )
