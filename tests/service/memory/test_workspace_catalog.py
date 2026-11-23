# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.

"""The workspace directory reserves context for rules, new entries and topics."""

from __future__ import annotations

from dataclasses import replace

from chrys.foundation.text.tokenizer import TOKEN_UNITS_PER_TOKEN, MixedLanguageTokenizer
from chrys.service.memory.operations import CatalogSnapshot
from chrys.service.memory.render import (
    NEW_TOKEN_BUDGET,
    RULES_TOKEN_BUDGET,
    TOPIC_TABLE_BUDGET,
    render_catalog,
    render_workspace_catalog,
)
from chrys.service.memory.storage.store import CatalogItem
from chrys.service.memory.tuning import V0

AT = "2026-11-01T00:00:00Z"
TOKENIZER = MixedLanguageTokenizer()


def item(index: int, *, topic: str | None = "Storage", title: str = "Keep durable state") -> CatalogItem:
    return CatalogItem(f"project:{index:012x}", "intent", title, "When saving files", AT, topic, AT)


def units(text: str) -> int:
    return TOKENIZER.count_token_units(text)


def section(text: str, header: str, following: str) -> str:
    return text[text.index(header) : text.index(following)]


def test_three_sections_show_only_active_rules_and_keep_model_guidance_out_of_legacy_catalog() -> None:
    selected, fresh, ordinary = item(1), item(2, topic=None), item(3, topic="Tools")
    snapshot = CatalogSnapshot((selected, fresh, ordinary), ())
    text = render_workspace_catalog(snapshot, rules=(selected.ref, "project:ffffffffffff"))
    assert text is not None
    assert text.index("Rules that apply across tasks:") < text.index("New since the last review:")
    assert text.index("New since the last review:") < text.index("Topics (")
    rules = section(text, "Rules that apply across tasks:", "New since the last review:")
    assert rules.splitlines() == ["Rules that apply across tasks:", f"- {selected.ref} intent — {selected.title}"]
    assert "ffffffffffff" not in text
    assert "applies:" not in text
    assert ordinary.ref not in text
    assert "- Storage · 1 entries\n- Tools · 1 entries\n" in text
    assert "not listed above" not in text and "Other topics" not in text
    assert "exact words in quotes" in text and "title and body summarize" in text
    assert "If they disagree, the quotes take precedence." in text
    old = render_catalog(snapshot)
    assert old is not None and "An intent entry holds the user's words" in old
    assert "exact words in quotes" not in old


def test_empty_sections_disappear_and_untopiced_entries_are_new() -> None:
    assert render_workspace_catalog(CatalogSnapshot((), ())) is None
    text = render_workspace_catalog(CatalogSnapshot((item(1),), ()))
    assert text is not None
    assert "Rules that apply across tasks:" not in text
    assert "New since the last review:" not in text
    text = render_workspace_catalog(CatalogSnapshot((item(2, topic=None),), ()))
    assert text is not None
    assert "New since the last review:" in text
    assert "Rules that apply across tasks:" not in text and "Topics (" not in text


def test_untopiced_selected_rule_is_listed_once_and_excluded_from_new_entries() -> None:
    selected, fresh = item(1, topic=None), item(2, topic=None)
    text = render_workspace_catalog(CatalogSnapshot((selected, fresh), ()), rules=(selected.ref, selected.ref))
    assert text is not None
    assert text.count(selected.ref) == 1
    assert text.count(fresh.ref) == 1
    rules_text = section(text, "Rules that apply across tasks:", "New since the last review:")
    new_text = section(text, "New since the last review:", "</memory_catalog>")
    assert selected.ref in rules_text and selected.ref not in new_text
    assert fresh.ref in new_text and fresh.ref not in rules_text
    text = render_workspace_catalog(CatalogSnapshot((selected,), ()), rules=(selected.ref,))
    assert text is not None and text.count(selected.ref) == 1
    assert "New since the last review:" not in text


def test_new_entries_sort_by_created_even_when_old_content_was_recently_updated() -> None:
    old = replace(item(1, topic=None), updated="2026-11-05T00:00:00Z")
    new = replace(item(2, topic=None), created="2026-11-03T00:00:00Z")
    text = render_workspace_catalog(CatalogSnapshot((old, new), ()), latest_used={old.ref: "2026-11-09T00:00:00Z"})
    assert text is not None and text.index(new.ref) < text.index(old.ref)


def test_section_caps_and_new_overflow_count_obey_total_budget() -> None:
    rules = tuple(item(index, title="A very explicit cross-task rule " * 10) for index in range(25))
    fresh = tuple(item(index + 100, topic=None, title="A newly learned finding " * 5) for index in range(20))
    text = render_workspace_catalog(CatalogSnapshot(rules + fresh, ()), rules=tuple(value.ref for value in rules))
    assert text is not None
    rules_text = section(text, "Rules that apply across tasks:", "New since the last review:")
    new_text = section(text, "New since the last review:", "Topics (")
    topic_text = section(text, "Topics (", "</memory_catalog>")
    listed = sum(f"- {value.ref} " in new_text for value in fresh)
    assert 0 < listed < len(fresh)
    assert f"{len(fresh) - listed} more new entries. Find them with memory_search.\n" in new_text
    assert units(rules_text) <= RULES_TOKEN_BUDGET * TOKEN_UNITS_PER_TOKEN
    assert units(new_text) <= NEW_TOKEN_BUDGET * TOKEN_UNITS_PER_TOKEN
    assert units(topic_text) <= TOPIC_TABLE_BUDGET * TOKEN_UNITS_PER_TOKEN
    assert units(text) <= V0.catalog_budget * TOKEN_UNITS_PER_TOKEN
    limited = render_workspace_catalog(
        CatalogSnapshot(rules + fresh, ()),
        rules=tuple(value.ref for value in rules),
        tuning=replace(V0, catalog_budget=500),
    )
    assert limited is not None and units(limited) <= 500 * TOKEN_UNITS_PER_TOKEN
    assert render_workspace_catalog(CatalogSnapshot((item(1),), ()), tuning=replace(V0, catalog_budget=1)) is None


def test_topic_table_lists_every_topic_with_counts_in_activity_order() -> None:
    items = tuple(item(index, topic=f"Topic {index:02d}") for index in range(20))
    text = render_workspace_catalog(CatalogSnapshot(items, ()), latest_used={items[-1].ref: "2026-11-04T00:00:00Z"})
    assert text is not None
    table = section(text, "Topics (", "</memory_catalog>")
    assert table.splitlines()[1:] == [
        "- Topic 19 · 1 entries",
        *(f"- Topic {index:02d} · 1 entries" for index in range(19)),
    ]
    assert units(table) <= TOPIC_TABLE_BUDGET * TOKEN_UNITS_PER_TOKEN


def test_only_a_table_over_its_cap_collapses_to_all_topic_names() -> None:
    items = tuple(item(index, topic=f"Topic {index:03d}") for index in range(80))
    text = render_workspace_catalog(CatalogSnapshot(items, ()))
    assert text is not None
    table = section(text, "Topics (", "</memory_catalog>")
    assert not any(line.startswith("- ") for line in table.splitlines())
    assert table.splitlines()[1].removesuffix(".").split("; ") == [value.topic for value in items]
    assert "Other topics" not in table and "more topics" not in table
    assert units(table) <= TOPIC_TABLE_BUDGET * TOKEN_UNITS_PER_TOKEN
