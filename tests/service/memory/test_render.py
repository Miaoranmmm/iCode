# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.

"""Pinned-first catalog rendering: whole summaries and a bounded pinned block."""

from __future__ import annotations

import pytest

from chrys.foundation.text.tokenizer import TOKEN_UNITS_PER_TOKEN, MixedLanguageTokenizer
from chrys.service.memory.limits import CATALOG_TOKEN_BUDGET, MAX_PINNED_SUMMARY_CHARS, pinned_budget
from chrys.service.memory.operations import CatalogSnapshot, DeleteOutcome
from chrys.service.memory.render import render_catalog, render_deleted, render_workspace_catalog
from chrys.service.memory.storage.store import CatalogItem


def item(
    ref: str,
    *,
    title: str = "Title",
    body: str = "Body",
    pinned: bool = False,
    applies_when: str | None = None,
    updated: str = "2026-12-01T00:00:00Z",
) -> CatalogItem:
    return CatalogItem(
        ref=ref,
        title=title,
        updated=updated,
        created=updated,
        pinned=pinned,
        applies_when=applies_when,
        body=body,
    )


def snapshot(*items: CatalogItem) -> CatalogSnapshot:
    return CatalogSnapshot(project=tuple(items), global_=())


def test_an_empty_catalog_renders_nothing() -> None:
    assert render_catalog(CatalogSnapshot(project=(), global_=())) is None


def test_a_short_pinned_summary_is_shown_whole() -> None:
    summary = "短" * MAX_PINNED_SUMMARY_CHARS
    text = render_catalog(snapshot(item("project:aaaaaaaaaaaa", title="Pinned", body=summary, pinned=True)))
    assert text is not None
    assert "Pinned (always apply):" in text
    assert summary in text
    assert "Pinned: " in text


def test_an_over_long_pinned_summary_falls_back_instead_of_truncating() -> None:
    summary = "长" * (MAX_PINNED_SUMMARY_CHARS + 1)
    text = render_catalog(snapshot(item("project:aaaaaaaaaaaa", title="Pinned", body=summary, pinned=True)))
    assert text is not None
    assert summary not in text
    assert summary[:60] not in text
    assert "summary is long; read it in full with memory_read" in text
    assert "Pinned" in text


def test_a_short_summary_with_a_long_condition_falls_back_instead_of_showing_half_a_rule() -> None:
    summary = "短" * (MAX_PINNED_SUMMARY_CHARS - 20)
    condition = "长" * 40
    text = render_catalog(
        snapshot(
            item(
                "project:aaaaaaaaaaaa",
                title="Pinned",
                body=summary,
                pinned=True,
                applies_when=condition,
            )
        )
    )
    assert text is not None
    assert condition not in text
    assert "summary is long; read it in full with memory_read" in text


def test_a_long_cjk_summary_is_not_cut_mid_sentence() -> None:
    summary = "这是一条很长的记忆规则。用来验证置顶摘要不会在半句话处被截断。" * 4
    text = render_catalog(snapshot(item("global:bbbbbbbbbbbb", title="规则", body=summary, pinned=True)))
    assert text is not None
    # No prefix of the summary may appear: the entry is either whole or a link.
    for length in (40, 80, 120, 200):
        assert summary[:length] not in text
    assert "memory_read" in text


def test_the_pinned_block_stays_inside_two_fifths_of_the_budget() -> None:
    budget = 200
    pinned_items = [
        item(f"project:{index:012x}", title="置顶规则" * 6, body="短", pinned=True) for index in range(1, 12)
    ]
    unpinned = [item(f"project:{index:012x}", title="普通条目" * 6) for index in range(20, 40)]
    text = render_catalog(snapshot(*pinned_items, *unpinned), budget=budget)
    assert text is not None
    start = text.index("Pinned (always apply):") + len("Pinned (always apply):")
    end = text.index("Other memories:")
    pinned_block = text[start:end]
    tokenizer = MixedLanguageTokenizer()
    assert tokenizer.count_token_units(pinned_block) <= pinned_budget(budget) * TOKEN_UNITS_PER_TOKEN
    assert "Other memories:" in text
    assert "more entries not listed" in text
    assert tokenizer.count_token_units(text) <= budget * TOKEN_UNITS_PER_TOKEN


def test_pinned_overflow_moves_the_item_into_the_ordinary_list() -> None:
    budget = 400
    pinned = item("project:aaaaaaaaaaaa", title="A" * 800, body="body", pinned=True)
    plain = item("project:bbbbbbbbbbbb", title="Plain")
    text = render_catalog(snapshot(pinned, plain), budget=budget)
    assert text is not None
    assert "Other memories:" in text
    assert "- project:aaaaaaaaaaaa —" in text


def test_ordering_is_deterministic_for_equal_timestamps() -> None:
    same = "2026-12-01T00:00:00Z"
    text = render_catalog(
        snapshot(
            item("project:cccccccccccc", updated=same),
            item("global:bbbbbbbbbbbb", updated=same),
            item("project:aaaaaaaaaaaa", updated=same),
        ),
        budget=CATALOG_TOKEN_BUDGET,
    )
    assert text is not None
    assert text.index("global:bbbbbbbbbbbb") < text.index("project:aaaaaaaaaaaa") < text.index("project:cccccccccccc")


def test_the_workspace_catalog_carries_no_maintenance_notice() -> None:
    text = render_workspace_catalog(snapshot(item("project:aaaaaaaaaaaa")))
    assert text is not None
    assert "maintenance" not in text.lower()
    assert "No background maintenance" not in text


def test_deleted_rendering_names_the_ref_and_title() -> None:
    assert render_deleted(DeleteOutcome(ref="project:aaaaaaaaaaaa", title="Rule")) == (
        "Deleted project:aaaaaaaaaaaa (Rule)."
    )


@pytest.mark.parametrize("budget", [CATALOG_TOKEN_BUDGET, 400, 2000])
def test_output_never_exceeds_its_budget(budget: int) -> None:
    items = [item(f"project:{index:012x}", title="条目" * 10, body="规则" * 30) for index in range(40)]
    text = render_catalog(snapshot(*items), budget=budget)
    assert text is not None
    assert MixedLanguageTokenizer().count_token_units(text) <= budget * TOKEN_UNITS_PER_TOKEN


def test_large_overflow_stays_within_budget_without_quadratic_recounting(monkeypatch: pytest.MonkeyPatch) -> None:
    calls = 0
    real = MixedLanguageTokenizer.count_token_units

    def counted(self: MixedLanguageTokenizer, text: str) -> int:
        nonlocal calls
        calls += 1
        return real(self, text)

    monkeypatch.setattr(MixedLanguageTokenizer, "count_token_units", counted)
    items = [item(f"project:{index:012x}", title=f"Entry {index} " + "规则" * 12) for index in range(250)]
    text = render_catalog(snapshot(*items), budget=400)
    assert text is not None
    assert "more entries not listed" in text
    assert real(MixedLanguageTokenizer(), text) <= 400 * TOKEN_UNITS_PER_TOKEN
    # Linear in the number of items (two passes at most), not O(N^2) (~30,000 calls).
    assert calls < 1000
