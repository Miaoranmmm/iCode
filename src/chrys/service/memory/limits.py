# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.

"""Shared budgets and advisory targets for stored memories.

Everything a caller may need to size memory output lives here, so the shape of
the catalog and the extraction budget never grow a private copy.
"""

from __future__ import annotations

import math
from typing import Final

# Advisory size of a project's active memories, including global entries.
ACTIVE_ENTRY_TARGET: Final = 150

# Catalog output: the default budget and the share the pinned block may use.
CATALOG_TOKEN_BUDGET: Final = 2000
PINNED_BUDGET_NUMERATOR: Final = 2
PINNED_BUDGET_DENOMINATOR: Final = 5
# A pinned entry's summary is shown whole or not at all; past this it links to memory_read.
MAX_PINNED_SUMMARY_CHARS: Final = 120
IN_USE_TOKEN_BUDGET: Final = 600

# Extraction: material sent to one model request.
MATERIAL_TOKEN_BUDGET: Final = 40_000
BATCH_CAP: Final = 3
EXTRACTION_MAX_TURNS: Final = 24
EXTRACTION_MAX_OUTPUT_TOKENS: Final = 16_384
EXTRACTION_TIMEOUT_SECONDS: Final = 600.0
CONTEXT_MARGIN_TOKENS: Final = 20_000
RELATED_ENTRY_CAP: Final = 20


def pinned_budget(budget_tokens: int) -> int:
    """The token units the pinned block may occupy: two fifths of the catalog budget."""
    return (budget_tokens * PINNED_BUDGET_NUMERATOR) // PINNED_BUDGET_DENOMINATOR


def extraction_material_budget(
    window_budget: int, max_output: int, fixed_input_tokens: int, *, max_material_tokens: int = MATERIAL_TOKEN_BUDGET
) -> int:
    """Material that fits beside the fixed input, output and a safe context margin."""
    budget = min(max_material_tokens, window_budget - max_output - CONTEXT_MARGIN_TOKENS - fixed_input_tokens)
    if budget <= 0:
        raise ValueError("Fixed extraction input exceeds the available context window.")
    return budget


def positive_int(value: object, name: str) -> int:
    """A configured positive integer, rejecting bools and non-finite spellings."""
    if type(value) is not int or value <= 0:
        raise ValueError(f"{name} must be a positive integer")
    return value


def finite_positive(value: object, name: str) -> float:
    """A finite positive number, rejecting bools and NaN/inf."""
    if isinstance(value, bool) or not isinstance(value, int | float) or not math.isfinite(value) or value <= 0:
        raise ValueError(f"{name} must be a finite positive number")
    return float(value)
