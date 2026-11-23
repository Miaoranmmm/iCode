# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.

"""Topic names used only for organizing and discovering saved memories."""

from __future__ import annotations

from typing import Final

MAX_TOPIC_CHARS: Final = 24
_LINE_BREAKS: Final = frozenset("\n\r\v\f\x1c\x1d\x1e\x85\u2028\u2029")


def topic_key(topic: str) -> str:
    """The identity shared by topic grouping and matching."""
    return topic.strip().casefold()


def topic_problems(topic: str | None) -> list[str]:
    """Optional topic validation, shared by writes and stored-entry reads."""
    if topic is None:
        return []
    if not isinstance(topic, str):
        return ["topic must be text"]
    problems = []
    if not topic.strip():
        problems.append("topic must not be empty")
    if len(topic) > MAX_TOPIC_CHARS:
        problems.append(f"topic is over {MAX_TOPIC_CHARS} characters")
    if any(char in _LINE_BREAKS for char in topic):
        problems.append("topic must be one line")
    return problems
