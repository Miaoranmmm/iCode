# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.

"""Original dialogue and workspace routing shared by iCode's memory entry points."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Final

from chrys.foundation.models.history_markers import HistoryMarkerKind
from chrys.foundation.models.turns import is_continuation_message
from chrys.foundation.platform import get_platform
from chrys.foundation.trajectory.metadata import read_analytics_item_id
from chrys.service.memory.verification import SourceMessage

if TYPE_CHECKING:
    from collections.abc import Sequence

    from chrys.kernel import Message
    from chrys.service.profiles.models.schema import ModelProfile

ICODE_MEMORY_HOST: Final = "icode"
MEMORY_CATALOG_PREFIX: Final = "memory_catalog."
LIVE_USER_MESSAGES_KEY: Final = "chrys_memory_live_user_messages"


@dataclass(frozen=True, slots=True)
class PersistedMemoryTurn:
    session_id: str
    session_dir: Path
    project_dir: str
    profile: ModelProfile
    items: tuple[str, ...]


def memory_root(override: str) -> Path:
    root = Path(override) if override else get_platform().config_dir / "memory-v2"
    if not root.is_absolute():
        raise ValueError("The memory directory must be absolute.")
    return root


def source_dialogue(session_id: str, messages: Sequence[Message]) -> tuple[SourceMessage, ...]:
    """Project original dialogue, skipping synthetic history and duplicate occurrences."""
    seen: set[str] = set()
    result: list[SourceMessage] = []
    for position, message in enumerate(messages, 1):
        props = message.additional_properties
        item = read_analytics_item_id(props)
        if not item or item in seen or props.get(HistoryMarkerKind.KEY) or is_continuation_message(message):
            continue
        if message.role == "user":
            typed = props.get(HistoryMarkerKind.TYPED_TEXT_KEY)
            text = typed if isinstance(typed, str) else message.text
            kind = "user"
        elif message.role == "assistant":
            text = message.text
            kind = "assistant"
        else:
            continue
        if text and text.strip():
            result.append(SourceMessage(session_id, position, (text,), kind=kind, item=item))
            seen.add(item)
    return tuple(result)
