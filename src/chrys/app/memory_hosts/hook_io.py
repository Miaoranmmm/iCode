# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.

"""Bounded stdin reading shared by host hooks that must start without the runtime."""

from __future__ import annotations

import json
from collections.abc import Mapping
from typing import BinaryIO

STDIN_LIMIT = 2 * 1024 * 1024
_INPUT_CHUNK = 64 * 1024


def read_hook_input(stream: BinaryIO) -> Mapping[str, object] | None:
    """Drain oversized input to EOF without parsing a partial JSON object."""
    chunks: list[bytes] = []
    total = 0
    oversized = False
    while chunk := stream.read(_INPUT_CHUNK):
        total += len(chunk)
        if total > STDIN_LIMIT:
            oversized = True
            chunks.clear()
        if not oversized:
            chunks.append(chunk)
    if oversized:
        return None
    value = json.loads(b"".join(chunks))
    if not isinstance(value, dict):
        raise ValueError("Hook input must be an object.")
    return value
