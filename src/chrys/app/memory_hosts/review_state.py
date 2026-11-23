# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.

"""Private review checkpoints shared by the hook and review runner."""

from __future__ import annotations

import errno
import json
import math
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path
from typing import Any

from chrys.app.memory_hosts.runtime_files import ensure_private_directory
from chrys.foundation.platform.files import atomic_write_owner_only_bytes, secure_open_owner_only_binary

# Whole-library review policy version: a changed policy drops every review record.
REVIEW_VERSION = "review-v4"

# About one review window of entries: a 30k-token window held about 40 to 70 entries in the evaluation.
WINDOW_FILL_COUNT = 50


@dataclass(frozen=True, slots=True)
class ReviewRecord:
    """One entry's recorded review: the exact version examined and when."""

    version: str
    at: float


@dataclass
class ReviewState:
    # Per-entry review records, pruned to the active entries on every run.
    reviewed: dict[str, ReviewRecord] = field(default_factory=dict)
    # How many active entries the next run would window; the hook reads this for cadence.
    pending_count: int = 0
    # Consecutive successful runs that examined a window and recorded no new review.
    idle_runs: int = 0
    policy: str = ""
    success_at: float = 0
    failures: int = 0
    failed_snapshot: dict[str, str] = field(default_factory=dict)
    failed_policy: str = ""
    paused: bool = False
    failed_writes: dict[str, str] = field(default_factory=dict)


_STATE_FIELDS = frozenset(item.name for item in fields(ReviewState))


def state_path(root: Path, project_id: str) -> Path:
    return root / "review" / "states" / f"{project_id}.json"


def load_state(root: Path, project_id: str) -> ReviewState:
    try:
        with secure_open_owner_only_binary(state_path(root, project_id)) as handle:
            data = json.load(handle)
        if not isinstance(data, dict):
            raise ValueError("Invalid review state")
        # A state file from an older policy keeps its failure bookkeeping; unknown keys are ignored.
        known = {key: value for key, value in data.items() if key in _STATE_FIELDS}
        state = ReviewState(**known)
        for snapshot in (state.failed_snapshot, state.failed_writes):
            if not isinstance(snapshot, dict) or any(
                not isinstance(k, str) or not isinstance(v, str) for k, v in snapshot.items()
            ):
                raise ValueError("Invalid snapshot")
        if (
            not isinstance(state.success_at, (int, float))
            or isinstance(state.success_at, bool)
            or not math.isfinite(state.success_at)
            or not isinstance(state.failures, int)
            or state.failures < 0
            or not isinstance(state.pending_count, int)
            or state.pending_count < 0
            or not isinstance(state.idle_runs, int)
            or state.idle_runs < 0
        ):
            raise ValueError("Invalid review clock")
        if not isinstance(state.paused, bool):
            raise ValueError("Invalid review pause")
        if not isinstance(state.policy, str) or not isinstance(state.failed_policy, str):
            raise ValueError("Invalid review policy")
        state.reviewed = _records(state.reviewed)
        return state
    except OSError as error:
        if error.errno != errno.ENOENT:
            raise
        return ReviewState()
    except TypeError, ValueError:
        # Corrupt checkpoints cannot certify that a library has been reviewed.
        return ReviewState()


def _records(raw: Any) -> dict[str, ReviewRecord]:
    if not isinstance(raw, dict):
        raise ValueError("Invalid review records")
    records: dict[str, ReviewRecord] = {}
    for ref, record in raw.items():
        if not isinstance(ref, str) or not ref or not isinstance(record, dict):
            raise ValueError("Invalid review records")
        version, at = record.get("version"), record.get("at")
        if (
            not isinstance(version, str)
            or not version
            or not isinstance(at, (int, float))
            or isinstance(at, bool)
            or not math.isfinite(at)
        ):
            raise ValueError("Invalid review records")
        records[ref] = ReviewRecord(version, float(at))
    return records


def save_state(root: Path, project_id: str, state: ReviewState) -> None:
    ensure_private_directory(root / "review")
    ensure_private_directory(root / "review" / "states")
    atomic_write_owner_only_bytes(
        state_path(root, project_id), json.dumps(asdict(state)).encode("utf-8"), create_parents=False
    )
