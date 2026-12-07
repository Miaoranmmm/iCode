# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.

"""Directory cooldown claims and detached, globally serialized host extraction."""

from __future__ import annotations

import hashlib
import json
import math
import os
import subprocess
import sys
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from chrys.app.memory_hosts.runtime_files import ensure_private_directory, private_file_lock
from chrys.foundation.platform.files import (
    atomic_write_owner_only_bytes,
    read_owner_verified_bounded,
    secure_open_owner_only_append,
    secure_open_owner_only_binary,
)

INTERVAL_SECONDS = 4 * 60 * 60
BATCH_CAP = 8
RUN_LOCK_TIMEOUT_SECONDS = 2 * 60 * 60
STATE_LOCK_TIMEOUT_SECONDS = 1
REVIEW_CLAIM_SECONDS = 60 * 60
REVIEW_INTERVAL_SECONDS = 24 * 60 * 60
FAILURE_NOTICE_SECONDS = 7 * 24 * 60 * 60
STATUS_LIMIT = 4096
_JOB_LABELS = {
    "claude": "Claude Code extraction",
    "codex": "Codex extraction",
    "antigravity": "Antigravity extraction",
    "review": "memory review",
    "antigravity-review": "Antigravity memory review",
}
# Exits that only say the job was stopped from outside (Ctrl+C, SIGHUP, SIGTERM, e.g. at shutdown).
_STOPPED = frozenset({130, -1, -2, -15})
# Runs isolated from site-packages, so a job that cannot even import still leaves its exit code.
_JOB_WRAPPER = """
import json, os, subprocess, sys, time
status, label, argv = sys.argv[1], sys.argv[2], sys.argv[3:]
try:
    code = subprocess.call(argv, stdin=subprocess.DEVNULL, creationflags=0x00000008 if os.name == "nt" else 0)
except OSError:
    code = 127
temporary = status + ".tmp"
handle = os.open(temporary, os.O_WRONLY | os.O_CREAT | os.O_TRUNC | getattr(os, "O_NOFOLLOW", 0), 0o600)
try:
    os.write(handle, json.dumps({"label": label, "exit_code": code, "finished": time.time()}).encode())
finally:
    os.close(handle)
os.replace(temporary, status)
"""


@dataclass(frozen=True)
class JobFailure:
    label: str
    exit_code: int
    finished: float
    log: Path


def _state(path: Path) -> dict[str, float]:
    try:
        with secure_open_owner_only_binary(path) as handle:
            data = json.load(handle)
        if not isinstance(data, dict):
            return {}
        if any(
            not isinstance(key, str)
            or isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not math.isfinite(value)
            for key, value in data.items()
        ):
            return {}
        return data
    except OSError, ValueError, TypeError, RecursionError, OverflowError:
        return {}


def _launch(root: Path, key: str, host: str, source_dir: Path, project_dir: Path, selector: str) -> None:
    logs = root / "logs"
    ensure_private_directory(logs)
    digest = hashlib.sha256(os.fsencode(key)).hexdigest()
    handle = secure_open_owner_only_append(logs / f"{digest}.log")
    with os.fdopen(handle.fd, "wb") as log:
        os.ftruncate(log.fileno(), 0)
        env = os.environ.copy()
        env["PYTHONUTF8"] = "1"
        env["PYTHONIOENCODING"] = "utf-8"
        kwargs: dict[str, Any] = {}
        if sys.platform == "win32":
            kwargs["creationflags"] = subprocess.DETACHED_PROCESS | subprocess.CREATE_NEW_PROCESS_GROUP
        else:
            kwargs["start_new_session"] = True
        if host in {"review", "antigravity-review"}:
            job = [
                sys.executable,
                "-m",
                "chrys.app.memory_hosts.review",
                "--project",
                str(project_dir),
                "--memory-dir",
                str(root.parent),
                "--model-profile",
                selector,
                "--host",
                "antigravity" if host == "antigravity-review" else "claude-code",
                "--automatic",
            ]
        else:
            source_flag = {
                "claude": "--claude-source",
                "codex": "--codex-source",
                "antigravity": "--antigravity-source",
            }[host]
            batch_cap = 4 if host == "antigravity" else BATCH_CAP
            job = [
                sys.executable,
                "-m",
                "chrys.app.memory_hosts.extract",
                "-C",
                str(project_dir),
                source_flag,
                str(source_dir),
                "--model-profile",
                selector,
                "--batch-cap",
                str(batch_cap),
                "--auto-extract-lock",
            ]
        status = logs / f"{digest}.status"
        argv = [sys.executable, "-I", "-S", "-c", _JOB_WRAPPER, str(status), _JOB_LABELS[host], *job]
        subprocess.Popen(  # noqa: S603 - fixed interpreter and modules; values are separate argv entries.
            argv,
            stdin=subprocess.DEVNULL,
            stdout=log,
            stderr=log,
            env=env,
            **kwargs,
        )


def _review_due(memory_root: Path, project_id: str, launched_at: float | None) -> bool:
    """A paused review still launches once per interval: only the child can tell whether the store changed."""
    from chrys.app.memory_hosts.review_state import REVIEW_VERSION, WINDOW_FILL_COUNT, load_state

    state = load_state(memory_root, project_id)
    now = time.time()
    if state.paused:
        return not launched_at or not 0 <= now - launched_at < REVIEW_INTERVAL_SECONDS
    if not state.success_at or not 0 <= now - state.success_at < REVIEW_INTERVAL_SECONDS:
        return True
    # Enough pending entries to fill one window costs down to the claim's own hourly cooldown,
    # until three runs in a row record nothing new or a run fails without recording any review.
    return (
        state.policy in {REVIEW_VERSION, "prune-v1"}
        and state.failures == 0
        and state.idle_runs < 3
        and state.pending_count >= WINDOW_FILL_COUNT
    )


def maybe_start(memory_root: Path, source_dir: Path, project_dir: Path, selector: str, project_id: str) -> None:
    """Process independent Claude and Codex claims under the same state lock."""
    root = memory_root / "auto-extract"
    ensure_private_directory(root)
    lock = private_file_lock(root / "state.lock", STATE_LOCK_TIMEOUT_SECONDS)
    try:
        lock.acquire()
    except TimeoutError:
        return
    try:
        source = os.path.normcase(str(source_dir.resolve()))
        claims = [(source, "claude", source_dir)]
        if sys.platform != "win32":
            codex_home = os.environ.get("CODEX_HOME")
            base = Path(codex_home) if codex_home else Path.home() / ".codex"
            # Codex moves archived threads out of sessions; each directory is its own source.
            for codex_source in (base / "sessions", base / "archived_sessions"):
                if codex_source.is_dir():
                    normalized = os.path.normcase(str(codex_source.resolve()))
                    claims.append((f"codex|{normalized}|{project_id}", "codex", codex_source))
        claims.append((f"review|{project_id}", "review", memory_root))
        state = _state(root / "state.json")
        error: Exception | None = None
        for key, host, directory in claims:
            previous = state.get(key)
            interval = REVIEW_CLAIM_SECONDS if host == "review" else INTERVAL_SECONDS
            if previous is not None and 0 <= time.time() - previous < interval:
                continue
            try:
                if host == "review" and not _review_due(memory_root, project_id, previous):
                    continue
                _launch(root, key, host, directory, project_dir, selector)
                state[key] = time.time()
                atomic_write_owner_only_bytes(root / "state.json", json.dumps(state, ensure_ascii=True).encode("utf-8"))
            except Exception as failure:
                # A failed host must not prevent admission of the other host.
                error = error or failure
        if error is not None:
            raise error
    finally:
        lock.release()


def maybe_start_antigravity(
    memory_root: Path,
    sessions_index: Path,
    project_dir: Path,
    selector: str,
    project_id: str,
) -> None:
    """Process Antigravity extraction and prune-v1 review claims under the shared state lock."""
    root = memory_root / "auto-extract"
    ensure_private_directory(root)
    lock = private_file_lock(root / "state.lock", STATE_LOCK_TIMEOUT_SECONDS)
    try:
        lock.acquire()
    except TimeoutError:
        return
    try:
        claims = [
            (f"antigravity|{project_id}", "antigravity", sessions_index),
            (f"antigravity-review|{project_id}", "antigravity-review", memory_root),
        ]
        state = _state(root / "state.json")
        error: Exception | None = None
        for key, host, directory in claims:
            previous = state.get(key)
            interval = REVIEW_CLAIM_SECONDS if host == "antigravity-review" else INTERVAL_SECONDS
            if previous is not None and 0 <= time.time() - previous < interval:
                continue
            try:
                if host == "antigravity-review" and not _review_due(memory_root, project_id, previous):
                    continue
                _launch(root, key, host, directory, project_dir, selector)
                state[key] = time.time()
                atomic_write_owner_only_bytes(root / "state.json", json.dumps(state, ensure_ascii=True).encode("utf-8"))
            except Exception as failure:
                error = error or failure
        if error is not None:
            raise error
    finally:
        lock.release()


def failed_jobs(memory_root: Path, now: float | None = None) -> tuple[JobFailure, ...]:
    """The background jobs whose last run, within the notice window, did not finish normally."""
    logs = memory_root / "auto-extract" / "logs"
    current = time.time() if now is None else now
    failures: list[JobFailure] = []
    try:
        paths = sorted(logs.glob("*.status"))
    except OSError:
        return ()
    for path in paths:
        try:
            data = json.loads(read_owner_verified_bounded(path, max_bytes=STATUS_LIMIT))
        except OSError, ValueError, RecursionError:
            continue
        if not isinstance(data, dict):
            continue
        label, code, finished = data.get("label"), data.get("exit_code"), data.get("finished")
        if (
            not isinstance(label, str)
            or isinstance(code, bool)
            or not isinstance(code, int)
            or isinstance(finished, bool)
            or not isinstance(finished, (int, float))
            or not math.isfinite(finished)
        ):
            continue
        if code != 0 and code not in _STOPPED and 0 <= current - finished < FAILURE_NOTICE_SECONDS:
            failures.append(JobFailure(label, code, float(finished), path.with_suffix(".log")))
    return tuple(sorted(failures, key=lambda failure: failure.finished))


def failure_notice(failures: tuple[JobFailure, ...]) -> str | None:
    if not failures:
        return None
    lines = [
        f"Memory {failure.label} failed with exit code {failure.exit_code} at "
        f"{time.strftime('%Y-%m-%d %H:%M', time.localtime(failure.finished))}. Log: {failure.log}"
        for failure in failures
    ]
    return "\n".join(lines)


def run_locked(memory_root: Path, extract: Callable[[], int]) -> int:
    """Wait a bounded time for the single automatic extractor, then release on exit."""
    root = memory_root / "auto-extract"
    ensure_private_directory(root)
    lock = private_file_lock(root / "run.lock", RUN_LOCK_TIMEOUT_SECONDS)
    try:
        lock.acquire()
    except TimeoutError:
        sys.stderr.write("Memory auto-extraction timed out waiting for the run lock.\n")
        return 1
    try:
        return extract()
    finally:
        lock.release()
