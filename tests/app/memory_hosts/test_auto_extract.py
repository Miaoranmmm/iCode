# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.

"""Automatic extraction admission, isolation and failure contracts without a model."""

from __future__ import annotations

import asyncio
import json
import os
import subprocess
import sys
import threading
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field, replace
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import BinaryIO

import pytest

from chrys.app.memory_hosts import extract, runtime_files
from chrys.app.memory_hosts.claude_code import auto_extract, hook
from chrys.app.memory_hosts.claude_code import registry as registry_module
from chrys.foundation.util.lock import FileLock
from chrys.service.memory.tuning import V0
from tests.app.memory_hosts.test_extract import PROFILE, Reader
from tests.app.memory_hosts.test_extract import workspace as workspace
from tests.app.memory_hosts.test_hook import KEY, Harness
from tests.app.memory_hosts.test_hook import harness as harness
from tests.support.secure_files import plant_owner_only_bytes
from tests.support.waiting import ENGINE_TURN_TIMEOUT

_REAL_REVIEW_DUE = auto_extract._review_due


@dataclass
class Clock:
    now: float = 100_000.0

    def time(self) -> float:
        return self.now


@dataclass
class Launcher:
    calls: list[list[str]] = field(default_factory=list)
    wrappers: list[tuple[str, str]] = field(default_factory=list)
    logs: list[BinaryIO] = field(default_factory=list)
    fail: bool = False

    def __call__(
        self,
        args: list[str],
        *,
        stdin: int,
        stdout: BinaryIO,
        stderr: BinaryIO,
        env: dict[str, str],
        start_new_session: bool | None = None,
        creationflags: int = 0,
    ) -> None:
        # Every job runs under the isolated exit-code wrapper; calls records the job's own argv.
        assert args[:5] == [sys.executable, "-I", "-S", "-c", auto_extract._JOB_WRAPPER]
        self.wrappers.append((args[5], args[6]))
        self.calls.append(args[7:])
        self.logs.append(stdout)
        assert stdin == subprocess.DEVNULL
        assert stdout is stderr
        assert env["PYTHONUTF8"] == "1" and env["PYTHONIOENCODING"] == "utf-8"
        if sys.platform == "win32":
            assert creationflags == subprocess.DETACHED_PROCESS | subprocess.CREATE_NEW_PROCESS_GROUP
            assert start_new_session is None
        else:
            assert start_new_session is True and creationflags == 0
        if self.fail:
            raise OSError("Private launch details")


@pytest.fixture(autouse=True)
def isolated_codex_home(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("CODEX_HOME", str(tmp_path / "codex-home"))
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.setenv("USERPROFILE", str(tmp_path / "home"))


@pytest.fixture
def launcher(monkeypatch: pytest.MonkeyPatch) -> Launcher:
    # Existing host-claim contracts run while review is within its separate cooldown.
    monkeypatch.setattr(auto_extract, "_review_due", lambda root, project, launched_at: False)
    launcher = Launcher()
    shadow = ModuleType("subprocess")
    shadow.__dict__.update(vars(subprocess))
    shadow.Popen = launcher
    monkeypatch.setattr(auto_extract, "subprocess", shadow)
    return launcher


@pytest.fixture
def clock(monkeypatch: pytest.MonkeyPatch) -> Clock:
    clock = Clock()
    shadow = ModuleType("time")
    shadow.time = clock.time
    monkeypatch.setattr(auto_extract, "time", shadow)
    return clock


def invoke(harness: Harness, event: str = "UserPromptSubmit", profile: str | None = "X") -> str:
    harness.output.seek(0)
    harness.output.truncate()
    asyncio.run(
        hook.handle_hook(
            harness.event(event),
            tree=harness.tree,
            registry=harness.registry,
            store=harness.store,
            environ=harness.environ,
            output=harness.output,
            diagnostic=harness.diagnostic,
            pid=10,
            auto_extract_profile=profile,
        )
    )
    return harness.output.getvalue()


def state(harness: Harness) -> dict[str, float]:
    return json.loads((harness.registry.root / "auto-extract" / "state.json").read_text(encoding="utf-8"))


def test_opt_in_preserves_catalog_and_claims_only_after_delivery(
    harness: Harness,
    launcher: Launcher,
    clock: Clock,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    harness.seed()
    baseline = invoke(harness, profile=None)
    assert baseline.startswith("<memory_catalog>")
    assert launcher.calls == []
    assert not (harness.registry.root / "auto-extract").exists()
    harness.registry.mark_redeliver(KEY, "full-session-id")
    original = launcher.__call__

    def launch(
        args: list[str],
        *,
        stdin: int,
        stdout: BinaryIO,
        stderr: BinaryIO,
        env: dict[str, str],
        start_new_session: bool | None = None,
        creationflags: int = 0,
    ) -> None:
        assert harness.registry.read_registration(KEY) is not None
        assert harness.registry.read_delivery(KEY, "full-session-id").catalog_text == baseline.rstrip("\n")
        assert not harness.registry.needs_redeliver(KEY, "full-session-id")
        original(
            args,
            stdin=stdin,
            stdout=stdout,
            stderr=stderr,
            env=env,
            start_new_session=start_new_session,
            creationflags=creationflags,
        )

    monkeypatch.setattr(auto_extract.subprocess, "Popen", launch)
    assert invoke(harness) == baseline
    assert len(launcher.calls) == 1
    assert launcher.calls[0] == [
        sys.executable,
        "-m",
        "chrys.app.memory_hosts.extract",
        "-C",
        harness.environ["CLAUDE_PROJECT_DIR"],
        "--claude-source",
        str(harness.transcript.parent),
        "--model-profile",
        "X",
        "--batch-cap",
        "8",
        "--auto-extract-lock",
    ]
    assert "--codex-source" not in launcher.calls[0]
    assert state(harness) == {os.path.normcase(str(harness.transcript.parent.resolve())): clock.now}
    assert all(log.closed for log in launcher.logs)
    assert harness.diagnostic.getvalue() == ""
    if sys.platform != "win32":
        root = harness.registry.root / "auto-extract"
        assert root.stat().st_mode & 0o777 == 0o700
        assert (root / "logs").stat().st_mode & 0o777 == 0o700
        assert all(path.stat().st_mode & 0o077 == 0 for path in root.rglob("*") if path.is_file())


def test_cooldown_is_four_hours_per_transcript_directory(harness: Harness, launcher: Launcher, clock: Clock) -> None:
    invoke(harness)
    clock.now += 4 * 60 * 60 - 1
    invoke(harness)
    assert len(launcher.calls) == 1
    clock.now += 1
    invoke(harness)
    assert len(launcher.calls) == 2
    harness.transcript = harness.transcript.parent / "other-worktree" / "session.jsonl"
    invoke(harness)
    assert len(launcher.calls) == 3 and len(state(harness)) == 2
    assert harness.diagnostic.getvalue() == ""


@pytest.mark.parametrize("event", ["SessionStart", "Stop"])
def test_other_events_never_start(harness: Harness, launcher: Launcher, event: str) -> None:
    harness.seed()
    invoke(harness, event)
    assert launcher.calls == []
    assert not (harness.registry.root / "auto-extract").exists()


def test_missing_or_failed_project_binding_never_starts(
    harness: Harness,
    launcher: Launcher,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    harness.environ.clear()
    invoke(harness)
    assert launcher.calls == []
    harness.environ["CLAUDE_PROJECT_DIR"] = str(harness.transcript.parent)

    def fail(directory: str) -> None:
        raise OSError("Private binding details")

    monkeypatch.setattr(registry_module, "bind_project", fail)
    invoke(harness)
    assert launcher.calls == []
    assert not (harness.registry.root / "auto-extract").exists()


def test_launch_failure_preserves_output_and_retries_next_prompt(
    harness: Harness,
    launcher: Launcher,
    clock: Clock,
) -> None:
    harness.seed()
    baseline = invoke(harness, profile=None)
    harness.registry.mark_redeliver(KEY, "full-session-id")
    launcher.fail = True
    assert invoke(harness) == baseline
    assert not (harness.registry.root / "auto-extract" / "state.json").exists()
    assert harness.diagnostic.getvalue() == "Memory auto-extraction could not start.\n"
    assert harness.registry.read_registration(KEY) is not None
    assert not harness.registry.needs_redeliver(KEY, "full-session-id")
    launcher.fail = False
    invoke(harness)
    assert len(launcher.calls) == 2 and len(state(harness)) == 1
    assert all(log.closed for log in launcher.logs)


@pytest.mark.parametrize("payload", [b"{broken", b"[]", b'{"x":true}', b'{"x":NaN}'])
def test_corrupt_state_is_replaced(harness: Harness, launcher: Launcher, clock: Clock, payload: bytes) -> None:
    root = harness.registry.root / "auto-extract"
    root.mkdir(parents=True)
    plant_owner_only_bytes(root / "state.json", payload)
    invoke(harness)
    assert len(launcher.calls) == 1
    assert state(harness) == {os.path.normcase(str(harness.transcript.parent.resolve())): clock.now}


def test_future_time_is_due_and_log_keeps_only_latest_launch(
    harness: Harness,
    launcher: Launcher,
    clock: Clock,
) -> None:
    invoke(harness)
    root = harness.registry.root / "auto-extract"
    log = next((root / "logs").glob("*.log"))
    plant_owner_only_bytes(log, b"previous log")
    clock.now -= 1
    invoke(harness)
    assert len(launcher.calls) == 2
    assert log.read_bytes() == b""
    assert list((root / "logs").glob("*.log")) == [log]


def test_two_concurrent_claims_start_once(tmp_path: Path, launcher: Launcher, clock: Clock) -> None:
    barrier = threading.Barrier(2)

    def claim() -> None:
        barrier.wait(timeout=ENGINE_TURN_TIMEOUT)
        auto_extract.maybe_start(tmp_path / "memory", tmp_path / "source", tmp_path, "X", "project-id")

    with ThreadPoolExecutor(max_workers=2) as pool:
        futures = [pool.submit(claim), pool.submit(claim)]
        for future in futures:
            future.result(timeout=ENGINE_TURN_TIMEOUT)
    assert len(launcher.calls) == 1


def test_busy_state_lock_skips_silently(harness: Harness, launcher: Launcher, monkeypatch: pytest.MonkeyPatch) -> None:
    root = harness.registry.root / "auto-extract"
    root.mkdir(parents=True)
    plant_owner_only_bytes(root / "state.lock", b"")
    monkeypatch.setattr(auto_extract, "STATE_LOCK_TIMEOUT_SECONDS", 0)
    with FileLock(root / "state.lock"):
        invoke(harness)
    assert launcher.calls == [] and harness.diagnostic.getvalue() == ""


def test_global_lock_serializes_extractors(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    first_started, second_waiting, release = threading.Event(), threading.Event(), threading.Event()
    second_started = threading.Event()

    class ObservedLock(FileLock):
        def acquire(self) -> None:
            if first_started.is_set():
                second_waiting.set()
            super().acquire()

    monkeypatch.setattr(runtime_files, "FileLock", ObservedLock)

    def first() -> int:
        first_started.set()
        assert release.wait(ENGINE_TURN_TIMEOUT)
        return 7

    def second() -> int:
        second_started.set()
        return 9

    with ThreadPoolExecutor(max_workers=2) as pool:
        a = pool.submit(auto_extract.run_locked, tmp_path, first)
        b = None
        try:
            assert first_started.wait(ENGINE_TURN_TIMEOUT)
            b = pool.submit(auto_extract.run_locked, tmp_path, second)
            assert second_waiting.wait(ENGINE_TURN_TIMEOUT)
            assert not b.done() and not second_started.is_set()
            release.set()
            assert a.result(timeout=ENGINE_TURN_TIMEOUT) == 7
            assert b.result(timeout=ENGINE_TURN_TIMEOUT) == 9
        finally:
            release.set()
            a.result(timeout=ENGINE_TURN_TIMEOUT)
            if b is not None:
                b.result(timeout=ENGINE_TURN_TIMEOUT)


def test_global_lock_timeout_fails_without_extraction(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    root = tmp_path / "auto-extract"
    root.mkdir()
    plant_owner_only_bytes(root / "run.lock", b"")
    monkeypatch.setattr(auto_extract, "RUN_LOCK_TIMEOUT_SECONDS", 0)

    def forbidden() -> int:
        pytest.fail("Extraction began before obtaining the global lock")

    with FileLock(root / "run.lock"):
        assert auto_extract.run_locked(tmp_path, forbidden) != 0
    assert capsys.readouterr().err == "Memory auto-extraction timed out waiting for the run lock.\n"


async def test_batch_cap_overrides_tuning_without_changing_version(workspace) -> None:
    options, sources = workspace
    sources = (sources[0], replace(sources[1], key=replace(sources[1].key, host="codex")))
    tuning = replace(V0, version="v7", batch_cap=2)
    readers = {"claude-code": Reader(sources)}
    baseline = await extract.run_extraction(replace(options, dry_run=True), PROFILE, readers=readers, tuning=tuning)
    report = await extract.run_extraction(
        replace(options, dry_run=True, batch_cap=1),
        PROFILE,
        readers=readers,
        tuning=tuning,
    )
    assert baseline.exit_code == report.exit_code == 0
    assert len(baseline.batches) == 2 and len(report.batches) == 1
    assert report.profile["batch_cap"] == 1 and baseline.profile["batch_cap"] == 2
    assert report.tuning_version == "v7" and tuning.batch_cap == 2


@pytest.mark.parametrize(
    "args",
    [
        ["--batch-cap", "0"],
        ["--batch-cap", "-1"],
        ["--batch-cap", "1", "--replay", "frozen.json", "--memory-dir", "isolated"],
    ],
)
def test_batch_cap_cli_rejects_invalid_or_replay(tmp_path: Path, args: list[str]) -> None:
    with pytest.raises(SystemExit) as error:
        extract.main(["-C", str(tmp_path), *args])
    assert error.value.code == 2


@pytest.mark.parametrize("automatic", [False, True])
def test_cli_passes_batch_cap_and_bootstraps_once(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    automatic: bool,
) -> None:
    bootstraps: list[Path] = []
    seen: list[extract.ExtractionOptions] = []

    def bootstrap(*, project_root: Path, apply_patches: bool, setup_telemetry: bool) -> SimpleNamespace:
        bootstraps.append(project_root)
        return SimpleNamespace(
            loaded=SimpleNamespace(
                settings=SimpleNamespace(
                    raw_http_capture=False,
                    model_profile="X",
                )
            )
        )

    async def run(options: extract.ExtractionOptions, profile) -> extract.RunReport:
        seen.append(options)
        assert profile is PROFILE
        if automatic:
            with pytest.raises(TimeoutError), FileLock(tmp_path / "memory" / "auto-extract" / "run.lock", timeout=0):
                pytest.fail("The automatic extraction did not hold its global lock")
        return extract.RunReport(profile={"batch_cap": options.batch_cap})

    monkeypatch.setattr(extract, "bootstrap_runtime", bootstrap)
    monkeypatch.setattr(extract, "get_platform", lambda: SimpleNamespace(config_dir=tmp_path))
    monkeypatch.setattr(extract.ModelProfileRegistry, "load_all", lambda self: None)
    monkeypatch.setattr(extract, "resolve_selectable_profile", lambda registry, selector: PROFILE)
    monkeypatch.setattr(extract, "run_extraction", run)
    args = ["-C", str(tmp_path), "--claude-source", str(tmp_path / "source"), "--batch-cap", "3"]
    if automatic:
        args.append("--auto-extract-lock")
    assert extract.main(args) == 0
    assert bootstraps == [tmp_path]
    assert len(seen) == 1 and seen[0].batch_cap == 3
    assert seen[0].claude_source == tmp_path / "source" and seen[0].codex_source is None
    assert (tmp_path / "memory" / "auto-extract").exists() is automatic


@pytest.fixture
def codex_source() -> Path:
    source = Path(os.environ["CODEX_HOME"]) / "sessions"
    source.mkdir(parents=True)
    return source


@pytest.mark.skipif(sys.platform == "win32", reason="Codex automatic extraction is POSIX-only")
def test_codex_claim_argv_key_log_and_worktree_cooldown(
    tmp_path: Path, codex_source: Path, launcher: Launcher, clock: Clock
) -> None:
    import hashlib

    root = tmp_path / "memory"
    claude_source = tmp_path / "claude"
    first = tmp_path / "worktree-a"
    auto_extract.maybe_start(root, claude_source, first, "X", "same-project")
    assert launcher.calls == [
        [
            sys.executable,
            "-m",
            "chrys.app.memory_hosts.extract",
            "-C",
            str(first),
            "--claude-source",
            str(claude_source),
            "--model-profile",
            "X",
            "--batch-cap",
            "8",
            "--auto-extract-lock",
        ],
        [
            sys.executable,
            "-m",
            "chrys.app.memory_hosts.extract",
            "-C",
            str(first),
            "--codex-source",
            str(codex_source),
            "--model-profile",
            "X",
            "--batch-cap",
            "8",
            "--auto-extract-lock",
        ],
    ]
    claude_key = os.path.normcase(str(claude_source.resolve()))
    codex_key = f"codex|{os.path.normcase(str(codex_source.resolve()))}|same-project"
    assert json.loads((root / "auto-extract" / "state.json").read_text(encoding="utf-8")) == {
        claude_key: clock.now,
        codex_key: clock.now,
    }
    expected_logs = {hashlib.sha256(os.fsencode(key)).hexdigest() + ".log" for key in (claude_key, codex_key)}
    assert {path.name for path in (root / "auto-extract" / "logs").iterdir()} == expected_logs
    clock.now += auto_extract.INTERVAL_SECONDS - 1
    auto_extract.maybe_start(root, tmp_path / "other-claude", tmp_path / "worktree-b", "X", "same-project")
    assert len([args for args in launcher.calls if "--codex-source" in args]) == 1
    clock.now += 1
    auto_extract.maybe_start(root, claude_source, first, "X", "same-project")
    assert len([args for args in launcher.calls if "--codex-source" in args]) == 2
    auto_extract.maybe_start(root, claude_source, first, "X", "other-project")
    assert len([args for args in launcher.calls if "--codex-source" in args]) == 3


@pytest.mark.skipif(sys.platform == "win32", reason="Codex automatic extraction is POSIX-only")
@pytest.mark.parametrize("failed_host", ["claude", "codex"])
def test_one_launch_failure_does_not_block_other_claim_or_hook_output(
    harness: Harness,
    codex_source: Path,
    launcher: Launcher,
    clock: Clock,
    monkeypatch: pytest.MonkeyPatch,
    failed_host: str,
) -> None:
    baseline = invoke(harness, profile=None)
    original = launcher.__call__

    def launch(
        args: list[str],
        *,
        stdin: int,
        stdout: BinaryIO,
        stderr: BinaryIO,
        env: dict[str, str],
        start_new_session: bool | None = None,
        creationflags: int = 0,
    ) -> None:
        original(
            args,
            stdin=stdin,
            stdout=stdout,
            stderr=stderr,
            env=env,
            start_new_session=start_new_session,
            creationflags=creationflags,
        )
        if f"--{failed_host}-source" in args:
            raise OSError("Private failure")

    monkeypatch.setattr(auto_extract.subprocess, "Popen", launch)
    assert invoke(harness) == baseline
    assert len(launcher.calls) == 2
    saved = state(harness)
    assert len(saved) == 1
    assert next(iter(saved)).startswith("codex|") is (failed_host == "claude")
    assert harness.diagnostic.getvalue() == "Memory auto-extraction could not start.\n"
    monkeypatch.setattr(auto_extract.subprocess, "Popen", launcher)
    invoke(harness)
    assert len(launcher.calls) == 3 and len(state(harness)) == 2
    assert f"--{failed_host}-source" in launcher.calls[-1]


@pytest.mark.parametrize("reason", ["missing", "file", "win32"])
def test_codex_ineligible_only_claims_claude(
    tmp_path: Path,
    launcher: Launcher,
    clock: Clock,
    monkeypatch: pytest.MonkeyPatch,
    reason: str,
) -> None:
    source = Path(os.environ["CODEX_HOME"]) / "sessions"
    if reason == "file":
        source.parent.mkdir(parents=True)
        plant_owner_only_bytes(source, b"")
    elif reason == "win32":
        source.mkdir(parents=True)
        shadow = ModuleType("sys")
        shadow.__dict__.update(vars(sys))
        shadow.platform = "win32"
        monkeypatch.setattr(auto_extract, "sys", shadow)
        # Use a shadow launcher so this probe runs on POSIX without Windows constants.
        process = ModuleType("subprocess")
        process.__dict__.update(vars(subprocess))
        process.DETACHED_PROCESS = 8
        process.CREATE_NEW_PROCESS_GROUP = 512

        def launch(args, *, stdin, stdout, stderr, env, creationflags):
            launcher.calls.append(args)
            assert creationflags == 520

        process.Popen = launch
        monkeypatch.setattr(auto_extract, "subprocess", process)
    auto_extract.maybe_start(tmp_path / "memory", tmp_path / "claude", tmp_path, "X", "project")
    assert len(launcher.calls) == 1 and "--claude-source" in launcher.calls[0]
    saved = json.loads((tmp_path / "memory" / "auto-extract" / "state.json").read_text(encoding="utf-8"))
    assert list(saved) == [os.path.normcase(str((tmp_path / "claude").resolve()))]


@pytest.mark.skipif(sys.platform == "win32", reason="Codex automatic extraction is POSIX-only")
@pytest.mark.parametrize("codex_home", ["", "unset"])
def test_codex_default_home_and_hook_passes_bound_project_id(
    harness: Harness,
    launcher: Launcher,
    clock: Clock,
    monkeypatch: pytest.MonkeyPatch,
    codex_home: str,
) -> None:
    home_source = Path.home() / ".codex" / "sessions"
    home_source.mkdir(parents=True)
    if codex_home == "unset":
        monkeypatch.delenv("CODEX_HOME")
    else:
        monkeypatch.setenv("CODEX_HOME", "")
    invoke(harness)
    assert len(launcher.calls) == 2 and str(home_source) in launcher.calls[1]
    from chrys.service.memory.project import bind_project

    project = bind_project(harness.environ["CLAUDE_PROJECT_DIR"])
    assert f"codex|{os.path.normcase(str(home_source.resolve()))}|{project.project_id}" in state(harness)


@pytest.mark.skipif(sys.platform == "win32", reason="Codex automatic extraction is POSIX-only")
@pytest.mark.parametrize("live", [True, False])
def test_archived_codex_sessions_are_their_own_claim(
    tmp_path: Path, launcher: Launcher, clock: Clock, live: bool
) -> None:
    home = Path(os.environ["CODEX_HOME"])
    archived = home / "archived_sessions"
    archived.mkdir(parents=True)
    sources = [home / "sessions", archived] if live else [archived]
    if live:
        sources[0].mkdir()
    auto_extract.maybe_start(tmp_path / "memory", tmp_path / "claude", tmp_path, "X", "project")
    codex_calls = [args for args in launcher.calls if "--codex-source" in args]
    assert [args[args.index("--codex-source") + 1] for args in codex_calls] == [str(path) for path in sources]
    saved = json.loads((tmp_path / "memory" / "auto-extract" / "state.json").read_text(encoding="utf-8"))
    assert {key for key in saved if key.startswith("codex|")} == {
        f"codex|{os.path.normcase(str(path.resolve()))}|project" for path in sources
    }


def test_eligible_codex_still_requires_opt_in(harness: Harness, codex_source: Path, launcher: Launcher) -> None:
    invoke(harness, profile=None)
    assert launcher.calls == []
    assert not (harness.registry.root / "auto-extract").exists()


@pytest.mark.skipif(sys.platform == "win32", reason="Codex automatic extraction is POSIX-only")
def test_concurrent_prompts_claim_both_hosts_once(
    tmp_path: Path, codex_source: Path, launcher: Launcher, clock: Clock
) -> None:
    barrier = threading.Barrier(2)

    def claim() -> None:
        barrier.wait(timeout=ENGINE_TURN_TIMEOUT)
        auto_extract.maybe_start(tmp_path / "memory", tmp_path / "claude", tmp_path, "X", "project")

    with ThreadPoolExecutor(max_workers=2) as pool:
        futures = [pool.submit(claim), pool.submit(claim)]
        for future in futures:
            future.result(timeout=ENGINE_TURN_TIMEOUT)
    assert len(launcher.calls) == 2
    assert sum("--codex-source" in args for args in launcher.calls) == 1


def test_review_claim_uses_success_clock_and_separate_launch_record(
    tmp_path: Path,
    launcher: Launcher,
    clock: Clock,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from chrys.app.memory_hosts.review_state import ReviewState, save_state

    monkeypatch.setattr(auto_extract, "_review_due", _REAL_REVIEW_DUE)
    root = tmp_path / "memory"
    source = tmp_path / "claude"
    project = tmp_path / "project"
    auto_extract.maybe_start(root, source, project, "X", "id")
    assert launcher.calls[-1] == [
        sys.executable,
        "-m",
        "chrys.app.memory_hosts.review",
        "--project",
        str(project),
        "--memory-dir",
        str(root),
        "--model-profile",
        "X",
        "--automatic",
    ]
    launch_state = json.loads((root / "auto-extract" / "state.json").read_text(encoding="utf-8"))
    assert launch_state["review|id"] == clock.now
    for _ in range(4):
        auto_extract.maybe_start(root, source, project, "X", "id")
    assert len([args for args in launcher.calls if "chrys.app.memory_hosts.review" in args]) == 1
    clock.now += auto_extract.REVIEW_CLAIM_SECONDS
    auto_extract.maybe_start(root, source, project, "X", "id")
    assert len([args for args in launcher.calls if "chrys.app.memory_hosts.review" in args]) == 2
    save_state(root, "id", ReviewState(success_at=clock.now))
    clock.now += 24 * 60 * 60 - 1
    auto_extract.maybe_start(root, source, project, "X", "id")
    assert len([args for args in launcher.calls if "chrys.app.memory_hosts.review" in args]) == 2
    clock.now += 1
    auto_extract.maybe_start(root, source, project, "X", "id")
    assert len([args for args in launcher.calls if "chrys.app.memory_hosts.review" in args]) == 3


def test_paused_review_relaunches_only_once_per_interval(tmp_path, launcher, clock, monkeypatch):
    from chrys.app.memory_hosts.review_state import ReviewState, save_state

    monkeypatch.setattr(auto_extract, "_review_due", _REAL_REVIEW_DUE)
    root = tmp_path / "memory"
    save_state(root, "id", ReviewState(failures=3, paused=True))

    def launches() -> int:
        return len([args for args in launcher.calls if "chrys.app.memory_hosts.review" in args])

    auto_extract.maybe_start(root, tmp_path / "claude", tmp_path, "X", "id")
    assert launches() == 1
    for _ in range(5):
        clock.now += auto_extract.REVIEW_CLAIM_SECONDS
        auto_extract.maybe_start(root, tmp_path / "claude", tmp_path, "X", "id")
    assert launches() == 1
    clock.now += auto_extract.REVIEW_INTERVAL_SECONDS
    auto_extract.maybe_start(root, tmp_path / "claude", tmp_path, "X", "id")
    assert launches() == 2


def test_review_runs_hourly_while_a_window_is_pending(tmp_path, launcher, clock, monkeypatch):
    from chrys.app.memory_hosts.review_state import REVIEW_VERSION, WINDOW_FILL_COUNT, ReviewState, save_state

    monkeypatch.setattr(auto_extract, "_review_due", _REAL_REVIEW_DUE)
    root = tmp_path / "memory"
    save_state(
        root,
        "id",
        ReviewState(policy=REVIEW_VERSION, success_at=clock.now, pending_count=WINDOW_FILL_COUNT),
    )

    def launches() -> int:
        return len([args for args in launcher.calls if "chrys.app.memory_hosts.review" in args])

    def start() -> None:
        auto_extract.maybe_start(root, tmp_path / "claude", tmp_path, "X", "id")

    start()
    assert launches() == 1
    clock.now += auto_extract.REVIEW_CLAIM_SECONDS - 1
    start()
    assert launches() == 1
    clock.now += 1
    start()
    assert launches() == 2
    # A pending window earns only the hourly claim, and only while recent runs learn something and none fails.
    for state in (
        ReviewState(policy=REVIEW_VERSION, success_at=clock.now, pending_count=WINDOW_FILL_COUNT, idle_runs=3),
        ReviewState(policy=REVIEW_VERSION, success_at=clock.now, pending_count=WINDOW_FILL_COUNT, failures=1),
        ReviewState(policy="review-v1", success_at=clock.now, pending_count=WINDOW_FILL_COUNT),
        ReviewState(policy=REVIEW_VERSION, success_at=clock.now, pending_count=WINDOW_FILL_COUNT - 1),
    ):
        save_state(root, "id", state)
        clock.now += auto_extract.REVIEW_CLAIM_SECONDS
        before = launches()
        start()
        assert launches() == before
    save_state(
        root,
        "id",
        ReviewState(
            policy=REVIEW_VERSION,
            success_at=clock.now - auto_extract.REVIEW_INTERVAL_SECONDS,
            pending_count=WINDOW_FILL_COUNT,
        ),
    )
    start()
    assert launches() == 3


def run_wrapper(tmp_path: Path, label: str, job: list[str]) -> Path:
    status = tmp_path / "job.status"
    subprocess.run(
        [sys.executable, "-I", "-S", "-c", auto_extract._JOB_WRAPPER, str(status), label, *job],
        stdin=subprocess.DEVNULL,
        check=True,
        timeout=ENGINE_TURN_TIMEOUT,
    )
    return status


@pytest.mark.parametrize(
    ("job", "expected"),
    [
        (["{python}", "-c", "raise SystemExit(0)"], 0),
        (["{python}", "-c", "import missing_module_for_wrapper_test"], 1),
        (["{python}", "-c", "raise SystemExit(3)"], 3),
        (["{tmp}/no-such-interpreter"], 127),
    ],
)
def test_wrapper_records_the_jobs_exit_code_even_when_it_cannot_start(
    tmp_path: Path, job: list[str], expected: int
) -> None:
    argv = [part.replace("{python}", sys.executable).replace("{tmp}", str(tmp_path)) for part in job]
    status = run_wrapper(tmp_path, "memory review", argv)
    data = json.loads(status.read_text(encoding="utf-8"))
    assert set(data) == {"label", "exit_code", "finished"}
    assert data["label"] == "memory review" and data["exit_code"] == expected
    if sys.platform != "win32":
        assert status.stat().st_mode & 0o777 == 0o600
    assert not (tmp_path / "job.status.tmp").exists()


def test_launch_names_the_status_file_after_the_log(tmp_path: Path, launcher: Launcher) -> None:
    root = tmp_path / "memory"
    auto_extract.maybe_start(root, tmp_path / "claude", tmp_path, "X", "project")
    logs = root / "auto-extract" / "logs"
    (log,) = list(logs.glob("*.log"))
    assert launcher.wrappers == [(str(log.with_suffix(".status")), "Claude Code extraction")]


def plant_status(root: Path, name: str, data: object) -> None:
    logs = root / "auto-extract" / "logs"
    logs.mkdir(mode=0o700, parents=True, exist_ok=True)
    plant_owner_only_bytes(logs / f"{name}.status", json.dumps(data).encode("utf-8"))


def test_failed_jobs_are_runs_that_did_not_finish_normally_within_a_week(tmp_path: Path) -> None:
    root = tmp_path / "memory"
    now = 1_000_000.0
    for name, code in [("ok", 0), ("limits", 2), ("failed", 1), ("interrupted", 130), ("terminated", -15)]:
        plant_status(root, name, {"label": name, "exit_code": code, "finished": now - 60})
    plant_status(root, "killed", {"label": "killed", "exit_code": -9, "finished": now - 30})
    plant_status(root, "old", {"label": "old", "exit_code": 1, "finished": now - auto_extract.FAILURE_NOTICE_SECONDS})
    plant_status(root, "future", {"label": "future", "exit_code": 1, "finished": now + 60})
    plant_status(root, "malformed", {"label": "malformed", "exit_code": True, "finished": now})
    plant_status(root, "list", [1])
    failures = auto_extract.failed_jobs(root, now)
    assert [(failure.label, failure.exit_code) for failure in failures] == [
        ("failed", 1),
        ("limits", 2),
        ("killed", -9),
    ]
    assert failures[0].log == root / "auto-extract" / "logs" / "failed.log"
    assert auto_extract.failed_jobs(tmp_path / "missing", now) == ()


def test_failure_notice_lists_each_failure_on_its_own_line(tmp_path: Path) -> None:
    first = auto_extract.JobFailure("Claude Code extraction", 1, 0.0, tmp_path / "a.log")
    second = auto_extract.JobFailure("memory review", 3, 0.0, tmp_path / "b.log")
    lines = auto_extract.failure_notice((first, second)).splitlines()
    assert len(lines) == 2
    assert lines[0].startswith("Memory Claude Code extraction failed with exit code 1 at ")
    assert lines[1].endswith(f"Log: {tmp_path / 'b.log'}")
    assert auto_extract.failure_notice(()) is None


def test_a_worktree_session_registers_its_worktree_and_runs_jobs_in_the_config_root(
    harness: Harness, launcher: Launcher, tmp_path: Path, git_repo_factory: Callable[[Path], Path]
) -> None:
    """A worktree session loads the main checkout's CLAUDE.local.md, so its jobs read instructions there."""
    main = git_repo_factory(tmp_path / "main")
    worktree = tmp_path / "worktree"
    subprocess.run(
        ["git", "worktree", "add", "-q", "--detach", str(worktree)],
        cwd=main,
        stdin=subprocess.DEVNULL,
        check=True,
        capture_output=True,
    )
    harness.environ["CLAUDE_PROJECT_DIR"] = str(worktree)
    harness.tree.argv = ("claude", "--project-config-root", str(main))
    invoke(harness)
    registration = harness.registry.read_registration(KEY)
    assert registration is not None and registration.project_dir == str(worktree)
    extraction = [call for call in launcher.calls if "chrys.app.memory_hosts.extract" in call]
    assert [call[call.index("-C") + 1] for call in extraction] == [str(main)]
