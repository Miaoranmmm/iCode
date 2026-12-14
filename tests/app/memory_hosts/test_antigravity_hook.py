# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.

"""Antigravity's SessionStart and PreToolUse hooks stay cheap until they must act."""

from __future__ import annotations

import asyncio
import io
import json
import os
import subprocess
import sys
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace

import pytest

from chrys.app.memory_hosts.antigravity import hook
from chrys.app.memory_hosts.antigravity.registry import AntigravityRegistry, canonical_args_digest
from chrys.app.memory_hosts.host_process import HostKey, ProcessInfo
from chrys.service.memory.project import bind_project
from chrys.service.memory.storage.file_store import FileMemoryStore
from chrys.service.memory.storage.store import GLOBAL_SCOPE, MemoryEntryDraft, MemoryOperationError, UserQuote
from tests.support.paths import SRC_ROOT

CONVERSATION = "11111111-1111-4111-8111-111111111111"
SERVER = "chrys_memory"


@dataclass
class Tree:
    records: dict[int, ProcessInfo | None]

    def inspect(self, pid: int) -> ProcessInfo | None:
        return self.records.get(pid)


def process(pid: int, ppid: int, exe: str) -> ProcessInfo:
    return ProcessInfo(pid, ppid, exe, 1_700_000, (exe,))


def live_tree() -> Tree:
    return Tree({os.getpid(): process(os.getpid(), 10, "python"), 10: process(10, 0, "/fixtures/agy")})


@dataclass
class Harness:
    root: Path
    workspace: Path
    artifacts: Path
    transcript: Path
    tree: Tree
    registry: AntigravityRegistry

    def payload(
        self,
        *,
        tool: str | None = "memory_read",
        arguments: object | None = None,
        conversation: str = CONVERSATION,
        root: str | None = None,
        transcript: Path | None = None,
        artifacts: Path | None = None,
        server: str = SERVER,
        step: int | None = 4,
    ) -> dict[str, object]:
        payload: dict[str, object] = {
            "conversationId": conversation,
            "rootConversationId": root or conversation,
            "transcriptPath": str(transcript or self.transcript),
            "artifactDirectoryPath": str(artifacts or self.artifacts),
            "stepIdx": step,
            "cwd": str(self.workspace),
        }
        if tool is not None:
            payload["toolCall"] = {
                "name": "call_mcp_tool",
                "args": {"ServerName": server, "ToolName": tool, "Arguments": arguments or {}},
            }
        return payload

    def issue(self, payload: Mapping[str, object]) -> None:
        call = payload["toolCall"]
        assert isinstance(call, dict)
        args = call["args"]
        assert isinstance(args, dict)
        hook.issue_ticket(
            payload,
            str(args["ToolName"]),
            args,
            tree=self.tree,
            registry=self.registry,
            diagnostic=io.StringIO(),
        )

    def tickets(self) -> list[dict[str, object]]:
        root = self.registry.calls_dir
        return [json.loads(path.read_text(encoding="utf-8")) for path in root.rglob("*.json")] if root.is_dir() else []


@pytest.fixture
def harness(tmp_path: Path) -> Harness:
    artifacts = tmp_path / "artifacts"
    transcript = artifacts / ".system_generated" / "logs" / "transcript_full.jsonl"
    transcript.parent.mkdir(parents=True)
    transcript.write_text("{}\n", encoding="utf-8")
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    return Harness(tmp_path, workspace, artifacts, transcript, live_tree(), AntigravityRegistry(tmp_path / "memory"))


async def seed(store: FileMemoryStore, *, title: str = "Use SQLite", project: str | None = None) -> None:
    scope = GLOBAL_SCOPE if project is None else await asyncio.to_thread(bind_project, project)
    await store.create(
        scope,
        MemoryEntryDraft(
            title=title,
            body=f"{title} for durable local state.",
            written_by="model",
            sources=(UserQuote(title, "s"),),
        ),
    )


def startup(harness: Harness, *, conversation: str = CONVERSATION, cwd: Path | None = None) -> dict[str, object]:
    return {
        "conversationId": conversation,
        "rootConversationId": CONVERSATION,
        "cwd": str(cwd or harness.workspace),
        "transcriptPath": str(harness.transcript),
        "artifactDirectoryPath": str(harness.artifacts),
        "stepIdx": 0,
    }


async def test_a_root_session_start_authorizes_the_bound_profile_and_schedules_once(
    harness: Harness, monkeypatch: pytest.MonkeyPatch
) -> None:
    from chrys.app.memory_hosts.antigravity.history import sessions_index_path

    launches: list[tuple[object, ...]] = []

    def fake_start(
        root: Path,
        *,
        project_dir: Path,
        project_id: str,
        model_profile: str,
        active_count: int | None = None,
    ) -> str:
        launches.append((root, project_dir, project_id, model_profile, active_count))
        return "launched"

    monkeypatch.setattr("chrys.app.memory_hosts.maintain.maybe_start", fake_start)
    monkeypatch.setattr(hook, "_authorized_profile", lambda selector: ("canonical-profile", "a" * 64))
    store = FileMemoryStore(harness.registry.root)
    await seed(store)
    await hook.session_start(
        startup(harness),
        store=store,
        output=io.StringIO(),
        diagnostic=io.StringIO(),
        auto_extract_profile="deepseek",
    )

    rows = [
        json.loads(line)
        for line in sessions_index_path(store.root).read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert len(rows) == 1
    row = rows[0]
    assert row["schema"] == 3 and row["kind"] == "authorization"
    assert row["project_dir"] == str(harness.workspace)
    assert row["transcript_path"] == str(harness.transcript)
    assert row["model_profile"] == "deepseek"
    assert row["profile_id"] == "canonical-profile"
    assert row["profile_fingerprint"] == "a" * 64
    assert row["generation"] == 1 and row["cursor"] == 1
    assert launches == [(store.root, harness.workspace, row["project_id"], "deepseek", 1)]


async def test_a_reauthorization_records_the_whole_existing_transcript_as_covered(
    harness: Harness, monkeypatch: pytest.MonkeyPatch
) -> None:
    from chrys.app.memory_hosts.antigravity.history import sessions_index_path

    monkeypatch.setattr("chrys.app.memory_hosts.maintain.maybe_start", lambda *args, **kwargs: "existing")
    monkeypatch.setattr(hook, "_authorized_profile", lambda selector: ("canonical-profile", "a" * 64))
    harness.transcript.write_text(
        "".join(
            json.dumps(
                {
                    "type": "USER_INPUT",
                    "status": "DONE",
                    "step_index": step,
                    "source": "USER_EXPLICIT",
                    "content": f"<USER_REQUEST>\nOld request {step}.\n</USER_REQUEST>",
                }
            )
            + "\n"
            for step in range(2)
        ),
        encoding="utf-8",
    )
    store = FileMemoryStore(harness.registry.root)
    await seed(store)
    await hook.session_start(
        startup(harness),
        store=store,
        output=io.StringIO(),
        diagnostic=io.StringIO(),
        auto_extract_profile="deepseek",
    )

    rows = [
        json.loads(line)
        for line in sessions_index_path(store.root).read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert rows[0]["cursor"] == 2


async def test_without_a_configured_background_profile_nothing_is_authorized(
    harness: Harness, monkeypatch: pytest.MonkeyPatch
) -> None:
    from chrys.app.memory_hosts.antigravity.history import sessions_index_path

    launches: list[object] = []
    monkeypatch.setattr(
        "chrys.app.memory_hosts.maintain.maybe_start",
        lambda *args, **kwargs: launches.append((args, kwargs)),
    )
    store = FileMemoryStore(harness.registry.root)
    await hook.session_start(startup(harness), store=store, output=io.StringIO(), diagnostic=io.StringIO())

    assert not sessions_index_path(store.root).exists()
    assert launches == []


def test_memory_call_only_matches_our_server_and_memory_tools(harness: Harness) -> None:
    payload = harness.payload()
    assert hook.memory_call(payload, SERVER) == (
        "memory_read",
        {"ServerName": SERVER, "ToolName": "memory_read", "Arguments": {}},
    )
    assert hook.memory_call(payload, None) is not None
    assert hook.memory_call(payload, "another_server") is None
    assert hook.memory_call(harness.payload(tool="memory_read", server="another_server"), SERVER) is None
    assert hook.memory_call(harness.payload(tool=None), SERVER) is None
    assert hook.memory_call(harness.payload(tool="run_command"), SERVER) is None
    plain = {
        "toolCall": {
            "name": "call_mcp_tool",
            "args": {"ServerName": SERVER, "ToolName": "run_command", "Arguments": {}},
        }
    }
    assert hook.memory_call(plain, SERVER) is None
    assert hook.memory_call({"toolCall": {"name": "run_command", "args": {}}}, SERVER) is None
    assert hook.memory_call({"toolCall": {"name": "call_mcp_tool", "args": None}}, SERVER) is None


def test_the_hook_issues_its_ticket_only_for_a_root_write_or_any_read(harness: Harness) -> None:
    harness.issue(harness.payload(tool="memory_save", arguments={"title": "T"}))
    tickets = harness.tickets()
    assert len(tickets) == 1
    assert tickets[0]["tool_name"] == "memory_save"
    assert tickets[0]["args_sha256"] == canonical_args_digest({"title": "T"})
    assert tickets[0]["project_dir"] == str(harness.workspace.resolve())

    harness.issue(harness.payload(tool="memory_save", arguments={"title": "S"}, conversation="sub", root=CONVERSATION))
    assert len(harness.tickets()) == 1
    harness.issue(harness.payload(tool="memory_read", conversation="sub", root=CONVERSATION))
    assert len(harness.tickets()) == 2


def test_no_ticket_is_issued_for_an_unusable_call(harness: Harness) -> None:
    harness.issue(harness.payload(transcript=harness.root / "outside.jsonl"))
    harness.issue(harness.payload(transcript=harness.artifacts))
    harness.issue(harness.payload(step=None))
    harness.issue(harness.payload(step=-1))
    harness.issue(harness.payload(step=True))
    assert harness.tickets() == []

    harness.tree.records[10] = process(10, 0, "/usr/bin/python")
    diagnostic = io.StringIO()
    call = harness.payload()["toolCall"]
    assert isinstance(call, dict)
    args = call["args"]
    assert isinstance(args, dict)
    hook.issue_ticket(
        harness.payload(),
        "memory_read",
        args,
        tree=harness.tree,
        registry=harness.registry,
        diagnostic=diagnostic,
    )
    assert harness.tickets() == []
    assert "could not find its Antigravity host" in diagnostic.getvalue()


def test_an_incomplete_call_reports_why_it_issues_nothing(harness: Harness) -> None:
    diagnostic = io.StringIO()
    hook.issue_ticket(
        {"conversationId": CONVERSATION},
        "memory_read",
        {"ServerName": SERVER},
        tree=harness.tree,
        registry=harness.registry,
        diagnostic=diagnostic,
    )
    assert harness.tickets() == []
    assert "incomplete" in diagnostic.getvalue()


async def test_session_start_injects_the_workspace_catalog_once(harness: Harness) -> None:
    store = FileMemoryStore(harness.registry.root)
    await seed(store)
    await seed(store, title="Use the project linter", project=str(harness.workspace))
    output = io.StringIO()
    await hook.session_start(startup(harness), store=store, output=output, diagnostic=io.StringIO())
    document = json.loads(output.getvalue())
    text = document["injectSteps"][0]["systemMessage"]["systemMessage"]
    assert "Use SQLite" in text and "Use the project linter" in text

    sub = io.StringIO()
    await hook.session_start(startup(harness, conversation="sub"), store=store, output=sub, diagnostic=io.StringIO())
    assert sub.getvalue() == ""

    empty = io.StringIO()
    await hook.session_start(
        startup(harness),
        store=FileMemoryStore(harness.root / "empty"),
        output=empty,
        diagnostic=io.StringIO(),
    )
    assert empty.getvalue() == ""


async def test_session_start_injects_nothing_when_the_project_cannot_bind(
    harness: Harness, monkeypatch: pytest.MonkeyPatch
) -> None:
    store = FileMemoryStore(harness.registry.root)
    await seed(store)
    await seed(store, title="Use the project linter", project=str(harness.workspace))

    def unavailable(directory: str) -> object:
        raise MemoryOperationError("memory_store_unavailable", "Git is unavailable.")

    monkeypatch.setattr("chrys.service.memory.project.bind_project", unavailable)
    output = io.StringIO()
    diagnostic = io.StringIO()
    await hook.session_start(startup(harness), store=store, output=output, diagnostic=diagnostic)
    # A failed binding is an unavailable workspace, never a silent global fallback.
    assert output.getvalue() == ""
    assert "binding is unavailable" in diagnostic.getvalue()


def test_an_invalid_workspace_is_never_authorized_as_a_no_project_session(harness: Harness) -> None:
    for cwd in ("", "/"):
        payload = harness.payload(tool="memory_save")
        payload["cwd"] = cwd
        diagnostic = io.StringIO()
        call = payload["toolCall"]
        assert isinstance(call, dict)
        args = call["args"]
        assert isinstance(args, dict)
        hook.issue_ticket(
            payload,
            "memory_save",
            args,
            tree=harness.tree,
            registry=harness.registry,
            diagnostic=diagnostic,
            allow_global_without_project=True,
        )
        assert harness.tickets() == []
        assert "workspace is invalid" in diagnostic.getvalue()


def test_a_missing_workspace_needs_the_explicit_host_authorization(harness: Harness) -> None:
    payload = harness.payload(tool="memory_save")
    payload.pop("cwd")
    diagnostic = io.StringIO()
    call = payload["toolCall"]
    assert isinstance(call, dict)
    args = call["args"]
    assert isinstance(args, dict)
    hook.issue_ticket(
        payload,
        "memory_save",
        args,
        tree=harness.tree,
        registry=harness.registry,
        diagnostic=diagnostic,
    )
    assert harness.tickets() == []
    assert "no project workspace" in diagnostic.getvalue()

    hook.issue_ticket(
        payload,
        "memory_save",
        args,
        tree=harness.tree,
        registry=harness.registry,
        diagnostic=io.StringIO(),
        allow_global_without_project=True,
    )
    tickets = harness.tickets()
    assert len(tickets) == 1
    assert tickets[0]["project_dir"] is None
    assert tickets[0]["allow_global_without_project"] is True


async def test_session_start_without_a_workspace_only_reads_global_when_the_host_allows_it(
    harness: Harness,
) -> None:
    from chrys.app.memory_hosts.antigravity.history import sessions_index_path

    store = FileMemoryStore(harness.registry.root)
    await seed(store)
    absent = startup(harness)
    absent.pop("cwd")
    denied = io.StringIO()
    diagnostic = io.StringIO()
    await hook.session_start(absent, store=store, output=denied, diagnostic=diagnostic)
    assert denied.getvalue() == ""
    assert "no project workspace" in diagnostic.getvalue()
    assert not sessions_index_path(store.root).exists()

    allowed = io.StringIO()
    await hook.session_start(
        absent,
        store=store,
        output=allowed,
        diagnostic=io.StringIO(),
        allow_global_without_project=True,
    )
    text = json.loads(allowed.getvalue())["injectSteps"][0]["systemMessage"]["systemMessage"]
    assert "Use SQLite" in text
    assert not sessions_index_path(store.root).exists()


async def test_session_start_with_an_invalid_workspace_injects_nothing(harness: Harness) -> None:
    store = FileMemoryStore(harness.registry.root)
    await seed(store)
    payload = startup(harness)
    payload["cwd"] = "/"
    output = io.StringIO()
    diagnostic = io.StringIO()
    await hook.session_start(
        payload,
        store=store,
        output=output,
        diagnostic=diagnostic,
        allow_global_without_project=True,
    )
    assert output.getvalue() == ""
    assert "workspace is invalid" in diagnostic.getvalue()


def test_main_falls_back_to_the_event_contract_when_input_cannot_be_read(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    def broken(stream: object) -> Mapping[str, object] | None:
        raise RuntimeError("stdin exploded")

    monkeypatch.setattr(hook, "read_hook_input", broken)
    assert hook.main(["--event", "SessionStart"]) == 0
    assert capsys.readouterr().out == "{}\n"
    assert hook.main(["--event", "PreToolUse"]) == 0
    assert json.loads(capsys.readouterr().out) == {"decision": "allow"}
    assert hook.main(["--event", "Unknown"]) == 0
    assert capsys.readouterr().out == "{}\n"


def test_main_discards_an_oversized_payload_and_keeps_the_host_moving(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(hook, "read_hook_input", lambda stream: None)
    assert hook.main(["--event", "PreToolUse"]) == 0
    assert json.loads(capsys.readouterr().out) == {"decision": "allow"}
    assert hook.main(["--event", "SessionStart"]) == 0
    assert capsys.readouterr().out == "{}\n"


def test_an_unknown_event_never_reads_the_payload(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    reads: list[object] = []

    def record(stream: object) -> Mapping[str, object] | None:
        reads.append(stream)
        return None

    monkeypatch.setattr(hook, "read_hook_input", record)
    assert hook.main(["--event", "Stop"]) == 0
    assert capsys.readouterr().out == "{}\n"
    assert reads == []


def test_session_start_failures_after_bootstrap_still_emit_an_empty_update(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr("chrys.orchestration.startup.bootstrap_runtime", lambda **kwargs: None)
    monkeypatch.setattr(
        "chrys.foundation.platform.get_platform", lambda: SimpleNamespace(config_dir=tmp_path / "config")
    )
    monkeypatch.setattr("chrys.app.memory_hosts.host_process.find_host_matching", lambda *args, **kwargs: HostKey(1, 1))

    async def broken(*args: object, **kwargs: object) -> None:
        raise RuntimeError("store unavailable")

    monkeypatch.setattr(hook, "session_start", broken)
    monkeypatch.setattr(hook, "read_hook_input", lambda stream: startup(payload_harness(tmp_path)))
    assert hook.main(["--event", "SessionStart"]) == 0
    assert capsys.readouterr().out == "{}\n"


def payload_harness(tmp_path: Path) -> Harness:
    artifacts = tmp_path / "payload" / "artifacts"
    transcript = artifacts / "logs" / "transcript_full.jsonl"
    transcript.parent.mkdir(parents=True)
    workspace = tmp_path / "payload" / "workspace"
    workspace.mkdir(parents=True)
    return Harness(tmp_path, workspace, artifacts, transcript, live_tree(), AntigravityRegistry(tmp_path / "memory"))


def child_environment(tmp_path: Path) -> dict[str, str]:
    home = tmp_path / "home"
    home.mkdir(exist_ok=True)
    env = {**os.environ}
    env.update(
        {
            "HOME": str(home),
            "USERPROFILE": str(home),
            "APPDATA": str(home / "AppData" / "Roaming"),
            "XDG_CONFIG_HOME": str(home / ".config"),
            "PYTHONIOENCODING": "utf-8",
        }
    )
    existing = env.get("PYTHONPATH")
    env["PYTHONPATH"] = str(SRC_ROOT) if not existing else f"{SRC_ROOT}{os.pathsep}{existing}"
    return env


def run_hook(script: str, stdin: bytes, *, env: dict[str, str], tmp_path: Path) -> subprocess.CompletedProcess[bytes]:
    return subprocess.run(
        [sys.executable, "-c", script],
        input=stdin,
        capture_output=True,
        env=env,
        cwd=tmp_path,
        timeout=120,
        check=False,
    )


FAST_PATH_SCRIPT = """
import sys
from chrys.app.memory_hosts.antigravity import hook
from chrys.foundation.platform import get_platform

code = hook.main(["--event", "PreToolUse"])
loaded = [
    name
    for name in (
        "psutil",
        "chrys.app.memory_hosts.host_process",
        "chrys.app.memory_hosts.antigravity.registry",
        "chrys.app.memory_hosts.antigravity.conversation",
        "chrys.orchestration.startup",
        "chrys.service.memory.storage.file_store",
    )
    if name in sys.modules
]
print("MODULES=" + ",".join(loaded), file=sys.stderr)
print("CONFIG=" + str(get_platform().config_dir), file=sys.stderr)
raise SystemExit(code)
"""

SESSION_START_SCRIPT = """
import os
import sys
from chrys.app.memory_hosts import host_process
from chrys.app.memory_hosts.antigravity import hook
from chrys.app.memory_hosts.host_process import ProcessInfo

class FakeTree:
    def inspect(self, pid):
        if pid == os.getpid():
            return ProcessInfo(pid, 20, sys.executable, 1, None)
        if pid == 20:
            return ProcessInfo(20, 0, "/fixtures/agy", 2, None)
        return None

host_process.SystemProcessTree = FakeTree
raise SystemExit(hook.main(["--event", "SessionStart"]))
"""

CONFIG_DIR_SCRIPT = """
from chrys.foundation.platform import get_platform
print(get_platform().config_dir)
"""


def test_the_non_memory_fast_path_never_loads_the_heavy_host_modules(tmp_path: Path) -> None:
    harness = payload_harness(tmp_path)
    env = child_environment(tmp_path)
    payload = json.dumps(
        {"conversationId": CONVERSATION, "toolCall": {"name": "run_command", "args": {"CommandLine": "ls"}}}
    ).encode("utf-8")
    result = run_hook(FAST_PATH_SCRIPT, payload, env=env, tmp_path=tmp_path)
    assert result.returncode == 0, result.stderr
    assert json.loads(result.stdout) == {"decision": "allow"}
    diagnostics = result.stderr.decode("utf-8")
    assert "MODULES=\n" in diagnostics or diagnostics.endswith("MODULES=\n")
    config = next(line for line in diagnostics.splitlines() if line.startswith("CONFIG="))[len("CONFIG=") :]
    assert not (Path(config) / "memory-v2").exists()
    assert harness.tickets() == []


def test_the_session_start_hook_sees_the_seeded_catalog(tmp_path: Path) -> None:
    env = child_environment(tmp_path)
    config_result = run_hook(CONFIG_DIR_SCRIPT, b"", env=env, tmp_path=tmp_path)
    assert config_result.returncode == 0, config_result.stderr
    config_dir = Path(config_result.stdout.decode("utf-8").strip())
    asyncio.run(seed(FileMemoryStore(config_dir / "memory-v2"), title="Use the seeded memory"))
    harness = payload_harness(tmp_path)
    payload = json.dumps(startup(harness)).encode("utf-8")
    result = run_hook(SESSION_START_SCRIPT, payload, env=env, tmp_path=tmp_path)
    assert result.returncode == 0, result.stderr
    text = json.loads(result.stdout)["injectSteps"][0]["systemMessage"]["systemMessage"]
    assert "Use the seeded memory" in text


def test_an_oversized_stdin_is_drained_before_the_hook_exits(tmp_path: Path) -> None:
    env = child_environment(tmp_path)
    payload = b'{"toolCall":' + b" " * (4 * 1024 * 1024) + b"}"
    result = run_hook(
        "from chrys.app.memory_hosts.antigravity import hook; raise SystemExit(hook.main(['--event', 'PreToolUse']))",
        payload,
        env=env,
        tmp_path=tmp_path,
    )
    assert result.returncode == 0, result.stderr
    assert json.loads(result.stdout) == {"decision": "allow"}


async def test_removing_auto_extract_profile_revokes_existing_session(
    harness: Harness, monkeypatch: pytest.MonkeyPatch
) -> None:
    from chrys.app.memory_hosts.antigravity.history import load_authorizations

    monkeypatch.setattr(hook, "_authorized_profile", lambda selector: ("canonical-profile", "a" * 64))
    monkeypatch.setattr(
        "chrys.app.memory_hosts.maintain.maybe_start",
        lambda root, *, project_dir, project_id, model_profile, active_count=None: "not_due",
    )
    store = FileMemoryStore(harness.registry.root)
    for selected in ("deepseek", None):
        await hook.session_start(
            startup(harness), store=store, output=io.StringIO(), diagnostic=io.StringIO(), auto_extract_profile=selected
        )
        records = load_authorizations(store.root)
        assert bool(records) is (selected is not None)
