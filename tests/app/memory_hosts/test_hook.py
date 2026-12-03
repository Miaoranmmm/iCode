# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.

"""Catalog delivery state transitions from the host hook specification."""

from __future__ import annotations

import asyncio
import io
import json
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import pytest

from chrys.app.memory_hosts.claude_code import hook
from chrys.app.memory_hosts.claude_code import registry as registry_module
from chrys.app.memory_hosts.claude_code.registry import DeliveryState, HostKey, ProcessInfo, Registry
from chrys.foundation.platform.files import atomic_write_owner_only_bytes
from chrys.service.memory.operations import MemoryReader
from chrys.service.memory.render import WITHDRAWN_CATALOG, render_workspace_catalog
from chrys.service.memory.rules import RuleList
from chrys.service.memory.storage.file_store import FileMemoryStore
from chrys.service.memory.storage.store import (
    GLOBAL_SCOPE,
    MemoryEntryDraft,
    MemoryOperationError,
    MemoryScope,
    Quote,
    ReferenceEvidence,
)
from tests.support.secure_files import plant_owner_only_bytes

KEY = HostKey(20, 17)


@dataclass
class Tree:
    argv: tuple[str, ...] | None = ("claude",)

    def inspect(self, pid: int) -> ProcessInfo | None:
        if pid == 10:
            return ProcessInfo(10, 20, "python", 18, ())
        if pid == 20:
            return ProcessInfo(20, 0, "claude", 17, self.argv)
        return None


@dataclass
class Harness:
    tree: Tree
    registry: Registry
    store: FileMemoryStore
    environ: dict[str, str]
    output: io.StringIO
    diagnostic: io.StringIO
    transcript: Path

    def event(self, event: str, source: str = "startup") -> dict[str, object]:
        return {
            "hook_event_name": event,
            "source": source,
            "session_id": "full-session-id",
            "transcript_path": str(self.transcript),
            "cwd": "/shell/has/moved",
            "prompt": "Never retained by the hook.",
            "prompt_id": "current-prompt",
            "last_assistant_message": "Done",
        }

    def invoke(self, event: str, source: str = "startup") -> str:
        self.output.seek(0)
        self.output.truncate()
        asyncio.run(
            hook.handle_hook(
                self.event(event, source),
                tree=self.tree,
                registry=self.registry,
                store=self.store,
                environ=self.environ,
                output=self.output,
                diagnostic=self.diagnostic,
                pid=10,
            )
        )
        return self.output.getvalue()

    def seed(self) -> str:
        asyncio.run(
            self.store.create(
                GLOBAL_SCOPE,
                MemoryEntryDraft(
                    "intent",
                    "Use SQLite",
                    "Use SQLite for durable local state.",
                    "model",
                    quotes=(Quote("Use SQLite", "message", "s"),),
                ),
            )
        )
        result = render_workspace_catalog(asyncio.run(MemoryReader(self.store, None).catalog()))
        assert result is not None
        return result

    def transcript_rows(self, *, catalog: str | None = None) -> None:
        rows: list[dict[str, object]] = []
        parent: str | None = None
        if catalog is not None:
            rows.append(
                {
                    "uuid": "catalog",
                    "parentUuid": None,
                    "type": "attachment",
                    "attachment": {
                        "type": "hook_additional_context",
                        "content": [catalog],
                    },
                }
            )
            parent = "catalog"
        rows.extend(
            [
                {
                    "uuid": "user",
                    "parentUuid": parent,
                    "type": "user",
                    "promptId": "current-prompt",
                    "origin": {"kind": "human"},
                    "message": {"role": "user", "content": "Use SQLite"},
                },
                {
                    "uuid": "assistant",
                    "parentUuid": "user",
                    "type": "assistant",
                    "message": {"role": "assistant", "content": [{"type": "text", "text": "Done"}]},
                },
                {"uuid": "summary", "parentUuid": "assistant", "type": "system", "subtype": "stop_hook_summary"},
                {"type": "last-prompt"},
            ]
        )
        plant_owner_only_bytes(self.transcript, ("\n".join(json.dumps(row) for row in rows) + "\n").encode("utf-8"))


@pytest.fixture
def harness(tmp_path: Path) -> Harness:
    return Harness(
        Tree(),
        Registry(tmp_path / "memory"),
        FileMemoryStore(tmp_path / "memory"),
        {"CLAUDE_PROJECT_DIR": str(tmp_path)},
        io.StringIO(),
        io.StringIO(),
        tmp_path / "transcript.jsonl",
    )


@pytest.mark.parametrize("source", ["startup", "clear", "resume", "fork", "compact"])
def test_session_start_forces_nonempty_catalog_without_writing_registration(harness: Harness, source: str) -> None:
    text = harness.seed()
    assert harness.invoke("SessionStart", source) == text + "\n"
    assert harness.invoke("SessionStart", source) == text + "\n"
    assert harness.registry.read_registration(KEY) is None
    assert harness.registry.read_delivery(KEY, "full-session-id") == DeliveryState("full-session-id", text, True)


@pytest.mark.parametrize(
    "source,expected",
    [
        ("startup", ""),
        ("clear", ""),
        ("resume", WITHDRAWN_CATALOG + "\n"),
        ("fork", WITHDRAWN_CATALOG + "\n"),
        ("compact", WITHDRAWN_CATALOG + "\n"),
    ],
)
def test_empty_session_start_uses_source_rule(harness: Harness, source: str, expected: str) -> None:
    assert harness.invoke("SessionStart", source) == expected
    assert harness.registry.read_delivery(KEY, "full-session-id") == DeliveryState(
        "full-session-id", None, False, delivered_text=expected.removesuffix("\n") or None
    )


def test_unknown_session_start_does_not_touch_binding_or_delivery(harness: Harness) -> None:
    harness.invoke("UserPromptSubmit")
    before = harness.registry.registration_path(KEY).read_bytes()
    delivery = harness.registry.delivery_path(KEY, "full-session-id").read_bytes()
    assert harness.invoke("SessionStart", "unknown") == ""
    assert harness.registry.registration_path(KEY).read_bytes() == before
    assert harness.registry.delivery_path(KEY, "full-session-id").read_bytes() == delivery


def test_ups_changed_text_or_redelivery_only_and_stable_twenty_rounds(harness: Harness) -> None:
    text = harness.seed()
    assert harness.invoke("UserPromptSubmit") == text + "\n"
    for _ in range(20):
        assert harness.invoke("UserPromptSubmit") == ""
    harness.registry.mark_redeliver(KEY, "full-session-id")
    assert harness.invoke("UserPromptSubmit") == text + "\n"
    assert harness.registry.needs_redeliver(KEY, "full-session-id") is False
    registration = harness.registry.read_registration(KEY)
    assert registration is not None
    assert registration.project_dir == harness.environ["CLAUDE_PROJECT_DIR"]
    assert "prompt" not in json.loads(harness.registry.registration_path(KEY).read_text(encoding="utf-8"))


def test_ups_empty_never_nonempty_does_not_withdraw_even_with_flag(harness: Harness) -> None:
    harness.registry.mark_redeliver(KEY, "full-session-id")
    assert harness.invoke("UserPromptSubmit") == ""
    assert harness.registry.needs_redeliver(KEY, "full-session-id") is False


def test_ups_empty_after_previous_catalog_withdraws_once(harness: Harness) -> None:
    harness.registry.write_delivery(KEY, DeliveryState("full-session-id", "old catalog", True))
    assert harness.invoke("UserPromptSubmit") == WITHDRAWN_CATALOG + "\n"
    assert harness.invoke("UserPromptSubmit") == ""
    assert harness.registry.read_delivery(KEY, "full-session-id") == DeliveryState("full-session-id", None, True)


@pytest.mark.parametrize("bad_project", ["missing", "relative", "deleted", "config-root-relative", "argv-unreadable"])
def test_invalid_project_registers_none_and_skips_catalog(harness: Harness, bad_project: str) -> None:
    harness.seed()
    harness.invoke("UserPromptSubmit")
    if bad_project == "missing":
        harness.environ.clear()
    elif bad_project == "relative":
        harness.environ["CLAUDE_PROJECT_DIR"] = "relative"
    elif bad_project == "deleted":
        harness.environ["CLAUDE_PROJECT_DIR"] += "/does-not-exist"
    elif bad_project == "config-root-relative":
        harness.tree.argv = ("claude", "--project-config-root=other")
    else:
        harness.tree.argv = None
    assert harness.invoke("UserPromptSubmit") == ""
    registration = harness.registry.read_registration(KEY)
    assert registration is not None and registration.project_dir is None
    assert "shell cwd is not used as a fallback" in harness.diagnostic.getvalue()


def test_missing_git_falls_back_to_global_for_catalog(harness: Harness, monkeypatch: pytest.MonkeyPatch) -> None:
    text = harness.seed()

    def fail_bind(cwd: str) -> None:
        raise FileNotFoundError("must not appear")

    monkeypatch.setattr(registry_module, "bind_project", fail_bind)
    assert harness.invoke("UserPromptSubmit") == text + "\n"
    assert "only global" in harness.diagnostic.getvalue()
    assert "must not appear" not in harness.diagnostic.getvalue()


def test_config_root_of_another_repository_falls_back_to_global_for_catalog(
    harness: Harness, tmp_path: Path, git_repo_factory: Callable[[Path], Path]
) -> None:
    text = harness.seed()
    project, other = git_repo_factory(tmp_path / "project"), git_repo_factory(tmp_path / "other")
    harness.environ["CLAUDE_PROJECT_DIR"] = str(project)
    harness.tree.argv = ("claude", f"--project-config-root={other}")
    assert harness.invoke("UserPromptSubmit") == text + "\n"
    registration = harness.registry.read_registration(KEY)
    assert registration is not None and registration.project_dir == str(project)
    assert "only global" in harness.diagnostic.getvalue()


def test_store_failure_cannot_withdraw_or_clear_flag(harness: Harness, monkeypatch: pytest.MonkeyPatch) -> None:
    harness.registry.write_delivery(KEY, DeliveryState("full-session-id", "old", True))
    harness.registry.mark_redeliver(KEY, "full-session-id")

    async def fail_catalog(self: MemoryReader) -> None:
        raise MemoryOperationError("memory_store_unavailable", "store unavailable")

    monkeypatch.setattr(MemoryReader, "catalog", fail_catalog)
    with pytest.raises(MemoryOperationError):
        harness.invoke("UserPromptSubmit")
    assert harness.output.getvalue() == ""
    assert harness.registry.needs_redeliver(KEY, "full-session-id") is True
    assert harness.registry.read_delivery(KEY, "full-session-id") == DeliveryState("full-session-id", "old", True)


def test_hook_reads_project_rule_list_and_skips_archived_global_rule(
    harness: Harness, monkeypatch: pytest.MonkeyPatch
) -> None:
    project = MemoryScope("project", "0123456789abcdef")
    monkeypatch.setattr(registry_module, "bind_project", lambda cwd: project)
    saved = asyncio.run(
        harness.store.create(
            GLOBAL_SCOPE,
            MemoryEntryDraft(
                "engineering",
                "Check durable state",
                "Check it.",
                "model",
                evidence=(ReferenceEvidence("state guide"),),
                topic="State",
            ),
        )
    )
    asyncio.run(
        harness.store.create(
            project,
            MemoryEntryDraft(
                "engineering", "A new finding", "A finding.", "model", evidence=(ReferenceEvidence("finding guide"),)
            ),
        )
    )
    asyncio.run(RuleList(harness.store.root, project).replace((saved.ref,), {saved.ref}))
    text = harness.invoke("UserPromptSubmit")
    assert f"Rules that apply across tasks:\n- {saved.ref} engineering — Check durable state\n" in text
    assert "New since the last review:" in text and "- State · 1 entries" in text
    asyncio.run(harness.store.archive(GLOBAL_SCOPE, saved.ref, saved.version))
    text = harness.invoke("UserPromptSubmit")
    assert "Rules that apply across tasks:" not in text and saved.ref not in text
    assert "New since the last review:" in text


def test_output_is_flushed_before_delivery_baseline_is_saved(harness: Harness, monkeypatch: pytest.MonkeyPatch) -> None:
    text = harness.seed()
    original = harness.registry.write_delivery

    def save(key: HostKey, state: DeliveryState) -> None:
        assert harness.output.getvalue() == text + "\n"
        original(key, state)

    monkeypatch.setattr(harness.registry, "write_delivery", save)
    assert harness.invoke("UserPromptSubmit") == text + "\n"


def test_stop_sets_only_redelivery_flag_and_ups_clears_it(harness: Harness) -> None:
    text = harness.seed()
    harness.invoke("UserPromptSubmit")
    registration = harness.registry.registration_path(KEY).read_bytes()
    delivery = harness.registry.delivery_path(KEY, "full-session-id").read_bytes()
    harness.transcript_rows()
    assert harness.invoke("Stop") == ""
    assert harness.registry.needs_redeliver(KEY, "full-session-id") is True
    assert harness.registry.registration_path(KEY).read_bytes() == registration
    assert harness.registry.delivery_path(KEY, "full-session-id").read_bytes() == delivery
    assert harness.invoke("UserPromptSubmit") == text + "\n"
    assert harness.registry.needs_redeliver(KEY, "full-session-id") is False


@pytest.mark.parametrize("target", ["catalog", "withdrawn"])
def test_stop_visible_catalog_or_withdrawal_does_not_repeat(harness: Harness, target: str) -> None:
    text = harness.seed() if target == "catalog" else None
    harness.registry.write_delivery(KEY, DeliveryState("full-session-id", text, True))
    harness.transcript_rows(catalog=text if text is not None else WITHDRAWN_CATALOG)
    for _ in range(20):
        assert harness.invoke("Stop") == ""
    assert harness.registry.needs_redeliver(KEY, "full-session-id") is False


def test_stop_unknown_or_missing_state_keeps_flags_and_catalog(harness: Harness) -> None:
    assert harness.invoke("Stop") == ""
    harness.registry.write_delivery(KEY, DeliveryState("full-session-id", "catalog", True))
    before = harness.registry.delivery_path(KEY, "full-session-id").read_bytes()
    for _ in range(20):
        assert harness.invoke("Stop") == ""
    assert harness.registry.needs_redeliver(KEY, "full-session-id") is False
    assert harness.registry.delivery_path(KEY, "full-session-id").read_bytes() == before


def test_oversized_stdin_is_fully_drained_without_json_parse() -> None:
    class Input(io.BytesIO):
        def __init__(self) -> None:
            super().__init__(b"{" + b" " * (hook.STDIN_LIMIT * 2))
            self.read_sizes: list[int] = []

        def read(self, size: int = -1) -> bytes:
            self.read_sizes.append(size)
            return super().read(size)

    stream = Input()
    assert hook.read_input(stream) is None
    assert stream.tell() == len(stream.getvalue())
    assert set(stream.read_sizes) == {64 * 1024}


def plant_job_status(
    harness: Harness, name: str, exit_code: int, finished: float, label: str = "Claude Code extraction"
) -> Path:
    logs = harness.registry.root / "auto-extract" / "logs"
    payload = json.dumps({"label": label, "exit_code": exit_code, "finished": finished}).encode("utf-8")
    # A later run replaces the status file, as the wrapper's os.replace does.
    atomic_write_owner_only_bytes(logs / f"{name}.status", payload)
    return logs / f"{name}.log"


def test_failed_job_is_shown_to_the_user_once_per_session_with_the_catalog_unchanged(harness: Harness) -> None:
    import time

    text = harness.seed()
    log = plant_job_status(harness, "job", 1, time.time() - 60)
    shown = json.loads(harness.invoke("UserPromptSubmit"))
    notice = shown["systemMessage"]
    assert notice.startswith("Memory Claude Code extraction failed with exit code 1 at ")
    assert notice.endswith(f"Log: {log}")
    assert shown["hookSpecificOutput"] == {"hookEventName": "UserPromptSubmit", "additionalContext": text}
    assert harness.registry.read_delivery(KEY, "full-session-id") == DeliveryState(
        "full-session-id", text, True, notice=notice
    )
    # Same failure, same session: nothing new to show and the catalog is unchanged.
    assert harness.invoke("UserPromptSubmit") == ""
    # A later run of the job fails again: the new failure is shown.
    plant_job_status(harness, "job", 3, time.time())
    assert "exit code 3" in json.loads(harness.invoke("UserPromptSubmit"))["systemMessage"]
    # The job recovers: nothing is shown and the next failure will be shown again.
    plant_job_status(harness, "job", 0, time.time())
    assert harness.invoke("UserPromptSubmit") == ""
    assert harness.registry.read_delivery(KEY, "full-session-id").notice is None


def test_session_start_shows_the_failure_with_the_catalog(harness: Harness) -> None:
    import time

    text = harness.seed()
    plant_job_status(harness, "review", 1, time.time(), label="memory review")
    shown = json.loads(harness.invoke("SessionStart"))
    assert shown["systemMessage"].startswith("Memory memory review failed with exit code 1 at ")
    assert shown["hookSpecificOutput"] == {"hookEventName": "SessionStart", "additionalContext": text}


def test_failure_notice_without_a_catalog_change_is_only_the_message(harness: Harness) -> None:
    import time

    text = harness.seed()
    assert harness.invoke("UserPromptSubmit") == text + "\n"
    plant_job_status(harness, "job", 1, time.time())
    shown = json.loads(harness.invoke("UserPromptSubmit"))
    assert set(shown) == {"systemMessage"}


def test_stop_never_shows_the_notice(harness: Harness) -> None:
    import time

    harness.seed()
    harness.invoke("UserPromptSubmit")
    plant_job_status(harness, "job", 1, time.time())
    assert harness.invoke("Stop") == ""


def test_delivery_state_written_before_notices_still_reads_as_valid(harness: Harness) -> None:
    path = harness.registry.delivery_path(KEY, "full-session-id")
    old = {"session_id": "full-session-id", "catalog_text": "c", "delivered_text": "c", "ever_nonempty": True}
    path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    plant_owner_only_bytes(path, json.dumps(old).encode("utf-8"))
    assert harness.registry.read_delivery(KEY, "full-session-id") == DeliveryState("full-session-id", "c", True)


def test_hook_failure_before_any_output_tells_the_user(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    def broken(stream: object) -> None:
        raise TypeError("broken environment")

    monkeypatch.setattr(hook, "read_input", broken)
    assert hook.main([]) == 0
    captured = capsys.readouterr()
    assert json.loads(captured.out) == {"systemMessage": "Memory hook failed (TypeError); memory may be out of date."}


def test_hook_failure_after_output_keeps_the_output(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    async def late_failure(
        payload: object,
        *,
        tree: object,
        registry: object,
        store: object,
        environ: object,
        output: io.StringIO,
        diagnostic: object,
        tuning: object,
        auto_extract_profile: str | None,
    ) -> None:
        output.write("catalog\n")
        raise OSError("delivery state")

    def bootstrap(*, configure_stdio: bool, apply_patches: bool, setup_telemetry: bool, project_root: None) -> None:
        return None

    monkeypatch.setattr(hook, "read_input", lambda stream: {"hook_event_name": "UserPromptSubmit"})
    monkeypatch.setattr(hook, "bootstrap_runtime", bootstrap)
    monkeypatch.setattr(hook, "handle_hook", late_failure)
    assert hook.main([]) == 0
    assert capsys.readouterr().out == "catalog\n"
