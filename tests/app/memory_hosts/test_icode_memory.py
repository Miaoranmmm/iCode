# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.

"""Exercise native root tools and persisted-session extraction together."""

from __future__ import annotations

import asyncio
import json
import os
import time
from dataclasses import replace
from typing import TYPE_CHECKING

from watchdog import observers
from watchdog.observers.polling import PollingObserver

from chrys.app.memory_hosts import maintain
from chrys.app.memory_hosts.antigravity.history import IDLE_SECONDS, load_authorizations
from chrys.app.memory_hosts.executor_icode import ProposalAnswer
from chrys.app.memory_hosts.icode import register_memory_turn, schedule_maintenance
from chrys.app.tui.screens.dialogs.approval import ApprovalDialog
from chrys.app.tui.screens.main import MainScreen
from chrys.foundation.events.bus import EventBus
from chrys.foundation.events.types import ApprovalRequest, SessionNew, UserMessage
from chrys.foundation.models.session_surface import SessionSurface
from chrys.foundation.models.workspace import Workspace
from chrys.orchestration.engine.build import builder
from chrys.service.approval.policy import ApprovalMode
from chrys.service.llm.mock import MockChatClient, MockResponse
from chrys.service.memory.project import bind_project
from chrys.service.memory.storage.file_store import FileMemoryStore
from chrys.service.profiles.agents.schema import AgentProfile, CompactionConfig, MemoryConfig, SkillsConfig, ToolsConfig
from chrys.service.profiles.models.schema import ModelProfile
from chrys.service.session.memory_sources import ICODE_MEMORY_HOST
from chrys.service.state.store import JsonFileStateStore
from tests.support.pipeline_helpers import make_mock_settings_and_registry
from tests.support.tui_app_harness import make_chrys_app
from tests.support.tui_helpers import click_when_settled
from tests.support.waiting import await_run_task_chain, wait_for

if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path

    from pytest import MonkeyPatch

    from chrys.service.session.memory_sources import PersistedMemoryTurn
    from tests.support.engines import AgentEngineFactory


def test_native_background_reads_agents_without_following_instruction_pointers(tmp_path: Path) -> None:
    pointer = "@[shared](GEMINI.md)"
    (tmp_path / "AGENTS.md").write_text(pointer, encoding="utf-8")
    (tmp_path / "GEMINI.md").write_text("Foreign instruction marker.", encoding="utf-8")
    assert maintain._references(tmp_path, host=ICODE_MEMORY_HOST) == (("AGENTS.md", pointer),)


async def test_tui_memory_lifecycle(tmp_path: Path, monkeypatch: MonkeyPatch, agent_engine: AgentEngineFactory) -> None:
    monkeypatch.setattr(observers, "Observer", PollingObserver)
    project = (tmp_path / "project").resolve()
    project.mkdir()
    (project / "AGENTS.md").write_text("Use project conventions for gizmos.", encoding="utf-8")
    (project / "GEMINI.md").write_text("Foreign instruction marker.", encoding="utf-8")
    root = tmp_path / "memory-v2"
    scope = bind_project(str(project))
    store = FileMemoryStore(root)
    settings, registry = make_mock_settings_and_registry()
    model = ModelProfile(
        id="native-probe",
        name="native-probe",
        provider="deepseek-openai",
        api_style="responses",
        model_id="probe",
    )
    registry.register(model)
    settings = replace(settings, model_profile=model.id, memory_enabled=True, memory_root_dir=str(root))

    client = MockChatClient()

    async def create_client(*args: object, **kwargs: object) -> MockChatClient:
        return client

    monkeypatch.setattr(builder, "create_client", create_client)
    bus = EventBus()
    saved_turns: list[PersistedMemoryTurn] = []
    requests: list[ApprovalRequest] = []

    async def register(turn: PersistedMemoryTurn) -> None:
        await asyncio.to_thread(register_memory_turn, turn, settings)
        saved_turns.append(turn)

    async def record_request(event: ApprovalRequest) -> None:
        requests.append(event)

    await bus.subscribe(ApprovalRequest, record_request)
    engine = agent_engine(
        bus,
        settings=settings,
        model_registry=registry,
        state_store=JsonFileStateStore(tmp_path / "sessions"),
        surface=SessionSurface.TUI,
        initial_approval_mode=ApprovalMode.BYPASS,
        initial_workspace=Workspace.from_cwd(str(project)),
        on_memory_turn_saved=register,
    )
    profile = AgentProfile(
        name="Code",
        instructions="Help with the project.",
        tools=ToolsConfig(builtins=[]),
        skills=SkillsConfig(auto_load_user_agents_skills=False, auto_load_cwd_agents_skills=False),
        compaction=CompactionConfig(enabled=False),
        memory=MemoryConfig(files=["AGENTS.md"]),
    )

    async def submit(prompt: str, tool_call: tuple[str, str, dict] | None = None) -> None:
        if tool_call:
            client.add_response(MockResponse(tool_calls=[tool_call]))
        client.add_response(MockResponse(text="Finished."))
        await bus.publish(UserMessage(text=prompt))

    async def finish_turn() -> None:
        await await_run_task_chain(engine, turn_state=engine.turns.turn_state, expect_installed=True)

    async def turn(prompt: str, tool_call: tuple[str, str, dict] | None = None) -> None:
        await submit(prompt, tool_call)
        await finish_turn()

    quote = "Remember that gizmo scripts previously used ultramarine output."
    learned_quote = "From now on, name new gizmo fixtures after rivers."
    app = make_chrys_app(tmp_path / "sessions", event_bus=bus, engine=engine, settings=settings)
    async with app.run_test(size=(120, 40)) as pilot:
        await wait_for(
            lambda: isinstance(app.screen, MainScreen) and app.screen.is_mounted,
            pilot=pilot,
            description="native main screen is mounted",
        )
        await engine.start(profile)
        await turn(quote, ("memory_save", "save", {"title": "Gizmo output", "body": quote, "quote": quote}))
        (saved,) = await store.list_entries(scope)
        assert saved.entry.title == "Gizmo output"
        assert saved.entry.sources[0].text == quote
        assert saved_turns
        source = saved_turns[0]
        assert not requests

        await bus.publish(SessionNew())
        await turn("What is the gizmo output convention?", ("memory_read", "read", {"ref": saved.entry.ref}))
        first_request, options = client.call_history[-2]
        catalog_request = "\n".join(message.text or "" for message in first_request)
        assert "<memory_catalog>" in catalog_request
        assert "Gizmo output" in catalog_request
        assert "Use project conventions for gizmos." in options["instructions"]
        assert "Foreign instruction marker." not in catalog_request + options["instructions"]
        read_request, _ = client.call_history[-1]
        assert any(
            quote in str(content.result)
            for message in read_request
            for content in message.contents
            if content.type == "function_result"
        )
        assert saved_turns[-1].session_id != source.session_id

        args = {"ref": saved.entry.ref, "version": saved.version}
        await submit("Please forget the gizmo output rule.", ("memory_delete", "delete-denied", args))
        await wait_for(
            lambda: isinstance(app.screen, ApprovalDialog) and app.screen.is_mounted,
            pilot=pilot,
            description="delete approval",
        )
        await click_when_settled(pilot, "#approval-no")
        await finish_turn()
        assert len(requests) == 1
        assert await store.list_entries(scope)
        await submit("Please forget the gizmo output rule.", ("memory_delete", "delete-approved", args))
        await wait_for(
            lambda: isinstance(app.screen, ApprovalDialog) and app.screen.is_mounted,
            pilot=pilot,
            description="delete approval",
        )
        await click_when_settled(pilot, "#approval-yes")
        await finish_turn()
        assert len(requests) == 2
        assert not await store.list_entries(scope)
        await turn(learned_quote)
        finished = saved_turns[-1]
        assert finished.session_id != source.session_id
        await bus.publish(SessionNew())
        await turn("Start another gizmo task.")
        request, _ = client.call_history[-1]
        assert all("Gizmo output" not in (message.text or "") for message in request)
    await engine.shutdown()

    authorizations = load_authorizations(root, project_id=scope.project_id, host=ICODE_MEMORY_HOST)
    assert {source.session_id, finished.session_id} <= {item.conversation_id for item in authorizations}
    assert not load_authorizations(root, project_id=scope.project_id)
    idle = time.time() - IDLE_SECONDS - 2
    for item in authorizations:
        os.utime(item.transcript_path, (idle, idle))
    launches = []

    def mark_launch(memory_root: Path, **options: object) -> str:
        launches.append((memory_root, options))
        return "launched"

    monkeypatch.setattr(maintain, "maybe_start", mark_launch)
    assert not schedule_maintenance(settings, str(project), "")
    assert launches == [
        (
            root,
            {
                "project_dir": project,
                "project_id": scope.project_id,
                "model_profile": model.id,
                "host": ICODE_MEMORY_HOST,
            },
        )
    ]

    async def proposal(
        model_profile: ModelProfile, prompt: str, *, before_send: Callable[[], None], **options: object
    ) -> ProposalAnswer:
        before_send()
        assert model_profile.id == model.id
        assert quote in prompt and learned_quote in prompt
        assert "Use project conventions for gizmos." in prompt
        assert "Foreign instruction marker." not in prompt
        proposals = [
            {
                "action": "create",
                "scope": "project",
                "title": title,
                "body": text,
                "sources": [{"text": text, "session": session}],
            }
            for title, text, session in (
                ("Do not resurrect deleted output", quote, source.session_id),
                ("Gizmo fixture names", learned_quote, finished.session_id),
            )
        ]
        return ProposalAnswer(json.dumps({"proposals": proposals}), {})

    report = await maintain.maintain(
        root,
        project_dir=project,
        model_profile=model.id,
        phases=("extraction",),
        runner=proposal,
        profile_resolver=registry.get,
        host=ICODE_MEMORY_HOST,
        force=True,
    )
    assert report.exit_code == 0, report
    assert report.phases[0].counts["skipped_deleted"] == 1
    (learned,) = await store.list_entries(scope)
    assert learned.entry.title == "Gizmo fixture names"
    assert learned.entry.sources[0].session == finished.session_id

    for enabled in (False, True):
        fresh_bus = EventBus()
        fresh = agent_engine(
            fresh_bus,
            settings=replace(settings, memory_enabled=enabled),
            model_registry=registry,
            state_store=JsonFileStateStore(tmp_path / f"fresh-{enabled}"),
            surface=SessionSurface.TUI,
            initial_workspace=Workspace.from_cwd(str(project)),
        )
        try:
            await fresh.start(profile)
            client.add_response(MockResponse(text="Finished."))
            await fresh_bus.publish(UserMessage(text="How should I name new gizmo fixtures?"))
            await await_run_task_chain(fresh, turn_state=fresh.turns.turn_state, expect_installed=True)
            messages, options = client.call_history[-1]
            wire = "\n".join(message.text or "" for message in messages)
            assert ("Gizmo fixture names" in wire) is enabled
            assert "Use project conventions for gizmos." in options["instructions"]
            assert "Gizmo output" not in wire and "Foreign instruction marker." not in wire
        finally:
            await fresh.shutdown()
