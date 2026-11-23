# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.

"""Pre-topic extraction requests retain their prompt and schema bytes."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

from chrys.app.memory_hosts import executor_icode as executor_module
from chrys.app.memory_hosts.executor_icode import ICodeExecutor, extraction_tool_schemas
from chrys.service.memory.extraction import FULL_V3, FULL_V4, FULL_V5, FULL_V6, USER_V2, MaterialProfile, render_prompt
from chrys.service.memory.operations import MemoryReader
from chrys.service.memory.render import render_catalog
from chrys.service.memory.storage.file_store import FileMemoryStore
from chrys.service.memory.storage.store import MemoryEntryDraft
from tests.app.memory_hosts.executor_fakes import (
    PROJECT,
    RUN_ID,
    ClientFactory,
    RecordingLog,
    ScriptedWire,
    batch,
    call,
    prepared,
    response,
)

# These request bytes were recorded before the topic implementation, including
# the pre-existing pruning changes in this working tree.
FROZEN = (
    (
        USER_V2,
        "db3f384522dc31105b745d506670970093923af9facb659f31d435827c77dcf0",
        "e912afa6fe730c82b7b60a7e24e768175284157251e0121806f9608e2e47018a",
        "dada7446f6f5fd5581d291030ae3cc483a820f2569371c56fa192d7e3c7f3859",
    ),
    (
        FULL_V3,
        "f6e92ac39275e8eefc2ef2088555fd6ef5fa61c3b13a427d0e5ed3025e114d3a",
        "e0a02658d8350da98aa25bf6abb964b69f3c2dd181cf2f88df5f4ce45e495c83",
        "d7dab4607d83d2e67e2807ac323a57703bcfa3e7a5ca8c0df575c33f00646421",
    ),
    (
        FULL_V4,
        "3318416f4cc5ef5ca0e70e26cd781cc8c297bb7343aefd938378d8dbb17589a8",
        "e0a02658d8350da98aa25bf6abb964b69f3c2dd181cf2f88df5f4ce45e495c83",
        "1fa563795ad58b825a9c98f0ddab428b49545e79e6cfef058f136c1e230eaf44",
    ),
    (
        FULL_V5,
        "4bc1b047083f2991d2b2e8b6727d27421fc24be0c6229e9b2640b5ed8f250280",
        "e0a02658d8350da98aa25bf6abb964b69f3c2dd181cf2f88df5f4ce45e495c83",
        "c201dc95a5caae20c7ac1a2d0ceda090ddc2ea21f9f14338c38e270bbbe38a49",
    ),
    # Recorded from the code before the workspace catalog and capacity guidance.
    (
        FULL_V6,
        "76dfd5dd379a409040a900b49e8ec1bd82c31fd066a9d89581b11e060a800e8e",
        "a60614bdb7dbdb0a141c8286a5f891b11e58f3f491eff60e7049fe9b17438ce9",
        "c8e1facb53f516a3cc3cd616e92047f6c3b658c233f8be530a9938118dc7ecc8",
    ),
)


def digest(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


@pytest.mark.parametrize("profile,prompt,instructions,schema", FROZEN, ids=[item[0].name for item in FROZEN])
def test_legacy_request_bytes_remain_frozen(
    profile: MaterialProfile, prompt: str, instructions: str, schema: str
) -> None:
    assert digest(profile.prompt) == prompt
    assert digest(profile.instructions) == instructions
    assert digest(json.dumps(extraction_tool_schemas(profile), ensure_ascii=True, sort_keys=True)) == schema


@pytest.mark.parametrize("profile", (USER_V2, FULL_V3, FULL_V4, FULL_V5), ids=lambda item: item.name)
async def test_legacy_executor_keeps_topics_out_of_actual_request(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, profile: MaterialProfile
) -> None:
    wire = ScriptedWire([response(call("memory_search", {"query": "files"})), response(text="Done")])
    monkeypatch.setattr(executor_module, "create_client", ClientFactory(wire))
    store = FileMemoryStore(tmp_path / "memory")
    await store.create(
        PROJECT,
        MemoryEntryDraft("intent", "Keep files", "Keep source files.", "user", topic="Storage"),
    )
    source = batch()
    catalog = render_catalog(await MemoryReader(store, PROJECT).catalog())
    assert catalog is not None
    outcome = await ICodeExecutor(prepared(), store, RecordingLog(), RUN_ID, material_profile=profile).run(source)
    assert outcome.termination == "completed"
    messages, options = wire.requests[0]
    prompt = next(message.text for message in messages if message.role == "user")
    assert prompt == render_prompt(source, catalog, (), profile=profile)
    assert "Topics (expand" not in prompt
    save = next(tool for tool in options["tools"] if tool.name == "memory_save")
    assert "topic" not in save.parameters()["properties"]
