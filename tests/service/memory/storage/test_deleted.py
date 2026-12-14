# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.

"""The per-scope deletion registry, its fixed lock order and its fail-closed writer."""

from __future__ import annotations

import errno
import json
from pathlib import Path

import pytest

from chrys.service.memory.storage import deleted
from chrys.service.memory.storage.deleted import (
    DeletedSource,
    encode_registry,
    quote_digest,
    read_registry,
    scope_locks,
    source_is_retired,
    source_key,
    with_retired,
    write_registry,
)
from chrys.service.memory.storage.store import GLOBAL_SCOPE, MemoryOperationError, MemoryScope

PROJECT = MemoryScope("project", "0123456789abcdef")


def test_missing_registry_is_empty_and_damage_is_loud_only_for_writers(tmp_path: Path) -> None:
    assert read_registry(tmp_path, strict=False).ids == frozenset()
    (tmp_path / "deleted.json").write_text("{not json", encoding="utf-8")
    assert read_registry(tmp_path, strict=False).ids == frozenset()
    with pytest.raises(MemoryOperationError) as failure:
        read_registry(tmp_path, strict=True)
    assert failure.value.kind == "memory_registry_unavailable"


def test_registry_round_trip_retires_ids_and_sources(tmp_path: Path) -> None:
    source = source_key("Remember this.", host="antigravity", item="u-1")
    registry = with_retired(read_registry(tmp_path, strict=False), ("abcdefabcdef",), (source,))
    write_registry(tmp_path, registry)
    loaded = read_registry(tmp_path, strict=True)
    assert loaded.ids == frozenset({"abcdefabcdef"})
    assert source_is_retired(loaded, source)
    assert not source_is_retired(loaded, source_key("Other words.", host="antigravity", item="u-1"))


def test_a_wildcard_host_and_any_item_match(tmp_path: Path) -> None:
    recorded = DeletedSource(host="", item=None, digest=quote_digest("words"))
    registry = with_retired(read_registry(tmp_path, strict=False), (), (recorded,))
    assert source_is_retired(registry, source_key("words", host="antigravity", item="u-9"))
    assert not source_is_retired(registry, source_key("other words", host="antigravity", item=None))


def test_scope_locks_take_global_before_a_project(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    acquired: list[str] = []
    real = deleted.FileLock

    class Recording(real):  # type: ignore[misc]
        def acquire(self) -> None:
            acquired.append(self._path.parent.name)
            super().acquire()

    monkeypatch.setattr(deleted, "FileLock", Recording)
    # Callers pass scopes in either order; the helper normalizes to global, then the project.
    with scope_locks(tmp_path, (PROJECT, GLOBAL_SCOPE)):
        pass
    assert acquired == ["global", str(PROJECT.project_id)]


def test_a_damaged_registry_blocks_the_next_write(tmp_path: Path) -> None:
    write_registry(tmp_path, with_retired(read_registry(tmp_path, strict=False), ("abcdefabcdef",), ()))
    raw = (tmp_path / "deleted.json").read_bytes()
    (tmp_path / "deleted.json").write_bytes(raw[:-2])
    with pytest.raises(MemoryOperationError) as failure:
        read_registry(tmp_path, strict=True)
    assert failure.value.kind == "memory_registry_unavailable"


def test_a_missing_file_is_not_damage(tmp_path: Path) -> None:
    error = FileNotFoundError(errno.ENOENT, "gone")
    assert error.errno == errno.ENOENT
    assert read_registry(tmp_path / "absent", strict=True).ids == frozenset()


@pytest.mark.parametrize(
    "document",
    [
        {"schema": 3, "sources": [], "hidden": []},
        {"schema": 3, "ids": [], "hidden": []},
        {"schema": 3, "ids": [], "sources": []},
        {"schema": 3, "ids": [], "sources": [{"host": "a", "item": None}], "hidden": []},
        {"schema": 3, "ids": ["../../etc"], "sources": [], "hidden": []},
    ],
)
def test_a_strict_registry_rejects_missing_or_invalid_required_keys(
    tmp_path: Path, document: dict[str, object]
) -> None:
    (tmp_path / "deleted.json").write_text(json.dumps(document), encoding="utf-8")
    with pytest.raises(MemoryOperationError) as failure:
        read_registry(tmp_path, strict=True)
    assert failure.value.kind == "memory_registry_unavailable"


def test_a_registry_over_the_read_limit_is_never_written(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(deleted, "MAX_REGISTRY_BYTES", 20)
    registry = with_retired(read_registry(tmp_path, strict=False), ("abcdefabcdef", "123456789abc"), ())
    with pytest.raises(MemoryOperationError) as failure:
        write_registry(tmp_path, registry)
    assert failure.value.kind == "memory_full"
    assert not (tmp_path / "deleted.json").exists()
    assert len(encode_registry(registry)) > 20


def test_a_source_key_is_bound_to_its_host_and_session(tmp_path: Path) -> None:
    recorded = source_key("Remember this.", host="antigravity", session="s-1", item=None)
    registry = with_retired(read_registry(tmp_path, strict=False), (), (recorded,))
    assert source_is_retired(registry, source_key("Remember this.", host="antigravity", session="s-1", item=None))
    assert not source_is_retired(registry, source_key("Remember this.", host="antigravity", session="s-2", item=None))
    # A schema-2 record has no session and therefore covers every session.
    legacy = DeletedSource(host="antigravity", item=None, digest=quote_digest("Remember this."))
    assert source_is_retired(
        with_retired(read_registry(tmp_path, strict=False), (), (legacy,)),
        source_key("Remember this.", host="antigravity", session="s-2", item=None),
    )


def test_registry_keeps_only_schema_3_source_fields(tmp_path: Path) -> None:
    recorded = source_key("Use tabs in Python", host="antigravity", session="s", item="u")
    registry = with_retired(read_registry(tmp_path, strict=True), (), (recorded,))
    write_registry(tmp_path, registry)
    document = json.loads(encode_registry(registry))
    assert set(document["sources"][0]) == {"host", "session", "item", "digest"}
    assert b"Use tabs" not in encode_registry(registry)
    assert read_registry(tmp_path, strict=True) == registry
    assert source_is_retired(registry, source_key("  Use tabs in Python  ", host="antigravity", session="s", item="u"))
    assert source_is_retired(registry, source_key("tabs in Python", host="antigravity", session="s", item="u"))
    assert not source_is_retired(registry, source_key("tabs in Python", host="antigravity", session="s", item="v"))
    document["sources"][0]["text"] = "Use tabs in Python"
    (tmp_path / "deleted.json").write_text(json.dumps(document), encoding="utf-8")
    with pytest.raises(MemoryOperationError):
        read_registry(tmp_path, strict=True)
