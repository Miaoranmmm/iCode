# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.

"""The isolated v1-to-v2 migration: itemized, idempotent and never in place."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path

import pytest
import yaml

from chrys.app.memory_hosts import migrate_v1_to_v2
from chrys.app.memory_hosts.maintain import load_state
from chrys.app.memory_hosts.migrate_v1_to_v2 import MANIFEST_NAME, MigrationError, migrate
from chrys.service.memory.storage.deleted import read_registry, source_key
from chrys.service.memory.storage.file_store import FileMemoryStore
from chrys.service.memory.storage.store import GLOBAL_SCOPE, MemoryScope

PROJECT_ID = "0123456789abcdef"
PROJECT = MemoryScope("project", PROJECT_ID)
OLD = "aaaaaaaaaaaa"
OTHER = "bbbbbbbbbbbb"
BASELINE_SHA = "a" * 64
SESSION = "s-1"


def v1_entry(**fields: object) -> bytes:
    front = {
        "schema": 1,
        "id": OLD,
        "type": "intent",
        "scope": "project",
        "title": "Use SQLite",
        "applies_when": None,
        "created": "2026-11-01T00:00:00Z",
        "updated": "2026-11-02T00:00:00Z",
        "written_by": "model",
        "quotes": [{"text": "Use SQLite.", "via": "message", "session": "s-1"}],
        "context": None,
        "evidence": [],
    }
    front.update(fields)
    return ("---\n" + yaml.safe_dump(front, sort_keys=False) + "---\nUse SQLite locally.\n").encode("utf-8")


def make_source(root: Path) -> Path:
    source = root / "v1"
    project_dir = source / "projects" / PROJECT_ID
    global_dir = source / "global"
    project_dir.mkdir(parents=True)
    global_dir.mkdir(parents=True)
    (project_dir / f"{OLD}.md").write_bytes(v1_entry())
    (project_dir / f"{OTHER}.md").write_bytes(
        v1_entry(id=OTHER, title="Withdrawn rule", status="withdrawn", status_basis={"text": "stop", "via": "message"})
    )
    (project_dir / "cccccccccccc.md").write_bytes(
        v1_entry(id="cccccccccccc", title="Engineering", type="engineering", quotes=[])
    )
    (global_dir / "dddddddddddd.md").write_bytes(
        v1_entry(
            id="dddddddddddd",
            scope="global",
            title="Context rule",
            context={"text": "assistant said", "session": "s-1"},
        )
    )
    (global_dir / "eeeeeeeeeeee.md").write_bytes(
        v1_entry(id="eeeeeeeeeeee", scope="global", title="Hand written", quotes=[{"text": "x", "via": "cli"}])
    )
    (global_dir / "111111111111.md").write_bytes(v1_entry(id="111111111111", scope="global", title="Global rule"))
    (global_dir / "rules.json").write_text(json.dumps(["global:111111111111"]), encoding="utf-8")
    (project_dir / "rules.json").write_text(json.dumps([f"project:{OLD}", "global:111111111111"]), encoding="utf-8")
    (project_dir / "archive").mkdir()
    (project_dir / "archive" / "older.md").write_text("archived v1 note", encoding="utf-8")
    (global_dir / "archive").mkdir()
    (global_dir / "archive" / "older.md").write_text("global archived note", encoding="utf-8")
    (source / "extraction.json").write_text(
        json.dumps(
            {
                "version": 1,
                "projects": {
                    PROJECT_ID: {
                        "antigravity": {
                            SESSION: {"updated": {"updated_ns": 1, "sha256": BASELINE_SHA}},
                        }
                    }
                },
            }
        )
        + "\n",
        encoding="utf-8",
    )
    return source


def manifest(target: Path) -> dict[str, object]:
    return json.loads((target / MANIFEST_NAME).read_text(encoding="utf-8"))


@pytest.mark.parametrize("pin_alias", [False, True])
def test_migration_classifies_every_item_and_converts_only_user_quotes(tmp_path: Path, pin_alias: bool) -> None:
    source = make_source(tmp_path)
    if pin_alias:
        project = source / "projects" / PROJECT_ID
        alias = "project:ffffffffffff"
        (project / f"{OLD}.md").write_bytes(v1_entry(merged_from=[alias]))
        (project / "rules.json").write_text(json.dumps([alias]), encoding="utf-8")
    target = tmp_path / "v2"
    result = migrate(source, target, tmp_path / "backup")
    assert result["counts"] == {
        "archived": 2,
        "context": 1,
        "engineering": 1,
        "live": 2,
        "no_session": 1,
        "withdrawn": 1,
    }
    assert result["complete"] is True
    rows = {row["ref"]: row for row in result["items"] if "ref" in row}
    assert rows[f"project:{OLD}"]["kind"] == "live"
    assert rows[f"project:{OTHER}"]["kind"] == "withdrawn"
    assert rows["project:cccccccccccc"]["kind"] == "engineering"
    assert rows["global:dddddddddddd"]["kind"] == "context"
    assert rows["global:eeeeeeeeeeee"]["kind"] == "no_session"

    store = FileMemoryStore(target)
    entries = asyncio.run(store.list_entries(PROJECT))
    assert [(item.entry.id, item.entry.pinned) for item in entries] == [(OLD, True)]
    assert entries[0].entry.sources[0].session == "s-1"
    globals_ = asyncio.run(store.list_entries(GLOBAL_SCOPE))
    assert [(item.entry.id, item.entry.pinned) for item in globals_] == [("111111111111", False)]

    # Withdrawn entries are archived and recorded, never made active.
    archived = target / "archive" / "withdrawn" / "projects" / PROJECT_ID / f"{OTHER}.md"
    assert archived.is_file()
    # Each scope's archive keeps its original scope-relative path: equal file names do not collide.
    assert (target / "archive" / "v1" / "global" / "archive" / "older.md").is_file()
    assert (target / "archive" / "v1" / "projects" / PROJECT_ID / "archive" / "older.md").is_file()
    registry = read_registry(target / "projects" / PROJECT_ID, strict=True)
    assert registry.ids == frozenset({OTHER})
    assert source_key("Use SQLite.", host="", session=SESSION, item=None) in registry.sources
    # The v1 success watermark moves across unchanged; it grants no new authorization.
    assert (target / "extraction.json").read_bytes() == (source / "extraction.json").read_bytes()
    assert result["watermark"] == "copied"
    assert result["watermarks_imported"] == 1
    state = load_state(target)
    baseline = state.project(PROJECT_ID).extraction.watermarks[SESSION]
    assert (baseline.sha256, baseline.complete, baseline.baseline) == (BASELINE_SHA, True, True)
    assert (source / f"projects/{PROJECT_ID}/{OLD}.md").is_file()


def test_a_second_run_into_a_fresh_staging_target_is_identical(tmp_path: Path) -> None:
    source = make_source(tmp_path)
    first_target = tmp_path / "v2"
    second_target = tmp_path / "v2-again"
    first = migrate(source, first_target, tmp_path / "backup")
    second = migrate(source, second_target, tmp_path / "backup-2")
    assert second["items"] == first["items"]
    assert second["counts"] == first["counts"]
    first_files = {
        path.relative_to(first_target): path.read_bytes()
        for path in sorted(first_target.rglob("*"))
        if path.is_file() and path.name not in {MANIFEST_NAME, "maintain.json"}
    }
    second_files = {
        path.relative_to(second_target): path.read_bytes()
        for path in sorted(second_target.rglob("*"))
        if path.is_file() and path.name not in {MANIFEST_NAME, "maintain.json"}
    }
    assert second_files == first_files
    for root in (first_target, second_target):
        baseline = load_state(root).project(PROJECT_ID).extraction.watermarks[SESSION]
        assert (baseline.sha256, baseline.complete, baseline.baseline) == (BASELINE_SHA, True, True)
    entries = asyncio.run(FileMemoryStore(second_target).list_entries(PROJECT))
    assert len(entries) == 1


def test_a_failed_write_is_never_reported_as_a_live_entry(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    source = make_source(tmp_path)
    monkeypatch.setattr(migrate_v1_to_v2, "_write_entry", lambda *args: "write_failed")
    with pytest.raises(migrate_v1_to_v2.MigrationError, match="staged library"):
        migrate(source, tmp_path / "v2", tmp_path / "backup")
    assert not (tmp_path / "v2").exists()


def test_a_bom_and_crlf_v1_file_is_read_as_a_live_entry(tmp_path: Path) -> None:
    source = tmp_path / "v1"
    project_dir = source / "projects" / PROJECT_ID
    (source / "global").mkdir(parents=True)
    project_dir.mkdir(parents=True)
    data = b"\xef\xbb\xbf" + v1_entry().replace(b"\n", b"\r\n")
    (project_dir / f"{OLD}.md").write_bytes(data)

    result = migrate(source, tmp_path / "v2", tmp_path / "backup")

    assert result["complete"] is True
    assert result["counts"] == {"live": 1}
    entry = asyncio.run(FileMemoryStore(tmp_path / "v2").get(PROJECT, f"project:{OLD}"))
    assert entry.entry.body == "Use SQLite locally."
    assert entry.entry.sources[0].text == "Use SQLite."


def test_a_withdrawn_entry_inside_an_archive_is_registered(tmp_path: Path) -> None:
    source = tmp_path / "v1"
    project_dir = source / "projects" / PROJECT_ID
    (source / "global").mkdir(parents=True)
    (project_dir / "archive").mkdir(parents=True)
    withdrawn = v1_entry(
        id=OTHER,
        status="withdrawn",
        status_basis={"text": "stop", "via": "message"},
    )
    (project_dir / "archive" / f"{OTHER}.md").write_bytes(withdrawn)

    result = migrate(source, tmp_path / "v2", tmp_path / "backup")

    assert result["complete"] is True
    assert result["counts"] == {"archived": 1}
    registry = read_registry(tmp_path / "v2" / "projects" / PROJECT_ID, strict=True)
    assert registry.ids == frozenset({OTHER})
    assert source_key("Use SQLite.", host="", session=SESSION, item=None) in registry.sources


def test_an_archive_copy_never_overwrites_an_existing_file(tmp_path: Path) -> None:
    target = tmp_path / "v2"
    relative = Path("projects") / PROJECT_ID / "archive" / "older.md"
    destination = target / "archive" / "v1" / relative
    destination.parent.mkdir(parents=True)
    destination.write_bytes(b"first")

    assert migrate_v1_to_v2._archive_v1(target, relative, b"second") is False
    assert destination.read_bytes() == b"first"
    assert migrate_v1_to_v2._archive_v1(target, Path("global") / "older.md", b"second") is True


def test_a_non_empty_target_is_rejected(tmp_path: Path) -> None:
    source = make_source(tmp_path)
    target = tmp_path / "v2"
    target.mkdir()
    (target / "existing").write_text("not empty", encoding="utf-8")
    with pytest.raises(MigrationError):
        migrate(source, target, tmp_path / "backup")


def test_source_and_target_must_differ_and_must_not_overlap(tmp_path: Path) -> None:
    source = make_source(tmp_path)
    with pytest.raises(MigrationError):
        migrate(source, source, tmp_path / "backup")
    with pytest.raises(MigrationError):
        migrate(tmp_path / "absent", tmp_path / "v2", tmp_path / "backup")
    with pytest.raises(MigrationError):
        migrate(source, source / "nested", tmp_path / "backup")
    with pytest.raises(MigrationError):
        migrate(source, tmp_path / "v2", source / "backup")
    with pytest.raises(MigrationError):
        migrate(source, tmp_path / "v2", tmp_path / "v2" / "backup")


def test_each_run_keeps_a_full_source_backup(tmp_path: Path) -> None:
    source = make_source(tmp_path)
    result = migrate(source, tmp_path / "v2", tmp_path / "backup")
    backup = Path(str(result["backup"]))
    assert backup.is_dir()
    assert (backup / f"projects/{PROJECT_ID}/{OLD}.md").read_bytes() == (
        source / f"projects/{PROJECT_ID}/{OLD}.md"
    ).read_bytes()


@pytest.mark.parametrize("problem", ["filename", "scope", "duplicate"])
def test_migration_identity_preflight_never_publishes(tmp_path: Path, problem: str) -> None:
    source = make_source(tmp_path)
    if problem == "filename":
        (source / "projects" / PROJECT_ID / f"{OLD}.md").rename(source / "projects" / PROJECT_ID / "123456789abc.md")
    elif problem == "scope":
        (source / "projects" / PROJECT_ID / f"{OLD}.md").write_bytes(v1_entry(scope="global"))
    else:
        duplicate = source / "projects" / PROJECT_ID / "archive" / f"{OLD}.md"
        duplicate.write_bytes(v1_entry())
    with pytest.raises(MigrationError):
        migrate(source, tmp_path / "v2", tmp_path / "backup")
    assert not (tmp_path / "v2").exists()


def test_long_v1_quote_is_classified_before_any_live_write(tmp_path: Path) -> None:
    source = make_source(tmp_path)
    (source / "projects" / PROJECT_ID / f"{OLD}.md").write_bytes(
        v1_entry(quotes=[{"text": "x" * 501, "session": SESSION}])
    )
    result = migrate(source, tmp_path / "v2", tmp_path / "backup")
    rows = [row for row in result["items"] if row.get("id") == OLD]
    assert rows[0]["kind"] == "oversize"
    assert "500" in rows[0]["reason"]
    assert not (tmp_path / "v2" / "projects" / PROJECT_ID / f"{OLD}.md").exists()


def test_interrupted_build_never_publishes_a_partial_library(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    source = make_source(tmp_path)
    original = migrate_v1_to_v2._write_entry

    def interrupt(root, scope, entry):
        assert not (tmp_path / "v2").exists()
        original(root, scope, entry)
        raise OSError("interrupted")

    monkeypatch.setattr(migrate_v1_to_v2, "_write_entry", interrupt)
    with pytest.raises(OSError):
        migrate(source, tmp_path / "v2", tmp_path / "backup")
    assert not (tmp_path / "v2").exists()


@pytest.mark.parametrize("other_scope", ["global", "project"])
def test_equal_ids_in_distinct_scopes_are_valid(tmp_path: Path, other_scope: str) -> None:
    source = make_source(tmp_path)
    other = GLOBAL_SCOPE if other_scope == "global" else MemoryScope("project", "fedcba9876543210")
    directory = source / ("global" if other_scope == "global" else f"projects/{other.project_id}")
    directory.mkdir(parents=True, exist_ok=True)
    (directory / f"{OLD}.md").write_bytes(v1_entry(scope=other_scope))
    target = tmp_path / "v2"
    result = migrate(source, target, tmp_path / "backup")
    assert result["complete"] is True
    for scope in (PROJECT, other):
        assert asyncio.run(FileMemoryStore(target).get(scope, f"{scope.scope}:{OLD}")).entry.id == OLD


def test_incomplete_migration_retains_diagnostics_without_publishing(tmp_path: Path) -> None:
    source = make_source(tmp_path)
    (source / "global" / "ffffffffffff.md").write_text("not a memory", encoding="utf-8")
    target = tmp_path / "v2"
    result = migrate(source, target, tmp_path / "backup")
    assert result["complete"] is False
    assert not target.exists()
    assert manifest(Path(str(result["backup"]))) == result


@pytest.mark.parametrize(
    "payload",
    [
        b"{",
        b"\xff",
        b"[]",
        b'{"version":2,"projects":{}}',
        b'{"version":1,"projects":[]}',
        json.dumps({"version": 1, "projects": {PROJECT_ID: {"antigravity": {SESSION: {"updated": {}}}}}}).encode(),
        json.dumps(
            {"version": 1, "projects": {PROJECT_ID: {"antigravity": {SESSION: {"updated": {"sha256": "a" * 64}}}}}}
        ).encode(),
        json.dumps(
            {
                "version": 1,
                "projects": {
                    PROJECT_ID: {"antigravity": {SESSION: {"updated": {"sha256": "a" * 64, "updated_ns": "123"}}}}
                },
            }
        ).encode(),
        json.dumps(
            {
                "version": 1,
                "projects": {
                    PROJECT_ID: {"antigravity": {SESSION: {"updated": {"sha256": "a" * 64, "updated_ns": True}}}}
                },
            }
        ).encode(),
        b" " * (migrate_v1_to_v2.MAX_V1_ENTRY_BYTES + 1),
    ],
    ids=[
        "invalid_json",
        "invalid_utf8",
        "not_object",
        "version",
        "projects",
        "revision",
        "missing_updated_ns",
        "str_updated_ns",
        "bool_updated_ns",
        "oversize",
    ],
)
def test_invalid_watermark_blocks_publication_and_exits_nonzero(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], payload: bytes
) -> None:
    source = make_source(tmp_path)
    (source / "extraction.json").write_bytes(payload)
    target = tmp_path / "v2"
    monkeypatch.setattr(
        migrate_v1_to_v2,
        "bootstrap_runtime",
        lambda *, apply_patches, setup_telemetry, project_root: None,
    )
    result_code = migrate_v1_to_v2.main(
        ["--source", str(source), "--target", str(target), "--backup-dir", str(tmp_path / "backup")]
    )
    assert result_code != 0
    result = json.loads(capsys.readouterr().out)
    assert result["complete"] is False
    assert result["watermark"] == "unreadable"
    assert result["watermarks_imported"] == 0
    assert not target.exists()
    backup = Path(result["backup"])
    assert manifest(backup) == result
    assert (backup / "extraction.json").read_bytes() == payload


def test_absent_watermark_does_not_block_publication(tmp_path: Path) -> None:
    source = make_source(tmp_path)
    (source / "extraction.json").unlink()
    target = tmp_path / "v2"
    result = migrate(source, target, tmp_path / "backup")
    assert result["complete"] is True
    assert result["watermark"] == "absent"
    assert result["watermarks_imported"] == 0
    assert target.is_dir()


@pytest.mark.parametrize("projects", [{}, {PROJECT_ID: {"antigravity": {SESSION: {"updated": None}}}}])
def test_valid_watermark_without_successful_snapshots_can_be_copied(tmp_path: Path, projects: dict) -> None:
    source = make_source(tmp_path)
    data = json.dumps({"version": 1, "projects": projects}).encode("utf-8")
    (source / "extraction.json").write_bytes(data)
    target = tmp_path / "v2"
    result = migrate(source, target, tmp_path / "backup")
    assert result["complete"] is True
    assert result["watermark"] == "copied"
    assert result["watermarks_imported"] == 0
    assert (target / "extraction.json").read_bytes() == data
