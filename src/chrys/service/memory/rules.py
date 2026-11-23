# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.

"""A project's selected cross-task rules, separate from stored entry schemas."""

from __future__ import annotations

import asyncio
import errno
import json
import logging
from collections.abc import Collection, Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Final, Protocol

from chrys.foundation.platform.files import atomic_write_owner_only_bytes, secure_open_owner_only_binary
from chrys.foundation.util.lock import FileLock
from chrys.service.memory.storage.file_store import LOCK_TIMEOUT_SECONDS, FileMemoryStore
from chrys.service.memory.storage.layout import scope_directory
from chrys.service.memory.storage.store import MemoryInputRejected, MemoryScope, MemoryStore

logger = logging.getLogger(__name__)

MAX_RULES: Final = 25
RULES_NAME: Final = "rules.json"


class RuleCandidate(Protocol):
    """An active entry as the list resolves it: its ref and the refs it absorbed."""

    @property
    def ref(self) -> str: ...

    @property
    def merged_from(self) -> tuple[str, ...]: ...


def resolve_rules(refs: Iterable[str], active: Iterable[RuleCandidate]) -> tuple[str, ...]:
    """A listed ref names the active entry that is it or absorbed it; other refs drop out.

    Consolidation and merge keep every absorbed ref in the survivor's ``merged_from``,
    so a rule stays selected across them in every project that lists it, without a write.
    """
    owner: dict[str, str] = {}
    for item in active:
        for absorbed in item.merged_from:
            owner.setdefault(absorbed, item.ref)
        owner[item.ref] = item.ref
    return tuple(dict.fromkeys(owner[ref] for ref in refs if ref in owner))


@dataclass(frozen=True, slots=True)
class RulesChange:
    """The complete lists before and after one atomic replacement."""

    before: tuple[str, ...]
    after: tuple[str, ...]


class RuleList:
    """Read or replace a project's owner-only list under its existing scope lock."""

    def __init__(self, root: Path, project: MemoryScope) -> None:
        if project.scope != "project":
            raise MemoryInputRejected("memory_invalid_input", "A rules list needs a project scope.")
        self.path = scope_directory(root, project) / RULES_NAME

    async def read(self, active: Iterable[RuleCandidate] | None = None) -> tuple[str, ...]:
        refs = await asyncio.to_thread(self._read)
        return refs if active is None else resolve_rules(refs, active)

    def _read(self) -> tuple[str, ...]:
        try:
            with secure_open_owner_only_binary(self.path) as handle:
                refs = json.load(handle)
            if not isinstance(refs, list) or len(refs) > MAX_RULES or any(not isinstance(ref, str) for ref in refs):
                raise ValueError("Invalid rules list")
            return tuple(dict.fromkeys(refs))
        except OSError as error:
            # The owner-only opener reports a missing file as SecureFileError(ENOENT).
            if error.errno != errno.ENOENT:
                logger.warning("Memory rules list could not be read; no cross-task rules are offered.")
            return ()
        except ValueError:
            logger.warning("Memory rules list could not be read; no cross-task rules are offered.")
            return ()

    async def replace(self, refs: Sequence[str], active_refs: Collection[str]) -> RulesChange:
        if len(refs) > MAX_RULES:
            raise MemoryInputRejected("memory_invalid_input", f"Select at most {MAX_RULES} cross-task rules.")
        if any(ref not in active_refs for ref in refs):
            raise MemoryInputRejected("memory_invalid_input", "Every selected rule must be a currently active entry.")
        return await asyncio.to_thread(self._replace, tuple(dict.fromkeys(refs)))

    def _replace(self, refs: tuple[str, ...]) -> RulesChange:
        directory = self.path.parent
        directory.mkdir(parents=True, exist_ok=True, mode=0o700)
        with FileLock(directory / ".lock", timeout=LOCK_TIMEOUT_SECONDS):
            before = self._read()
            atomic_write_owner_only_bytes(
                self.path, (json.dumps(refs, ensure_ascii=True) + "\n").encode("utf-8"), create_parents=False
            )
        return RulesChange(before, refs)


def rules_for(store: MemoryStore, project: MemoryScope | None) -> RuleList | None:
    """A project list exists only for a project bound to a file backend."""
    return RuleList(store.root, project) if isinstance(store, FileMemoryStore) and project is not None else None
