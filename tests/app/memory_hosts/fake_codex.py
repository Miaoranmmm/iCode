# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.

"""Offline executable exercising the same stdin, JSONL, sandbox arguments and process lifetime as Codex."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path
from uuid import uuid4


def main() -> None:
    root = Path(sys.argv[1])
    argv = sys.argv[2:]
    assert argv[0] == "exec"
    resume = argv[1] == "resume"
    assert argv[argv.index("-m") + 1] in {"gpt-6.1-sol", "gpt-6.2-sol"}
    assert "--ephemeral" not in argv
    assert {
        'default_permissions="memory"',
        'permissions.memory.filesystem={":root"="deny"}',
        "permissions.memory.network.enabled=false",
    } <= set(argv)
    assert {"--ignore-user-config", "--json", "--ignore-rules", 'web_search="disabled"'} <= set(argv)
    assert {"shell_tool", "unified_exec", "apps", "plugins", "hooks", "computer_use"} <= {
        argv[i + 1] for i, arg in enumerate(argv) if arg == "--disable"
    }
    assert list(Path.cwd().iterdir()) == []
    assert Path.home() == root
    assert argv[-1] == "-"
    prompt = sys.stdin.read()
    plan = json.loads((root / "plan.json").read_text(encoding="utf-8"))
    state_file = root / "fake-session.json"
    if resume:
        state = json.loads(state_file.read_text(encoding="utf-8"))
        assert argv[-3:] == ["--", state["id"], "-"]
        assert argv[2:-3] == state["options"]
        index = state["next"]
        results = json.loads(prompt)
        previous = plan[index - 1]
        assert [item["name"] for item in results] == [call["name"] for call in previous]
        assert all(set(item) == {"name", "result"} for item in results)
        if previous == [{"name": "memory_search", "arguments": "{}"}]:
            assert "missing 'query'" in results[0]["result"]
        state["next"] += 1
    else:
        assert "Act as a memory curator." in prompt
        index = 0
        state = {"id": str(uuid4()), "options": argv[1:-1], "next": 1}
    state_file.write_text(json.dumps(state), encoding="utf-8")
    step = plan[index]
    if step in ("hang", "hang_detached"):
        child = subprocess.Popen(
            [sys.executable, "-c", "import time; time.sleep(30)"],
            stdin=subprocess.DEVNULL,
            **({"start_new_session": True} if step == "hang_detached" else {"process_group": 0})
            if sys.platform != "win32"
            else {},
        )
        (root / "pids").write_text(f"{os.getpid()} {child.pid}", encoding="utf-8")
        try:
            time.sleep(30)
        finally:
            child.kill()
            child.wait()
        return
    notice = {
        "type": "item.completed",
        "item": {"id": "notice", "type": "error", "message": "Host configuration notice."},
    }
    events = [
        notice,
        {"type": "thread.started", "thread_id": str(uuid4()) if step == "mismatch" else state["id"]},
        notice,
        notice,
        {"type": "turn.started"},
    ]
    if step == "late_notice":
        events.append(notice)
    if step in ("error_completed", "error_failed"):
        events.append({"type": "error", "message": "PRIVATE ERROR MESSAGE"})
    if step == "unexpected_event":
        events.append({"type": "item.updated", "item": {"type": "reasoning", "text": "PRIVATE EVENT TEXT"}})
    if step == "foreign":
        events.append({"type": "item.completed", "item": {"id": "x", "type": "command_execution"}})
    text = "Done, I saved it" if step == "prose" else json.dumps({"calls": step if isinstance(step, list) else []})
    events.append({"type": "item.completed", "item": {"id": "1", "type": "agent_message", "text": text}})
    if step == "error_failed":
        events.append({"type": "turn.failed"})
    elif step != "truncated":
        usage_file = root / "usage.json"
        usage = (
            json.loads(usage_file.read_text(encoding="utf-8"))[index]
            if usage_file.exists()
            else {"input_tokens": 18 * (index + 1), "output_tokens": 15 * (index + 1)}
        )
        events.append({"type": "turn.completed", "usage": usage})
    for event in events:
        sys.stdout.write(json.dumps(event) + "\n")
        sys.stdout.flush()
    if step in ("exit", "error_failed"):
        raise SystemExit(7)


if __name__ == "__main__":
    main()
