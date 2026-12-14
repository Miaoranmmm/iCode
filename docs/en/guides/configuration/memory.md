# Configure memory

This guide explains how to configure memory for the main agent.

## Prepare memory content

**Memory is added to the system prompt when the main agent loads.** iCode reads the memory files configured for the current main agent and provides their content to the agent as reference material. Memory content uses part of the model's context window and is sent to the model service with requests. Avoid including sensitive information such as secret keys or access tokens in memory.

**Sub-agents do not load memory.** Sub-agents neither inherit the main agent's loaded memory nor load memory from their own agent profiles. Agent nodes in [workflows](../running/workflows.md), however, load the memory configured in their agent profiles.

**Memory is suited to stable, reusable information.** iCode only loads memory files with the `.md` or `.txt` extension. Memory should contain information that can be reused across tasks, such as project conventions, background material, and frequently needed information. Keep it brief, clear, and up to date; instructions for a temporary task are better included directly in the current request.

**The default agents already use AGENTS.md as memory.** The main agents included with iCode, such as Code Agent, load `AGENTS.md` from the working directory. To add general project instructions, start by maintaining this file. If it is not needed, remove its entry from the "Memory" tab.

## Add a memory file

1. Enter `/agents memory` in the input field to open the current agent's "Memory" tab. To configure another main agent, select it from the list on the left.
2. Click "+ Add File" in the "Files" section.
3. Enter a path, or use "Browse" to select a `.md` or `.txt` file. With "Workspace relative" selected, enter a relative path, such as `AGENTS.md` or `docs/context.md`; otherwise, enter an absolute path.

    > **Note:** Relative paths are resolved against the current working directory when memory loads, rather than the directory where the agent profile was created. This lets the same agent load each project's own `AGENTS.md`. Relative paths must stay inside the working directory; use an absolute path for files outside it.
4. Click "Save", then close the agent configuration window.

## Add a memory folder

To load a set of reference files, click "+ Add Folder" in the "Folders" section. With "Workspace relative" selected, enter a relative path; otherwise, enter an absolute path. When finished, click "Save", then close the agent configuration window.

iCode first loads the `.md` and `.txt` files directly in the folder, then scans subfolders one level at a time. For each configured folder, it scans at most two levels of subfolders and loads at most 100 files. If an important file may fall outside these limits, add it separately in the "Files" section.

## Load and reload memory

If the same file is both added individually and discovered in a folder, it is loaded only once. The combined content from all memory sources is limited to 35,000 tokens. Individually added files load first, then folders. Once a file would exceed the limit, that file and all remaining files are skipped, and iCode displays a warning.

After switching working directories or changing the current agent profile, iCode reloads memory using the new paths.

After editing a memory file on disk, run `/reload` while the session is idle. The next request includes the updated text. With OpenAI Responses service storage, a change to memory can end the previous service continuation. iCode reports this and continues from local conversation history.

## Verify that memory is loaded

Enter `/runtime` in the input field, or click the file count at the right end of the status bar above the input field, to open "Runtime Details". Switch to the "Files" tab. This page lists the files actually loaded, grouped by their configured source. If the expected files appear in the list, memory has loaded.

If an expected file is missing, check the following:

* Does the path exist, and does the file have the `.md` or `.txt` extension?
* For a relative path, is the file in the current working directory?
* Does the entry type match the actual path? A file entry must point to a file, and a folder entry to a folder.
* Is there a warning that the content exceeds 35,000 tokens or that some files were skipped?
* Did you click "Save" after changing the configuration?

## Dynamic memory in the iCode TUI

Auto-memory v2 is available in iCode TUI root sessions. In your personal `settings.yaml`, set `memory.enabled` to `true`. It defaults to `false`.

```yaml
memory:
  enabled: true
```

`memory.maintain_enabled` (default `true`, requires `memory.enabled`) controls background extraction from finished TUI root sessions. Background maintenance reads only completed sessions registered while enabled, using the bound session model. Say “remember …” or “forget this …” in a session. Deletions require your approval in the TUI. The agent reads project and authorized global memories. Static project `AGENTS.md` rules load as usual.

## Antigravity memory tools

Antigravity's memory tools verify quoted user messages before saving. Changing an entry's title, rule or conditions requires a quote visible in the current conversation that the entry has not already used; changing only its pin can keep the existing evidence. Permanent deletion requires the user's quoted deletion request unless the host has already obtained approval through its user interface.

A shorter excerpt of an existing quote from the same message does not count as new evidence. Before sending a background extraction batch, iCode checks each conversation's authorization, transcript and model route. If you change the background model's destination, start a new Antigravity session to authorize that destination for future messages.

Antigravity stores entries in `~/.chrys/memory-v2` on macOS and Linux. Background review advances through the library in batches. It can merge entries with the same rule and conditions, or retire a rule whose full text and conditions appear in a static instruction file. It backs up affected entries for 30 days.

To withdraw background extraction for a conversation, remove `--auto-extract-profile` before its next session start, or run `uv run python -m chrys.app.memory_hosts.maintain --revoke-session <conversation_id>`. For an isolated library, also pass `--memory-dir <path>`. This stops future extraction from that conversation and keeps existing entries.

Background maintenance reads each instruction file up to 64 KiB. A project's single-line `GEMINI.md` reference must point to a relative file inside that project and cannot use symbolic links. Migration builds and verifies a private staging library before publishing the target directory; identity conflicts within a scope stop publication. An incomplete migration leaves the target unpublished and saves its diagnostic manifest in the backup directory.

A missing `extraction.json` allows migration without an old extraction baseline. If the file exists but cannot be read or parsed, migration remains incomplete, leaves the target unpublished and exits with a nonzero status.

## Codex memory tools

Codex can use `memory_search`, `memory_read`, and `memory_save` against the same `memory-v2` library as Antigravity. Configure the `chrys-memory` MCP server with `python -m chrys.app.memory_hosts.mcp_server --host codex --mode read-write` using the environment where iCode is installed.

Configure two Codex hooks with the command `python -m chrys.app.memory_hosts.codex` in that same environment.

- `SessionStart` with the matcher `^(startup|clear|fork)$` adds the current workspace and global memory catalog to the first request of each new chat. Use `"additionalContextLimit": 0` on the handler so Codex keeps the complete catalog within iCode's own budget. The catalog follows the same pinned-entry rules as Antigravity.
- `PreToolUse` with the matcher `^mcp__chrys[-_]memory__memory_(search|read|save)$` connects the memory tools to the current chat. When asking Codex to save a memory, give the rule in the same message. Codex verifies the quote against your current turn and defaults to the current workspace.

Review and trust both hooks in Codex, then start a new chat.
