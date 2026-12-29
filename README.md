# agent-lab

A LangGraph agent built one capability at a time, with a focus on agent
security: what an agent may do, who decides, and where that is enforced.

The model only ever *asks* for actions. Ordinary code decides whether they run.

## Architecture

```mermaid
flowchart LR
    user(["You"]) -->|message| planner["Planner (Gemini)"]
    planner -->|answer| user
    planner -->|tool request| approval{"Approval gate"}
    approval -->|declined or not in role| planner
    approval -->|safe or approved| tools["Tools node"]
    tools -->|result or error| planner
    approval <-.->|"y / N"| user
    tools --> local["calculator, word_count"]
    tools -->|MCP over stdio| server["Notes server (separate process)"]
    server --> notes[("notes/*.md")]
    planner -.->|state saved after each step| memory[("data/memory.sqlite")]
```

Every tool request passes through the approval gate. There is no other route to
the tools.

## Demo

A reader has no tool for writing, so it cannot save a note:

```text
$ uv run agent-lab
You: Save a note named sandbox-idea saying: Run each tool in its own sandbox.
Agent: It looks like you don't have a direct tool to create notes, but you can
manage or search them. [...]
```

An operator can, after you approve the exact content:

```text
$ uv run agent-lab --role operator
You: Save a note named sandbox-idea saying: Run each tool in its own sandbox.

The agent wants to run:
write_note
  name:
    | sandbox-idea
  content:
    | Run each tool in its own sandbox.
Allow this? [y/N] y
Agent: I have successfully saved the note `sandbox-idea` [...]
You: What do my notes say about sandboxes? Cite the file.
Agent: Your notes say: "Run each tool in its own sandbox." (Cited from
`sandbox-idea.md`).
```

Transcripts are from real runs, shortened, without the progress lines.

## Run

You need [uv](https://docs.astral.sh/uv/) and a Gemini API key.

```sh
uv sync
cp .env.example .env              # add GOOGLE_API_KEY
uv run agent-lab                  # continue the default conversation as a reader
uv run agent-lab --role operator  # also allow writing notes, with approval
uv run agent-lab --thread work    # use a separate conversation
```

Type `exit` to quit. Delete the `data` folder to erase all conversations and the
gateway log.

### Behind the gateway

[agent-gateway](https://github.com/Owais24code/agent-gateway) is a separate
program that checks and logs every call to the notes server. Build it next to
this repo, then:

```sh
uv run agent-lab --role operator --gateway ../agent-gateway/bin/gateway
../agent-gateway/bin/gateway -verify data/gateway.log
```

`gateway-policy.json` lets searches through and asks before writing a note, in a
macOS dialog. You are then asked twice for each write: here in the chat, and by
the gateway, which does not rely on this program being right. Answer the dialog
within 25 seconds, or the call is refused. The calculator and word count run
inside the agent, so the gateway does not see them.

## Capabilities

| Capability | What it does | Code |
|---|---|---|
| Planner/tools loop | Lets the model use tools until it can answer | `graph.py` |
| Roles | `reader` (default) searches and calculates; `operator` also writes notes | `roles.py` |
| Human approval | Pauses before any tool not marked safe; survives a restart | `approval.py` |
| Memory | Saves each conversation and finishes interrupted turns | `memory.py` |
| Gateway (optional) | Checks and logs notes calls in a separate program | `mcp_tools.py`, `gateway-policy.json` |
| MCP notes server | Runs `search_notes` and `write_note` in a separate process | `notes_server.py`, `mcp_tools.py` |
| Error recovery | Returns tool failures to the model so it can adjust | `errors.py` |
| Calculator | Evaluates arithmetic without running it as code | `calculator.py` |

## Security

| Risk | Protection |
|---|---|
| The model is tricked into a harmful action | Tools not marked safe need an explicit yes. Unlisted tools ask by default. |
| Text hides what is being approved | Every argument is shown in full, with hidden characters made visible. |
| A role gains extra tools | The model never sees them, and the gate and the MCP server both refuse them. |
| A request outlives the role that made it | The gate checks the current role again when a conversation is reopened. |
| Malicious tool arguments | Pydantic rejects unknown or invalid ones. Note names cannot contain a path. |
| Files outside `notes/` are read or replaced | Outside symlinks are skipped, and writing never overwrites. |
| Model text is run as code | The calculator accepts only numbers and basic operators, with a size limit. |
| Errors leak secrets | Details of unexpected errors go to the terminal, not to the model. |
| An MCP server misrepresents its tools | Tools are accepted by name, and its claims about safety are ignored. |

### What it does not protect against

- **Roles are not a login.** Anyone who can run the program can choose
  `operator` or open any conversation.
- **Prompt injection is limited, not solved.** Text in a note can still
  influence the model's answers. The gate limits what it can *do*.
- **The notes server is not a sandbox.** It is not given the API keys, but it
  runs as your user and could read your files.
- **Conversations are not encrypted.** The file is readable only by your user
  and ignored by git.
- **Data leaves your machine.** Messages and tool results are sent to Gemini.

## Test

```sh
uv run pytest
```

The tests use a scripted model, so they need no API key.
