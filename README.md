# agent-lab

A LangGraph agent built one capability at a time, with a focus on agent security.

## How it works

The planner asks the model what to do. If the model requests a tool, the graph
checks whether it needs your approval, runs it and returns the result to the
planner. This repeats until the model answers.

## Capabilities

- **Planner/tools loop** with conditional routing.
- **`search_notes`** finds lines in `notes/*.md` and cites the file and line.
  Arguments are validated with Pydantic, queries are literal text, and symlinks
  that lead outside the notes folder are ignored.
- **Roles** limit which tools exist for a session. A `reader` (the default) can
  search and calculate. An `operator` can also write notes. You choose the role
  at startup; it limits the agent, and is not a login for people.
- **MCP tools**: the notes tools run in a separate local server process. The
  server enforces the role too and does not receive the API keys. The agent
  accepts only the tools it asked for by name.
- **Human approval** pauses the graph before any tool not marked as safe and
  shows the exact arguments. Only an explicit yes runs it. A pending approval
  survives a restart.
- **`write_note`** creates a new file in `notes/` after approval. It never
  overwrites a note.
- **Tool error recovery** returns failures to the model as messages. Details of
  unexpected errors stay in the local log.
- **Conversation memory** is saved to `data/memory.sqlite` after each step and
  survives restarts. Each thread is a separate conversation. An interrupted turn
  is finished before the next message. The file is unencrypted, readable only by
  its owner and ignored by git.
- **`calculator`** evaluates arithmetic from a syntax tree with an allowlist of
  operators. It never runs the expression as code, and it limits number size.
- **`word_count`** as a simple example tool.

## Run

```sh
uv sync
cp .env.example .env   # add GOOGLE_API_KEY
uv run main.py                  # continue the default conversation
uv run main.py --thread work    # use a separate conversation
uv run main.py --role operator  # also allow writing notes, with approval
```

Type `exit` to quit. Delete the `data` folder to erase all conversations.

## Test

```sh
uv run pytest
```
