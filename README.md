# agent-lab

A LangGraph agent built one capability at a time, with a focus on agent security.

## How it works

The planner asks the model what to do. If the model requests a tool, the graph
runs it and returns the result to the planner. This repeats until the model
answers.

## Capabilities

- **Planner/tools loop** with conditional routing.
- **`search_notes`** finds lines in `notes/*.md` and cites the file and line.
  Arguments are validated with Pydantic, queries are literal text, and symlinks
  that lead outside the notes folder are ignored.
- **Tool error recovery** returns failures to the model as messages. Details of
  unexpected errors stay in the local log.
- **`calculator`** evaluates arithmetic from a syntax tree with an allowlist of
  operators. It never runs the expression as code, and it limits number size.
- **`word_count`** as a simple example tool.

## Run

```sh
uv sync
cp .env.example .env   # add GOOGLE_API_KEY
uv run main.py
```

## Test

```sh
uv run pytest
```
