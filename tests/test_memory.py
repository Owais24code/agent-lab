import stat
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from threading import Barrier

import pytest
from langchain_core.messages import AIMessage
from langchain_core.tools import tool

from agent_lab.graph import ask, build_graph
from agent_lab.memory import open_memory


def never(call):
    raise AssertionError("no approval expected")


class ScriptedModel:
    """Stands in for Gemini: replays replies and records what it was shown."""

    def __init__(self, *replies):
        self.replies = list(replies)
        self.seen = []

    def invoke(self, messages):
        self.seen.append([(m.type, m.text) for m in messages])
        return self.replies.pop(0)


def test_conversation_continues_after_a_restart(tmp_path):
    path = tmp_path / "data" / "memory.sqlite"
    with open_memory(path) as memory:
        first = ScriptedModel(AIMessage("Hello Sam"))
        ask(build_graph(first, [], memory), "I am Sam", "chat", never)

    # Nothing but the file is shared with this second half.
    second = ScriptedModel(AIMessage("Sam"))
    with open_memory(path) as memory:
        assert ask(build_graph(second, [], memory), "Who am I?", "chat", never) == "Sam"

    assert second.seen == [
        [("human", "I am Sam"), ("ai", "Hello Sam"), ("human", "Who am I?")]
    ]


def test_threads_do_not_see_each_other(tmp_path):
    model = ScriptedModel(AIMessage("ok"), AIMessage("ok"))
    with open_memory(tmp_path / "memory.sqlite") as memory:
        app = build_graph(model, [], memory)
        ask(app, "my secret", "first", never)
        ask(app, "hello", "second", never)
        assert len(app.get_state({"configurable": {"thread_id": "first"}}).values["messages"]) == 2
    assert model.seen[1] == [("human", "hello")]


def test_interrupted_turn_is_finished_before_the_next_message(tmp_path):
    runs = []

    @tool
    def lookup() -> str:
        """Get stopped by the user on the first run."""
        runs.append(1)
        if len(runs) == 1:
            raise KeyboardInterrupt
        return "found"

    call = {"name": "lookup", "args": {}, "id": "1", "type": "tool_call"}
    model = ScriptedModel(
        AIMessage("", tool_calls=[call]), AIMessage("It was found"), AIMessage("Bye")
    )
    path = tmp_path / "memory.sqlite"
    with open_memory(path) as memory, pytest.raises(KeyboardInterrupt):
        ask(build_graph(model, [lookup], memory, {"lookup"}), "look it up", "chat", never)

    with open_memory(path) as memory:
        assert ask(build_graph(model, [lookup], memory, {"lookup"}), "bye", "chat", never) == "Bye"

    assert [kind for kind, _ in model.seen[-1]] == ["human", "ai", "tool", "ai", "human"]


def test_memory_file_is_readable_only_by_its_owner(tmp_path):
    path = tmp_path / "memory.sqlite"
    with open_memory(path):
        assert stat.S_IMODE(path.stat().st_mode) == 0o600


@dataclass
class Unexpected:
    value: int


def test_unknown_objects_in_the_file_are_not_rebuilt(tmp_path):
    with open_memory(tmp_path / "memory.sqlite") as memory:
        stored = memory.serde.dumps_typed(Unexpected(1))
        assert not isinstance(memory.serde.loads_typed(stored), Unexpected)


def test_several_copies_can_start_on_a_new_database_at_once(tmp_path):
    copies = 8

    def start(path, barrier):
        barrier.wait()
        with open_memory(path) as memory:
            memory.get_tuple({"configurable": {"thread_id": "t"}})

    # The clash depends on timing, so try it on many new databases.
    with ThreadPoolExecutor(copies) as pool:
        for attempt in range(20):
            path, barrier = tmp_path / f"{attempt}.sqlite", Barrier(copies)
            for future in [pool.submit(start, path, barrier) for _ in range(copies)]:
                future.result()
