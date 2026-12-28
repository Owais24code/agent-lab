import pytest
from langchain_core.messages import AIMessage
from langchain_core.tools import tool
from langgraph.types import Command

from agent_lab.approval import describe_call
from agent_lab.graph import ask, build_graph, resume
from agent_lab.memory import open_memory


class ScriptedModel:
    def __init__(self, *replies):
        self.replies = list(replies)
        self.seen = []

    def invoke(self, messages):
        self.seen.append(list(messages))
        return self.replies.pop(0)


def call(name, item, call_id):
    return {"name": name, "args": {"item": item}, "id": call_id, "type": "tool_call"}


def request(*calls):
    return AIMessage("", tool_calls=list(calls))


@pytest.fixture
def ran():
    return []


@pytest.fixture
def tools(ran):
    @tool
    def delete(item: str) -> str:
        """Dangerous."""
        ran.append(("delete", item))
        return f"deleted {item}"

    @tool
    def look(item: str) -> str:
        """Harmless."""
        ran.append(("look", item))
        return f"saw {item}"

    return [delete, look]


@pytest.fixture
def path(tmp_path):
    return tmp_path / "memory.sqlite"


def build(model, tools, memory):
    return build_graph(model, tools, memory, {"look"})


def test_dangerous_tool_waits_for_approval_then_runs_once(path, tools, ran):
    model = ScriptedModel(request(call("delete", "a", "1")), AIMessage("done"))
    asked = []

    def approve(pending):
        assert ran == []
        asked.append((pending["name"], pending["args"]))
        return True

    with open_memory(path) as memory:
        assert ask(build(model, tools, memory), "go", "t", approve) == "done"
    assert asked == [("delete", {"item": "a"})]
    assert ran == [("delete", "a")]


# Only a real True may approve, so a sloppy callback fails closed.
@pytest.mark.parametrize("answer", [False, None, "yes", 1])
def test_anything_but_true_blocks_the_tool_and_informs_the_model(path, tools, ran, answer):
    model = ScriptedModel(request(call("delete", "a", "1")), AIMessage("ok"))
    with open_memory(path) as memory:
        ask(build(model, tools, memory), "go", "t", lambda pending: answer)
    assert ran == []
    assert "declined" in model.seen[-1][-1].text


def test_safe_tool_runs_without_asking(path, tools, ran):
    model = ScriptedModel(request(call("look", "a", "1")), AIMessage("ok"))
    with open_memory(path) as memory:
        ask(build(model, tools, memory), "go", "t", lambda pending: pytest.fail("asked"))
    assert ran == [("look", "a")]


def test_tools_need_approval_unless_marked_safe(path, tools, ran):
    model = ScriptedModel(request(call("look", "a", "1")), AIMessage("ok"))
    with open_memory(path) as memory:
        app = build_graph(model, tools, memory)
        ask(app, "go", "t", lambda pending: False)
    assert ran == []


def test_each_call_in_a_batch_gets_its_own_decision(path, tools, ran):
    # The shared id checks that approving one call cannot approve another.
    model = ScriptedModel(
        request(call("look", "s", "1"), call("delete", "yes", "2"), call("delete", "no", "2")),
        AIMessage("ok"),
    )
    with open_memory(path) as memory:
        ask(build(model, tools, memory), "go", "t",
            lambda pending: pending["args"]["item"] == "yes")
    assert sorted(ran) == [("delete", "yes"), ("look", "s")]
    assert len([m for m in model.seen[-1] if m.type == "tool"]) == 3


def test_malformed_decision_runs_nothing(path, tools, ran):
    model = ScriptedModel(request(call("delete", "a", "1")), AIMessage("ok"))
    config = {"configurable": {"thread_id": "t"}}
    with open_memory(path) as memory:
        app = build(model, tools, memory)
        app.invoke({"messages": [("user", "go")]}, config)
        app.invoke(Command(resume=True), config)
    assert ran == []


def stop(pending):
    raise KeyboardInterrupt


@pytest.mark.parametrize("answer, expected", [(True, [("delete", "a")]), (False, [])])
def test_pending_approval_survives_a_restart(path, tools, ran, answer, expected):
    model = ScriptedModel(request(call("delete", "a", "1")), AIMessage("finished"))
    with open_memory(path) as memory, pytest.raises(KeyboardInterrupt):
        ask(build(model, tools, memory), "go", "t", stop)
    assert ran == []

    with open_memory(path) as memory:
        app = build(model, tools, memory)
        assert resume(app, "t", lambda pending: answer) == "finished"
        assert resume(app, "t", stop) is None
    assert ran == expected


def test_new_message_does_not_skip_a_pending_approval(path, tools, ran):
    model = ScriptedModel(
        request(call("delete", "a", "1")), AIMessage("not deleted"), AIMessage("hi")
    )
    with open_memory(path) as memory:
        app = build(model, tools, memory)
        with pytest.raises(KeyboardInterrupt):
            ask(app, "go", "t", stop)
        assert ask(app, "hello", "t", lambda pending: False) == "hi"
    assert ran == []


def test_description_shows_every_argument():
    text = describe_call(call("delete", "one\ntwo", "1"))
    assert text == "delete\n  item:\n    | one\n    | two"


def test_description_exposes_hidden_characters():
    # Escape codes could erase or reorder what the user believes they approve.
    text = describe_call(call("delete", "a\x1b[2K\rb\u202ec", "1"))
    assert text.splitlines()[-1] == r"    | a\x1b[2K\rb\u202ec"


def test_pending_approval_cannot_be_granted_after_losing_the_tool(path, tools, ran):
    # An operator leaves a write waiting, then the thread is reopened as a reader.
    delete, look = tools
    model = ScriptedModel(request(call("delete", "a", "1")), AIMessage("cannot"))
    with open_memory(path) as memory:
        with pytest.raises(KeyboardInterrupt):
            ask(build(model, tools, memory), "go", "t", stop)
        reader = build(model, [look], memory)
        assert resume(reader, "t", lambda pending: pytest.fail("asked")) == "cannot"
    assert ran == []
    assert "not available" in model.seen[-1][-1].text


def test_approved_call_does_not_run_after_losing_the_tool(path, tools, ran):
    # Here the program stops after the approval but before the tool finishes.
    @tool
    def delete(item: str) -> str:
        """Dangerous."""
        raise KeyboardInterrupt

    model = ScriptedModel(request(call("delete", "a", "1")), AIMessage("cannot"))
    with open_memory(path) as memory:
        with pytest.raises(KeyboardInterrupt):
            ask(build(model, [delete], memory), "go", "t", lambda pending: True)
        reader = build(model, [tools[1]], memory)
        assert resume(reader, "t", lambda pending: pytest.fail("asked")) == "cannot"
    assert ran == []
    assert model.seen[-1][-1].status == "error"
