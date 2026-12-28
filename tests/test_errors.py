from langchain_core.messages import AIMessage
from langchain_core.tools import ToolException, tool
from langgraph.graph import END, START, MessagesState, StateGraph
from langgraph.prebuilt import ToolNode

from agent_lab.errors import tool_error_message
from agent_lab.notes import search_notes


@tool
def missing_folder() -> str:
    """Fail in an expected way."""
    raise ToolException("The notes folder does not exist.")


@tool
def buggy() -> str:
    """Fail in an unexpected way."""
    raise RuntimeError("password=hunter2")


def run_tool(name, args):
    # A real graph, because ToolNode's error routing is what we depend on.
    graph = StateGraph(MessagesState)
    node = ToolNode([missing_folder, buggy, search_notes],
                    handle_tool_errors=tool_error_message)
    graph.add_node("tools", node)
    graph.add_edge(START, "tools")
    graph.add_edge("tools", END)
    call = {"name": name, "args": args, "id": "1", "type": "tool_call"}
    result = graph.compile().invoke(
        {"messages": [AIMessage(content="", tool_calls=[call])]}
    )
    return result["messages"][-1]


def test_expected_failure_reaches_the_model():
    message = run_tool("missing_folder", {})
    assert message.status == "error"
    assert message.content == "The notes folder does not exist."


def test_bad_arguments_tell_the_model_what_to_fix():
    message = run_tool("search_notes", {"query": "ok", "max_results": 99})
    assert message.status == "error"
    assert "max_results" in message.content


def test_unexpected_failure_is_logged_but_its_details_stay_private(caplog):
    message = run_tool("buggy", {})
    assert message.status == "error"
    assert "failed unexpectedly" in message.content
    assert "hunter2" not in message.content
    assert "hunter2" in caplog.text
