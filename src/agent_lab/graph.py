from collections.abc import Callable, Collection

from langchain_core.messages import ToolCall
from langgraph.graph import END, START, MessagesState, StateGraph
from langgraph.prebuilt import ToolNode, tools_condition
from langgraph.types import Command

from agent_lab.approval import approval_node
from agent_lab.errors import tool_error_message

Approve = Callable[[ToolCall], bool]


def build_graph(model, tools, checkpointer, safe_tools: Collection[str] = frozenset()):
    """Build the agent. Tools not listed in safe_tools need the user's approval."""

    def planner(state: MessagesState):
        print("→ planner node, messages:", len(state["messages"]))
        return {"messages": [model.invoke(state["messages"])]}

    graph = StateGraph(MessagesState)
    graph.add_node("planner", planner)
    graph.add_node(
        "approval",
        approval_node(safe_tools, {tool.name for tool in tools}),
        destinations=("tools", "planner"),
    )
    graph.add_node("tools", ToolNode(tools, handle_tool_errors=tool_error_message))
    graph.add_edge(START, "planner")
    # The only way to the tools node is through approval.
    graph.add_conditional_edges("planner", tools_condition, {"tools": "approval", END: END})
    graph.add_edge("tools", "planner")
    return graph.compile(checkpointer=checkpointer)


def _config(thread_id: str) -> dict:
    return {"configurable": {"thread_id": thread_id}}


def _run(app, graph_input, thread_id: str, approve: Approve) -> str:
    result = app.invoke(graph_input, _config(thread_id))
    # The model may ask for another dangerous tool after seeing the first result.
    while pauses := result.get("__interrupt__"):
        decisions = [approve(call) for call in pauses[0].value]
        result = app.invoke(Command(resume=decisions), _config(thread_id))
    return result["messages"][-1].text


def resume(app, thread_id: str, approve: Approve) -> str | None:
    """Finish a turn that was stopped midway. Return its answer, if there was one."""
    if not app.get_state(_config(thread_id)).next:
        return None
    # None continues from the saved step. If that step was waiting for approval,
    # it pauses again, so stopping the program never counts as a yes.
    return _run(app, None, thread_id, approve)


def ask(app, text: str, thread_id: str, approve: Approve) -> str:
    # A history that ends in an unanswered tool request can be rejected by the
    # model provider, so finish that turn before adding a message.
    resume(app, thread_id, approve)
    return _run(app, {"messages": [("user", text)]}, thread_id, approve)
