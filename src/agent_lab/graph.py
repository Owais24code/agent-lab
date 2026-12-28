from langgraph.graph import START, MessagesState, StateGraph
from langgraph.prebuilt import ToolNode, tools_condition

from agent_lab.errors import tool_error_message


def build_graph(model, tools, checkpointer):
    def planner(state: MessagesState):
        print("→ planner node, messages:", len(state["messages"]))
        return {"messages": [model.invoke(state["messages"])]}

    graph = StateGraph(MessagesState)
    graph.add_node("planner", planner)
    graph.add_node("tools", ToolNode(tools, handle_tool_errors=tool_error_message))
    graph.add_edge(START, "planner")
    graph.add_conditional_edges("planner", tools_condition)
    graph.add_edge("tools", "planner")
    return graph.compile(checkpointer=checkpointer)


def ask(app, text: str, thread_id: str) -> str:
    config = {"configurable": {"thread_id": thread_id}}

    # If the last run was stopped midway, the history may end with a tool request
    # that has no result, which model providers can reject. Passing None
    # continues from the saved step instead of starting a new turn.
    if app.get_state(config).next:
        app.invoke(None, config)

    result = app.invoke({"messages": [("user", text)]}, config)
    return result["messages"][-1].text
