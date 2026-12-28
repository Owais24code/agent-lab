import os
from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.tools import tool
from langgraph.graph import StateGraph, MessagesState, START, END
from langgraph.prebuilt import ToolNode, tools_condition

from agent_lab.errors import tool_error_message
from agent_lab.notes import search_notes

load_dotenv()

@tool
def calculator(expression: str) -> str:
    """Evaluate a simple math expression."""
    return str(eval(expression, {"__builtins__": {}}, {}))

@tool
def word_count(text: str) -> int:
    """Count words in text."""
    return len(text.split())

tools = [calculator, word_count, search_notes]
llm = ChatGoogleGenerativeAI(model="gemini-3.5-flash-lite").bind_tools(tools)

def planner(state: MessagesState):
    print("→ planner node, messages:", len(state["messages"]))
    return {"messages": [llm.invoke(state["messages"])]}

graph = StateGraph(MessagesState)
graph.add_node("planner", planner)
graph.add_node("tools", ToolNode(tools, handle_tool_errors=tool_error_message))
graph.add_edge(START, "planner")
graph.add_conditional_edges("planner", tools_condition)
graph.add_edge("tools", "planner")

app = graph.compile()
result = app.invoke({"messages": [("user", "What do my notes say about human approval? Cite the file.")]})
print(result["messages"][-1].text)