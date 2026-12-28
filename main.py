import os
from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.tools import tool
from langgraph.graph import StateGraph, MessagesState, START, END
from langgraph.prebuilt import ToolNode, tools_condition

load_dotenv()

@tool
def calculator(expression: str) -> str:
    """Evaluate a simple math expression."""
    return str(eval(expression, {"__builtins__": {}}, {}))

@tool
def word_count(text: str) -> int:
    """Count words in text."""
    return len(text.split())

tools = [calculator, word_count]
llm = ChatGoogleGenerativeAI(model="gemini-3.5-flash-lite").bind_tools(tools)

def planner(state: MessagesState):
    print("→ planner node, messages:", len(state["messages"]))
    return {"messages": [llm.invoke(state["messages"])]}

graph = StateGraph(MessagesState)
graph.add_node("planner", planner)
graph.add_node("tools", ToolNode(tools))
graph.add_edge(START, "planner")
graph.add_conditional_edges("planner", tools_condition)
graph.add_edge("tools", "planner")

app = graph.compile()
result = app.invoke({"messages": [("user", "What is 123 * 456? And how many words in 'agent security gateway rocks'?")]})
print(result["messages"][-1].content)