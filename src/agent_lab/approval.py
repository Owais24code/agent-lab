from collections.abc import Collection

from langchain_core.messages import ToolCall, ToolMessage
from langgraph.graph import MessagesState
from langgraph.types import Command, Send, interrupt

DECLINED = "The user declined this action. Do not retry it unless they ask again."


UNAVAILABLE = "This tool is not available in the current role."


def approval_node(safe_tools: Collection[str], available: Collection[str]):
    """Build a node that lets a tool call through only if it is safe or approved."""

    def approval(state: MessagesState) -> Command:
        calls = state["messages"][-1].tool_calls
        # A saved conversation can hold a request made under a stronger role.
        # Do not offer the user a choice that this role does not have.
        pending = [
            call
            for call in calls
            if call["name"] in available and call["name"] not in safe_tools
        ]

        # LangGraph reruns this node from the top after a pause. Collecting every
        # decision here, before any tool starts, keeps tools from running twice.
        decisions = interrupt(pending) if pending else []
        if not isinstance(decisions, list) or len(decisions) != len(pending):
            decisions = [False] * len(pending)

        # Match decisions by position: ids come from the model, so two calls
        # could share one and be approved together.
        remaining = iter(decisions)
        allowed, declined = [], []
        for call in calls:
            if call["name"] not in available:
                declined.append(
                    ToolMessage(
                        UNAVAILABLE,
                        tool_call_id=call["id"],
                        name=call["name"],
                        status="error",
                    )
                )
            elif call["name"] in safe_tools or next(remaining) is True:
                allowed.append(call)
            else:
                # Every request needs a reply, or the provider rejects the history.
                declined.append(
                    ToolMessage(DECLINED, tool_call_id=call["id"], name=call["name"])
                )

        return Command(
            update={"messages": declined},
            goto=Send("tools", allowed) if allowed else "planner",
        )

    return approval


def _visible(text: str) -> str:
    return "".join(
        char if char.isprintable() else char.encode("unicode_escape").decode()
        for char in text
    )


def describe_call(call: ToolCall) -> str:
    """Show exactly what a tool call would do, including hidden characters."""
    # Terminal codes in the arguments could otherwise hide or rewrite part of
    # what the user is approving. The margin stops text posing as our own prompt.
    lines = [_visible(call["name"])]
    for name, value in call["args"].items():
        lines.append(f"  {_visible(name)}:")
        lines += [f"    | {_visible(line)}" for line in str(value).split("\n")]
    return "\n".join(lines)
