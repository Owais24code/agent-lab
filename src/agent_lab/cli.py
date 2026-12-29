import argparse
import shutil

from dotenv import load_dotenv
from langchain_core.tools import tool
from langchain_google_genai import ChatGoogleGenerativeAI

from agent_lab.approval import describe_call
from agent_lab.calculator import calculator
from agent_lab.graph import ask, build_graph, resume
from agent_lab.mcp_tools import GATEWAY_LOG, notes_server, open_mcp_tools
from agent_lab.memory import MEMORY_PATH, open_memory
from agent_lab.roles import ROLES, SAFE_TOOLS

load_dotenv()


@tool
def word_count(text: str) -> int:
    """Count words in text."""
    return len(text.split())


def approve(call) -> bool:
    print(f"\nThe agent wants to run:\n{describe_call(call)}")
    return input("Allow this? [y/N] ").strip().lower() in {"y", "yes"}


def main() -> None:
    parser = argparse.ArgumentParser(description="Chat with the agent.")
    parser.add_argument("--thread", default="default", help="conversation to continue")
    parser.add_argument(
        "--role", choices=ROLES, default="reader", help="which tools the agent gets"
    )
    parser.add_argument(
        "--gateway", metavar="PATH", help="run the notes server behind this agent-gateway program"
    )
    options = parser.parse_args()
    if options.gateway:
        # Falling back to a direct connection would drop the protection unnoticed.
        if not shutil.which(options.gateway):
            parser.error(f"no gateway program at {options.gateway}")
        GATEWAY_LOG.parent.mkdir(parents=True, exist_ok=True)
    thread_id = options.thread

    local = {tool.name: tool for tool in (calculator, word_count)}
    allowed = ROLES[options.role]
    server = notes_server(options.role, options.gateway)

    with (
        open_mcp_tools(server, allowed - local.keys()) as remote,
        open_memory(MEMORY_PATH) as memory,
    ):
        # The model is only told about tools its role may use.
        tools = [tool for name, tool in local.items() if name in allowed] + remote
        model = ChatGoogleGenerativeAI(model="gemini-3.5-flash-lite").bind_tools(tools)
        app = build_graph(model, tools, memory, SAFE_TOOLS)
        print(f"Conversation '{thread_id}' as {options.role}. Type 'exit' to quit.")
        try:
            if answer := resume(app, thread_id, approve):
                print("Agent:", answer)
            while (text := input("You: ").strip()).lower() != "exit":
                if text:
                    print("Agent:", ask(app, text, thread_id, approve))
        except (EOFError, KeyboardInterrupt):
            # Progress is saved, and an unanswered approval is asked again next time.
            print("\nStopped.")


if __name__ == "__main__":
    main()
