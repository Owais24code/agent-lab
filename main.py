import argparse

from dotenv import load_dotenv
from langchain_core.tools import tool
from langchain_google_genai import ChatGoogleGenerativeAI

from agent_lab.approval import describe_call
from agent_lab.calculator import calculator
from agent_lab.graph import ask, build_graph, resume
from agent_lab.memory import MEMORY_PATH, open_memory
from agent_lab.notes import search_notes, write_note

load_dotenv()

# Tools that only read or compute. Anything missing here needs approval, so
# forgetting to list a new tool is the safe mistake.
SAFE_TOOLS = {"calculator", "word_count", "search_notes"}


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
    thread_id = parser.parse_args().thread

    tools = [calculator, word_count, search_notes, write_note]
    model = ChatGoogleGenerativeAI(model="gemini-3.5-flash-lite").bind_tools(tools)

    with open_memory(MEMORY_PATH) as memory:
        app = build_graph(model, tools, memory, SAFE_TOOLS)
        print(f"Conversation '{thread_id}'. Type 'exit' to quit.")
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
