import argparse

from dotenv import load_dotenv
from langchain_core.tools import tool
from langchain_google_genai import ChatGoogleGenerativeAI

from agent_lab.calculator import calculator
from agent_lab.graph import ask, build_graph
from agent_lab.memory import MEMORY_PATH, open_memory
from agent_lab.notes import search_notes

load_dotenv()


@tool
def word_count(text: str) -> int:
    """Count words in text."""
    return len(text.split())


def main() -> None:
    parser = argparse.ArgumentParser(description="Chat with the agent.")
    parser.add_argument("--thread", default="default", help="conversation to continue")
    thread_id = parser.parse_args().thread

    tools = [calculator, word_count, search_notes]
    model = ChatGoogleGenerativeAI(model="gemini-3.5-flash-lite").bind_tools(tools)

    with open_memory(MEMORY_PATH) as memory:
        app = build_graph(model, tools, memory)
        print(f"Conversation '{thread_id}'. Type 'exit' to quit.")
        while True:
            try:
                text = input("You: ").strip()
            except (EOFError, KeyboardInterrupt):
                print()
                break
            if text.lower() == "exit":
                break
            if text:
                print("Agent:", ask(app, text, thread_id))


if __name__ == "__main__":
    main()
