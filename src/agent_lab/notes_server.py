"""MCP server for the notes tools. The agent starts it as a separate process."""

import argparse

import anyio
from langchain_core.tools import ToolException
from mcp.server.lowlevel import Server
from mcp.server.stdio import stdio_server
from mcp.types import TextContent, Tool
from pydantic import ValidationError

from agent_lab.errors import tool_error_message
from agent_lab.notes import search_notes, write_note
from agent_lab.roles import ROLES


def tools_for(role: str) -> dict:
    return {t.name: t for t in (search_notes, write_note) if t.name in ROLES[role]}


def run_tool(role: str, name: str, arguments: dict) -> str:
    # Hiding a tool from the list does not stop a client from calling it by name.
    tool = tools_for(role).get(name)
    if tool is None:
        raise ToolException(f"The tool {name} is not available.")

    try:
        tool.args_schema.model_validate(arguments)
    except ValidationError as error:
        problems = [
            f"{'.'.join(map(str, item['loc']))}: {item['msg']}" for item in error.errors()
        ]
        raise ToolException("Invalid arguments. " + "; ".join(problems)) from error

    try:
        return tool.invoke(arguments)
    except Exception as error:
        # MCP sends the text of any error to the client, so clean it here.
        raise ToolException(tool_error_message(error)) from error


def create_server(role: str) -> Server:
    # The low-level server is used because the high-level one adds the raw text
    # of unexpected errors to its replies.
    server = Server("notes")

    @server.list_tools()
    async def list_tools() -> list[Tool]:
        tools = []
        for tool in tools_for(role).values():
            schema = tool.args_schema.model_json_schema()
            # Gemini warns about this field on every call. Leaving it out is safe
            # because run_tool still rejects unknown arguments.
            schema.pop("additionalProperties", None)
            tools.append(
                Tool(name=tool.name, description=tool.description, inputSchema=schema)
            )
        return tools

    # Our Pydantic models already check arguments, with clearer messages.
    @server.call_tool(validate_input=False)
    async def call_tool(name: str, arguments: dict) -> list[TextContent]:
        return [TextContent(type="text", text=run_tool(role, name, arguments))]

    return server


async def serve(role: str) -> None:
    server = create_server(role)
    # Messages travel over stdin and stdout, so nothing here may use print().
    async with stdio_server() as (reader, writer):
        await server.run(reader, writer, server.create_initialization_options())


def main() -> None:
    parser = argparse.ArgumentParser(description="Serve the notes tools over MCP.")
    parser.add_argument("--role", choices=ROLES, default="reader")
    anyio.run(serve, parser.parse_args().role)


if __name__ == "__main__":
    main()
