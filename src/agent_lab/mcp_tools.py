import sys
from collections.abc import AsyncIterator, Collection, Iterator
from contextlib import asynccontextmanager, contextmanager
from datetime import timedelta
from functools import partial
from pathlib import Path

from anyio.from_thread import BlockingPortal, start_blocking_portal
from langchain_core.tools import BaseTool
from langchain_mcp_adapters.tools import load_mcp_tools
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

# A stuck server should become an error, not freeze the chat.
TIMEOUT = timedelta(seconds=30)

_PROJECT = Path(__file__).resolve().parents[2]
GATEWAY_POLICY = _PROJECT / "gateway-policy.json"
GATEWAY_LOG = _PROJECT / "data" / "gateway.log"


def notes_server(role: str, gateway: str | None = None) -> StdioServerParameters:
    command = [sys.executable, "-m", "agent_lab.notes_server", "--role", role]
    if gateway:
        # The gateway starts the server itself and sees every message to it.
        options = ["-policy", str(GATEWAY_POLICY), "-log", str(GATEWAY_LOG)]
        command = [gateway, *options, *command]
    # No env is given, so the server gets basics like PATH but not our API keys.
    return StdioServerParameters(command=command[0], args=command[1:])


@asynccontextmanager
async def _connect(server: StdioServerParameters) -> AsyncIterator[ClientSession]:
    async with (
        stdio_client(server) as (reader, writer),
        ClientSession(reader, writer, read_timeout_seconds=TIMEOUT) as session,
    ):
        await session.initialize()
        yield session


def _callable_from_sync(tool: BaseTool, portal: BlockingPortal) -> BaseTool:
    def call(**arguments):
        return portal.call(partial(tool.coroutine, **arguments))

    return tool.model_copy(update={"func": call})


@contextmanager
def open_mcp_tools(
    server: StdioServerParameters, names: Collection[str]
) -> Iterator[list[BaseTool]]:
    """Start an MCP server and yield only the named tools from it."""
    # MCP is async and the rest of the agent is not. The portal runs the
    # connection on one background thread and lets normal code call into it.
    failure = None
    with start_blocking_portal() as portal:
        with portal.wrap_async_context_manager(_connect(server)) as session:
            try:
                offered = {tool.name: tool for tool in portal.call(load_mcp_tools, session)}
                # A server decides what it offers; we decide what we accept.
                if missing := set(names) - offered.keys():
                    raise RuntimeError(f"The MCP server does not offer: {sorted(missing)}")
                yield [_callable_from_sync(offered[name], portal) for name in sorted(names)]
            except BaseException as error:
                # The async layer would wrap this in an exception group and hide
                # the real error, so close the connection first and raise it after.
                failure = error
    if failure:
        raise failure
