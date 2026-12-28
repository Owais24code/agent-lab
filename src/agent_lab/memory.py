import sqlite3
import time
from collections.abc import Iterator
from contextlib import closing, contextmanager
from pathlib import Path

from langgraph.checkpoint.serde.jsonplus import JsonPlusSerializer
from langgraph.checkpoint.sqlite import SqliteSaver

MEMORY_PATH = Path(__file__).resolve().parents[2] / "data" / "memory.sqlite"

SETUP_TIMEOUT = 5  # seconds


def _set_up(saver: SqliteSaver) -> None:
    # SQLite normally waits for a lock, but switching a new file to WAL mode can
    # fail at once if another copy of the agent is doing the same. Setup is safe
    # to repeat, so keep trying for a moment.
    deadline = time.monotonic() + SETUP_TIMEOUT
    while True:
        try:
            return saver.setup()
        except sqlite3.OperationalError as error:
            if "locked" not in str(error) or time.monotonic() > deadline:
                raise
            time.sleep(0.05)


@contextmanager
def open_memory(path: Path) -> Iterator[SqliteSaver]:
    path.parent.mkdir(parents=True, exist_ok=True)
    # Conversations are stored as plain text. Create the file ourselves so it is
    # private from the start; SQLite would let other users on the machine read it.
    path.touch(mode=0o600)

    # LangGraph may run nodes in worker threads. The saver has its own lock, so
    # sharing one connection between them is safe.
    with closing(sqlite3.connect(path, check_same_thread=False)) as connection:
        # By default, a tampered file could make the loader build any importable
        # Python object. None limits it to LangGraph's built-in safe types.
        serializer = JsonPlusSerializer(allowed_msgpack_modules=None)
        saver = SqliteSaver(connection, serde=serializer)
        _set_up(saver)
        yield saver
