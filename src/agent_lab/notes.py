from pathlib import Path
from typing import Annotated

from langchain_core.tools import ToolException, tool
from pydantic import BaseModel, ConfigDict, Field, StringConstraints

# Anchored to the project rather than the current directory, so the agent
# searches the same folder no matter where it is launched from.
NOTES_DIR = Path(__file__).resolve().parents[2] / "notes"

# One huge line should not be able to flood the model's context.
MAX_LINE_LENGTH = 300


class SearchNotesArgs(BaseModel):
    # Reject unknown arguments so an invented one (say, a path) gets corrected
    # instead of being silently ignored.
    model_config = ConfigDict(extra="forbid")

    query: Annotated[
        str, StringConstraints(strip_whitespace=True, min_length=1, max_length=200)
    ] = Field(description="Words to look for. A note must contain all of them.")
    max_results: int = Field(
        default=5, ge=1, le=20, description="Maximum number of lines to return."
    )


def find_matches(query: str, notes_dir: Path, max_results: int = 5) -> list[str]:
    if not notes_dir.is_dir():
        raise ToolException("The notes folder does not exist, so nothing can be searched.")

    root = notes_dir.resolve()
    words = set(query.casefold().split())
    scored = []

    for path in sorted(notes_dir.glob("*.md")):
        # A symlink could expose files outside the folder, such as .env.
        if not path.resolve().is_relative_to(root):
            continue

        text = path.read_text(encoding="utf-8", errors="replace")
        if not all(word in text.casefold() for word in words):
            continue

        for number, line in enumerate(text.splitlines(), start=1):
            score = sum(word in line.casefold() for word in words)
            if score:
                snippet = line.strip()[:MAX_LINE_LENGTH]
                scored.append((score, f"{path.name}:{number}: {snippet}"))

    # The sort is stable, so equally good lines stay in file and line order.
    scored.sort(key=lambda item: item[0], reverse=True)
    return [match for _, match in scored[:max_results]]


@tool(args_schema=SearchNotesArgs)
def search_notes(query: str, max_results: int = 5) -> str:
    """Search the user's markdown notes and return matching lines with their source."""
    matches = find_matches(query, NOTES_DIR, max_results)
    # An empty string looks like a broken tool; saying so lets the model rephrase.
    return "\n".join(matches) or "No notes matched. Try fewer or different words."
