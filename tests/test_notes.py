import pytest
from langchain_core.tools import ToolException
from pydantic import ValidationError

from agent_lab import notes
from agent_lab.notes import find_matches, search_notes


@pytest.fixture
def notes_dir(tmp_path):
    folder = tmp_path / "notes"
    folder.mkdir()
    (folder / "gateway.md").write_text(
        "# Gateway\nThe gateway checks identity.\nTokens expire hourly.\n"
    )
    (folder / "food.md").write_text("# Food\nBuy bread.\n")
    return folder


def test_match_reports_file_line_number_and_text(notes_dir):
    assert find_matches("BREAD", notes_dir) == ["food.md:2: Buy bread."]


def test_words_may_be_on_different_lines_of_one_note(notes_dir):
    assert find_matches("identity tokens", notes_dir) == [
        "gateway.md:2: The gateway checks identity.",
        "gateway.md:3: Tokens expire hourly.",
    ]


def test_note_missing_one_of_the_words_is_excluded(notes_dir):
    assert find_matches("identity bread", notes_dir) == []


def test_line_matching_more_words_comes_first(notes_dir):
    (notes_dir / "gateway.md").write_text("gateway\ngateway identity\n")
    assert find_matches("gateway identity", notes_dir)[0].startswith("gateway.md:2:")


def test_results_are_capped(notes_dir):
    (notes_dir / "long.md").write_text("repeat\n" * 50)
    assert len(find_matches("repeat", notes_dir, max_results=3)) == 3


def test_query_is_literal_text_not_a_pattern(notes_dir):
    assert find_matches(".*", notes_dir) == []


def test_only_markdown_files_are_searched(notes_dir):
    (notes_dir / "keys.env").write_text("SECRET=1\n")
    assert find_matches("SECRET", notes_dir) == []


def test_symlink_leading_outside_notes_is_ignored(notes_dir):
    outside = notes_dir.parent / ".env"
    outside.write_text("SECRET=1\n")
    (notes_dir / "innocent.md").symlink_to(outside)
    assert find_matches("SECRET", notes_dir) == []


def test_missing_folder_raises_a_tool_error(tmp_path):
    with pytest.raises(ToolException, match="notes folder"):
        find_matches("anything", tmp_path / "absent")


def test_tool_says_so_when_nothing_matches(notes_dir, monkeypatch):
    monkeypatch.setattr(notes, "NOTES_DIR", notes_dir, raising=False)
    assert "No notes matched" in search_notes.invoke({"query": "zebra"})


def test_tool_returns_matches(notes_dir, monkeypatch):
    monkeypatch.setattr(notes, "NOTES_DIR", notes_dir, raising=False)
    assert search_notes.invoke({"query": "bread"}) == "food.md:2: Buy bread."


@pytest.mark.parametrize(
    "args",
    [
        {"query": "   "},
        {"query": "x" * 201},
        {"query": "ok", "max_results": 0},
        {"query": "ok", "max_results": 21},
        {"query": "ok", "path": "../.env"},
    ],
)
def test_invalid_arguments_are_rejected(args):
    with pytest.raises(ValidationError):
        search_notes.invoke(args)
