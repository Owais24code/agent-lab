from agent_lab.roles import ROLES, SAFE_TOOLS


def test_reader_cannot_write():
    assert ROLES["reader"] == {"calculator", "word_count", "search_notes"}


def test_operator_adds_only_writing():
    assert ROLES["operator"] - ROLES["reader"] == {"write_note"}


def test_writing_is_not_marked_safe():
    assert "write_note" not in SAFE_TOOLS
