_READ = frozenset({"calculator", "word_count", "search_notes"})

# Roles list exactly what they may use, so a new tool is unavailable until
# someone decides who needs it.
ROLES = {
    "reader": _READ,
    "operator": _READ | {"write_note"},
}

# Tools that only read or compute. Anything missing here needs approval, so
# forgetting to list a new tool is the safe mistake. This is our own list
# because an MCP server's claim that its tool is read-only proves nothing.
SAFE_TOOLS = _READ
