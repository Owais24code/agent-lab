import subprocess
import sys
from pathlib import Path


def test_installed_command_starts_the_agent():
    command = Path(sys.executable).with_name("agent-lab")
    result = subprocess.run([command, "--help"], capture_output=True, text=True, timeout=30)
    assert "--role" in result.stdout


def test_missing_gateway_is_an_error_not_a_direct_connection():
    command = Path(sys.executable).with_name("agent-lab")
    result = subprocess.run(
        [command, "--gateway", "/missing/gateway"], capture_output=True, text=True, timeout=30
    )
    assert result.returncode == 2
    assert "/missing/gateway" in result.stderr
    assert "Conversation" not in result.stdout
