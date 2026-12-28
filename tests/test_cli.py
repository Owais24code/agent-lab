import subprocess
import sys
from pathlib import Path


def test_installed_command_starts_the_agent():
    command = Path(sys.executable).with_name("agent-lab")
    result = subprocess.run([command, "--help"], capture_output=True, text=True, timeout=30)
    assert "--role" in result.stdout
