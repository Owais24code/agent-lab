import logging

from langchain_core.tools import ToolException

logger = logging.getLogger(__name__)


def tool_error_message(error: Exception) -> str:
    """Turn a tool failure into text the model can act on."""
    # Covers our own errors and LangGraph's invalid-argument error, whose text
    # tells the model which argument to fix.
    if isinstance(error, ToolException):
        return str(error)

    # Unexpected errors may carry paths or secrets, and tool output is sent to
    # the model provider. Keep the details in the local log only.
    logger.error("Unexpected tool failure", exc_info=error)
    return "The tool failed unexpectedly. Try a different approach or tell the user."
