"""Test-only stdio entry point: real MCP server with deterministic model output.

Database settings are supplied by McpLiveStdioTests through the child environment.
No production entry point imports this module.
"""
from unittest.mock import patch

from app.services import llm_service
from app.mcp_server.server import main


if __name__ == "__main__":
    # Simulate a model attempting a write; production SQL validation must reject it.
    with patch.object(llm_service, "complete_text", return_value="UPDATE products SET price = 1"):
        main()
