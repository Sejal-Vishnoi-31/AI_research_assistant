import os
import pytest

from agent import create_agent_model


@pytest.mark.skipif(
    not os.getenv("GOOGLE_API_KEY") or os.getenv("RUN_LIVE_GEMINI_TESTS") != "1",
    reason="Set GOOGLE_API_KEY and RUN_LIVE_GEMINI_TESTS=1 to run this live test",
)
def test_agent_selects_calculator_tool():
    model = create_agent_model()
    response = model.invoke("What is 12 multiplied by 8?")
    assert hasattr(response, "tool_calls")
    assert response.tool_calls
    assert response.tool_calls[0]["name"] in {"calculator", "calculate"}
