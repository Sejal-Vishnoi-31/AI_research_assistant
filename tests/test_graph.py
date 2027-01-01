from typing import Annotated, TypedDict

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode
from langgraph.types import Command

from graph import AgentGraph
from tools import save_note


class ToolState(TypedDict):
    messages: Annotated[list[BaseMessage], add_messages]


def test_route_after_model_uses_tool():
    graph = AgentGraph(api_key=None)
    message = AIMessage(content="", tool_calls=[{
        "name": "calculator",
        "args": {"expression": "2+2"},
        "id": "call-1",
        "type": "tool_call",
    }])
    assert graph.route(message) == "tools"


def test_route_after_model_without_tool():
    graph = AgentGraph(api_key=None)
    assert graph.route(AIMessage(content="Done")) == "__end__"


def test_explicit_calculator_request():
    graph = AgentGraph(api_key=None)
    assert graph._explicit_tool_request("What is 250 multiplied by 4?") == (
        "calculator", {"expression": "250 * 4"}
    )


def test_explicit_date_request():
    graph = AgentGraph(api_key=None)
    assert graph._explicit_tool_request("What is the current date and time?") == ("date_time", {})


def test_explicit_knowledge_request():
    graph = AgentGraph(api_key=None)
    name, args = graph._explicit_tool_request("Explain LangGraph")
    assert name == "knowledge_search"
    assert args["query"] == "langgraph"


def test_save_note_interrupt_and_resume(tmp_path, monkeypatch):
    monkeypatch.setattr("tools.NOTES_FILE", tmp_path / "notes.json")

    builder = StateGraph(ToolState)
    builder.add_node("tools", ToolNode([save_note]))
    builder.add_edge(START, "tools")
    app = builder.compile(checkpointer=InMemorySaver())

    config = {"configurable": {"thread_id": "approval-test"}}
    call = AIMessage(content="", tool_calls=[{
        "name": "save_note",
        "args": {"title": "Test", "content": "Remember this"},
        "id": "call-note",
        "type": "tool_call",
    }])

    paused = app.invoke({"messages": [call]}, config=config)
    assert paused.get("__interrupt__")

    resumed = app.invoke(Command(resume={"approved": True}), config=config)
    tool_message = next(message for message in reversed(resumed["messages"])
                        if message.type == "tool")
    assert "saved successfully" in tool_message.content


def test_save_note_interrupt_rejection(tmp_path, monkeypatch):
    monkeypatch.setattr("tools.NOTES_FILE", tmp_path / "notes.json")

    builder = StateGraph(ToolState)
    builder.add_node("tools", ToolNode([save_note]))
    builder.add_edge(START, "tools")
    app = builder.compile(checkpointer=InMemorySaver())

    config = {"configurable": {"thread_id": "rejection-test"}}
    call = AIMessage(content="", tool_calls=[{
        "name": "save_note",
        "args": {"title": "Rejected", "content": "Do not save"},
        "id": "call-rejected-note",
        "type": "tool_call",
    }])

    paused = app.invoke({"messages": [call]}, config=config)
    assert paused.get("__interrupt__")

    resumed = app.invoke(Command(resume={"approved": False}), config=config)
    tool_message = next(message for message in reversed(resumed["messages"])
                        if message.type == "tool")
    assert "cancelled" in tool_message.content
    assert not (tmp_path / "notes.json").exists()


def test_conversation_memory_for_follow_up():
    class MemoryModel:
        def invoke(self, messages):
            human_messages = [message.content for message in messages
                              if isinstance(message, HumanMessage)]
            if "remember" in str(human_messages[-1]).lower():
                return AIMessage(content="Stored project codename Orion.")
            if "codename" in str(human_messages[-1]).lower():
                first_message = str(human_messages[0])
                return AIMessage(content="Orion" if "Orion" in first_message else "Unknown")
            return AIMessage(content="Acknowledged.")

    graph = AgentGraph(api_key="test-key")
    graph.model = MemoryModel()

    first = graph.invoke("Remember project codename Orion.", thread_id="memory-test")
    follow_up = graph.invoke("What is the project codename?", thread_id="memory-test")

    assert "Orion" in str(first["messages"][-1].content)
    assert "Orion" in str(follow_up["messages"][-1].content)
