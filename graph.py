"""LangGraph workflow for agent and tool orchestration."""

import re
from typing import Annotated, TypedDict

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage, ToolMessage
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode

from agent import SYSTEM_INSTRUCTIONS, create_agent_model
from config import settings
from tools import ALL_TOOLS


class AgentState(TypedDict):
    """Shared graph state containing the complete conversation."""

    messages: Annotated[list[BaseMessage], add_messages]


class AgentGraph:
    """Compiled LangGraph workflow with tool routing and in-memory conversation checkpoints."""

    def __init__(self, api_key: str | None = None):
        key = api_key or settings.google_api_key
        self.model = create_agent_model(key) if key else None
        self.tool_node = ToolNode(ALL_TOOLS)
        self.checkpointer = InMemorySaver()
        self.tool_events: list[dict[str, str]] = []
        self.app = self._build()

    @staticmethod
    def _explicit_tool_request(text: str) -> tuple[str, dict[str, str]] | None:
        lower = text.lower().strip()

        if re.search(r"\b(current|today(?:'s)?|now)\b.*\b(date|time)\b|\bdate and time\b|\bwhat time is it\b", lower):
            return "date_time", {}

        knowledge_topics = ("langchain", "langgraph", "gemini", "rag", "python")
        if any(topic in lower for topic in knowledge_topics) and re.search(r"\b(explain|what is|about|tell me|search|describe|define)\b", lower):
            topic = next(topic for topic in knowledge_topics if topic in lower)
            return "knowledge_search", {"query": topic}

        if re.search(r"\b(calculate|what is|compute|evaluate|solve)\b", lower):
            expression_match = re.search(r"(?:calculate|what is|compute|evaluate|solve)\s+(.+?)[?!.]?\s*$", lower)
            if expression_match:
                expression = expression_match.group(1)
                expression = (expression.replace(" plus ", " + ")
                                      .replace(" minus ", " - ")
                                      .replace(" multiplied by ", " * ")
                                      .replace(" times ", " * ")
                                      .replace(" divided by ", " / "))
                expression = re.sub(r"[^0-9+\-*\/()%\.\s]", "", expression).strip()
                if expression:
                    return "calculator", {"expression": expression}
        return None

    def _agent_node(self, state: AgentState) -> dict:
        if self.model is None:
            raise RuntimeError("GOOGLE_API_KEY is missing. Copy .env.example to .env and add your API key.")

        human = next((m for m in reversed(state["messages"]) if isinstance(m, HumanMessage)), None)
        if human:
            explicit = self._explicit_tool_request(str(human.content))
            previous = state["messages"][-1]
            if explicit and not isinstance(previous, (AIMessage, ToolMessage)):
                name, args = explicit
                return {"messages": [AIMessage(content="", tool_calls=[{
                    "name": name,
                    "args": args,
                    "id": f"explicit-{name}",
                    "type": "tool_call",
                }])]}

        messages = [SystemMessage(content=SYSTEM_INSTRUCTIONS), *state["messages"]]
        response = self.model.invoke(messages)
        return {"messages": [response]}

    def _logged_tool_node(self, state: AgentState) -> dict:
        previous = state["messages"][-1]
        if isinstance(previous, AIMessage):
            for call in previous.tool_calls:
                event = {"tool": str(call.get("name", "unknown")), "args": str(call.get("args", {}))}
                self.tool_events.append(event)
                print(f"[Tool] Calling {event['tool']} with arguments {event['args']}")

        result = self.tool_node.invoke(state)
        for message in result.get("messages", []):
            if isinstance(message, ToolMessage):
                result_text = str(message.content)
                print(f"[Tool] {message.name} result: {result_text}")
                self.tool_events.append({"tool": str(message.name), "result": result_text})
        return result

    @staticmethod
    def route(message: BaseMessage) -> str:
        if isinstance(message, AIMessage) and message.tool_calls:
            return "tools"
        return END

    def _route_from_state(self, state: AgentState) -> str:
        return self.route(state["messages"][-1])

    def _build(self):
        builder = StateGraph(AgentState)
        builder.add_node("agent", self._agent_node)
        builder.add_node("tools", self._logged_tool_node)
        builder.add_edge(START, "agent")
        builder.add_conditional_edges("agent", self._route_from_state, {"tools": "tools", END: END})
        builder.add_edge("tools", "agent")
        return builder.compile(checkpointer=self.checkpointer)

    def invoke(self, text: str, thread_id: str = "default"):
        """Send a user message and continue the conversation for a thread."""
        return self.app.invoke(
            {"messages": [HumanMessage(content=text)]},
            config={"configurable": {"thread_id": thread_id}},
        )

    def resume(self, approved: bool, thread_id: str = "default"):
        """Resume a paused save-note action."""
        from langgraph.types import Command
        return self.app.invoke(
            Command(resume={"approved": approved}),
            config={"configurable": {"thread_id": thread_id}},
        )
