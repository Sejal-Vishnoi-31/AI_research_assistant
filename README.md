# AI Research & Task Assistant

A complete Python AI agent that combines LangChain tool calling with a stateful LangGraph workflow. The application uses Google Gemini, a clean command-line interface, local note storage, safe calculation, date/time lookup, and predefined knowledge search.

## Features

- Google Gemini LLM with structured LangChain tool calling
- LangGraph agent and tool-execution nodes
- Shared conversation state and per-thread memory
- Conditional routing based on tool calls
- Safe AST-based calculator (no arbitrary code execution)
- UTC date/time tool
- Predefined knowledge search
- JSON-based local note storage
- Human-in-the-loop approval before saving notes
- Automated tests for tools and graph routing

## Technology Stack

- Python 3.12
- LangChain for Gemini model tool binding
- LangGraph for stateful workflow orchestration
- Google Gemini through `langchain-google-genai`
- Pydantic for tool argument schemas
- python-dotenv for environment configuration
- Rich for Markdown terminal output
- pytest for automated testing

## Project Structure

- `main.py` — interactive command-line interface and approval prompts
- `agent.py` — Google Gemini model configuration and system instructions
- `graph.py` — LangGraph state, nodes, routing, memory, and resume handling
- `tools.py` — calculator, date/time, knowledge, and note tools
- `config.py` — environment and application settings
- `requirements.txt` — dependency ranges
- `.env.example` — environment variable template
- `tests/` — automated unit and integration tests
  - `tests/test_agent.py` — live Gemini tool-selection test, opt-in only
  - `tests/test_graph.py` — routing, memory, and HITL workflow tests
  - `tests/test_tools.py` — calculator, knowledge, date/time, and notes tests
  - `tests/test_main.py` — assistant response formatting tests

## Architecture

```mermaid
flowchart LR
    User[User message] --> Agent[Agent node]
    Agent -->|tool_calls present| Tools[ToolNode]
    Agent -->|no tool calls| End[Final response]
    Tools --> Agent
```

The graph uses `AgentState.messages` with LangGraph's `add_messages` reducer. `InMemorySaver` checkpoints state by `thread_id`, so conversation history remains available while the CLI process is running.

## LangChain and Tool Calling

`agent.py` creates `ChatGoogleGenerativeAI` and binds all tools using `model.bind_tools(...)`. LangGraph sends system instructions and conversation messages to the Gemini model. The model emits structured `tool_calls` for supported requests. `ToolNode` validates arguments against Pydantic schemas, executes tools, and returns `ToolMessage` results. The agent node then creates the final response from those results.

## LangGraph Workflow

1. A `HumanMessage` enters the `agent` node.
2. Gemini may produce an answer or structured tool calls.
3. `_route_from_state` routes to `tools` only when `AIMessage.tool_calls` exists.
4. `ToolNode` runs the selected tool.
5. Tool results flow back to the agent node.
6. The loop ends when Gemini returns a normal response.

Errors are handled at tool and CLI boundaries, and malformed tool inputs are reported instead of crashing the application.

The CLI renders assistant responses with readable Markdown and prints tool execution logs for each call:

```text
[Tool] Calling calculator with arguments {'expression': '250 * 4'}
[Tool] calculator result: 1000
Assistant: 250 multiplied by 4 is 1000.
```

Explicit calculator, date/time, and predefined knowledge requests are routed to their tools deterministically, preventing the model from substituting an answer generated from memory.

## Human-in-the-Loop Approval

Saving a note is a sensitive action. The `save_note` tool calls LangGraph's `interrupt(...)` before writing to disk. The graph pauses and exposes an approval payload. The CLI asks the user to approve or cancel. `resume(...)` calls the graph with `Command(resume={"approved": ...})`, allowing or rejecting the write safely.

This uses LangGraph interrupt/resume support rather than a fake approval flag.

## Installation

Windows PowerShell:

```powershell
cd d:\AI_research_assistant
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
Copy-Item .env.example .env
```

Edit `.env` and set:

```env
GOOGLE_API_KEY=your-google-gemini-api-key-here
GOOGLE_MODEL=gemini-3.5-flash-lite
DATA_DIR=data
```

Create a key in Google AI Studio and never commit `.env` or expose API keys in source code or logs.

## Run

```powershell
python main.py
```

## Sample Inputs

- `What is 125 / 5 + 18?`
- `What is the current date and time?`
- `Explain LangGraph`
- `Save a note titled Meeting with Remember to review the proposal`
- `Show my saved notes`
- `Retrieve notes about Meeting`

For a save request, the CLI pauses before writing and asks:

```text
[Approval required]
Approve saving this note?
Title: Meeting
Content: Review the proposal
Approve saving? (yes/no): yes
```

## Testing

```powershell
pytest -q
```

Tests cover calculator safety, date/time format, knowledge search, note persistence, graph routing, conversation memory, response formatting, and human approval/rejection. The live Gemini test is disabled by default and makes an external API call only when both variables are set:

```powershell
$env:GOOGLE_API_KEY="your-key"
$env:RUN_LIVE_GEMINI_TESTS="1"
pytest -q
```

## Configuration and Limits

- Notes are stored in `data/notes.json` by default.
- The knowledge search is intentionally predefined and offline.
- Conversation memory is in-process and lasts as long as the application runs.
- Calculator support is limited to basic arithmetic and prevents executable expressions.
