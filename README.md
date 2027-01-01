# AI Research & Task Assistant

## 1. What the Project Does

This project is a terminal-based research and task assistant. It accepts user questions, uses Google Gemini to prepare responses, calls tools when a task requires calculation or stored data, and keeps conversation state while the application is running.

The assistant can calculate expressions, report the current UTC date and time, search a predefined local knowledge base, save notes with approval, and retrieve saved notes.

## 2. Technologies Used

- Python
- Google Gemini through LangChain
- LangChain for model and tool integration
- LangGraph for agent workflow and state management
- Pydantic for tool input schemas
- python-dotenv for environment configuration
- Rich for terminal Markdown output
- pytest for automated tests

## 3. Project Structure

- `main.py` - terminal interface and human approval prompts
- `agent.py` - Gemini model setup and system instructions
- `graph.py` - LangGraph nodes, routing, memory, and resume handling
- `tools.py` - calculator, date/time, knowledge, and note tools
- `config.py` - environment-based settings
- `tests/` - automated tests for tools, graph behavior, and CLI formatting
- `data/notes.json` - JSON file for saved notes
- `requirements.txt` - Python dependencies
- `.env.example` - environment variable template

## 4. How It Works

1. The terminal accepts a user message.
2. The LangGraph workflow sends the message and recent conversation state to Gemini.
3. Gemini returns either a normal response or a tool call.
4. LangGraph routes tool calls to `ToolNode`.
5. The tool result is returned to the agent node.
6. Gemini produces the final response or the graph ends.

The graph checks some clear requests directly before the normal model call. This provides deterministic tool routing for calculator, date/time, and predefined knowledge questions.

## 5. Available Tools

- `calculator` - evaluates a basic arithmetic expression using a Python AST parser.
- `date_time` - returns the current date and time in UTC.
- `knowledge_search` - searches the predefined local knowledge base for LangChain, LangGraph, Gemini, RAG, and Python.
- `save_note` - saves a title and note to `data/notes.json` after human approval.
- `retrieve_notes` - retrieves all saved notes or filters them by title or content.

Knowledge search uses a predefined local dictionary. It does not use internet search.

## 6. Human-in-the-Loop

The `save_note` tool calls LangGraph's `interrupt()` function before writing to disk. The terminal shows the proposed title and content and asks the user to approve or cancel.

An approved request resumes the graph and saves the note. A rejected request cancels the operation and writes no data.

## 7. Conversation Memory

Conversation memory is currently in-memory. LangGraph uses `InMemorySaver` with a thread ID, so messages in the same CLI session can be referenced by later questions.

Memory is lost when the application process ends. It is not stored in a database or external service.

## 8. Setup Instructions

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

Do not commit `.env` or place API keys in source code or terminal logs.

## 9. How to Run

Start the assistant:

```powershell
python main.py
```

Example requests:

- `What is 125 / 5 + 18?`
- `What is the current date and time?`
- `Explain LangGraph`
- `Save a note titled Meeting with Remember to review the proposal`
- `Show my saved notes`

Enter `exit` or `quit` to stop the application.

## 10. How to Run Tests

Run the complete automated test suite:

```powershell
pytest -q
```

The live Gemini test is skipped by default. To enable it:

```powershell
$env:GOOGLE_API_KEY="your-google-gemini-api-key-here"
$env:RUN_LIVE_GEMINI_TESTS="1"
pytest -q
```

## 11. Limitations

- The live Gemini model requires an API key and network access.
- Conversation memory lasts only while the application process is running.
- Knowledge search is limited to its predefined local topics.
- Saved notes are stored as local JSON data and are not synchronized.
- The calculator supports basic arithmetic and does not execute arbitrary Python code.
