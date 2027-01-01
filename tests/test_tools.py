from tools import calculator, date_time, knowledge_search, approve_save_note, retrieve_notes


def test_calculator():
    assert calculator.invoke({"expression": "2 + 3 * 4"}) == "14"


def test_calculator_rejects_unknown_name():
    result = calculator.invoke({"expression": "__import__('os').getcwd()"})
    assert "Calculator error" in result


def test_date_time():
    value = date_time.invoke({})
    assert "UTC" in value


def test_knowledge_search():
    result = knowledge_search.invoke({"query": "LangGraph"})
    assert "LangGraph" in result


def test_note_save_and_retrieve(tmp_path, monkeypatch):
    monkeypatch.setattr("tools.NOTES_FILE", tmp_path / "notes.json")
    saved = approve_save_note("Test", "Remember this")
    assert "saved" in saved.lower()
    loaded = retrieve_notes.invoke({"topic": "Test"})
    assert "Remember this" in loaded


def test_calculator_division_by_zero():
    result = calculator.invoke({"expression": "10 / 0"})
    assert "division by zero" in result.lower()
