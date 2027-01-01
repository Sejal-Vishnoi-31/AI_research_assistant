from main import extract_assistant_text


def test_extract_assistant_text_string():
    assert extract_assistant_text("250 multiplied by 4 is 1,000.") == "250 multiplied by 4 is 1,000."


def test_extract_assistant_text_content_blocks():
    content = [{"type": "text", "text": "250 multiplied by 4 is 1,000."}]
    assert extract_assistant_text(content) == "250 multiplied by 4 is 1,000."


def test_extract_assistant_text_mixed_blocks():
    content = ["Part one", {"type": "text", "text": "Part two"}]
    assert extract_assistant_text(content) == "Part one\nPart two"
