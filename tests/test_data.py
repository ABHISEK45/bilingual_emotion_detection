from src.data import clean_text


def test_clean_removes_urls_and_handles():
    assert clean_text("@user loved it https://t.co/x  so much") == "loved it so much"


def test_clean_keeps_case_punctuation_and_emojis():
    assert clean_text("I'm SO happy!!! 😀 :(") == "I'm SO happy!!! 😀 :("


def test_clean_keeps_devanagari():
    assert clean_text("मैं बहुत   खुश हूँ!") == "मैं बहुत खुश हूँ!"


def test_clean_never_returns_empty():
    assert clean_text("http://youtu.be/abc") == "http://youtu.be/abc"
