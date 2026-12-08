import pandas as pd

from src.preprocessing import clean_text, preprocess_text


def test_missing_text_returns_empty():
    assert clean_text(None) == ""
    assert preprocess_text(None) == ""
    assert clean_text("") == ""


def test_preprocessing_removes_noise_but_keeps_negation():
    source = "Unable <b>to</b> login!!! Visit https://example.com  Not working."
    cleaned = preprocess_text(source)
    assert "unable" in cleaned
    assert "not" in cleaned
    assert "working" in cleaned
    assert "https" not in cleaned
    assert "<" not in cleaned
