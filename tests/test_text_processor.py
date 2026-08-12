import pytest

from utils.text_processor import chunk_text, clean_text


def test_clean_text_collapses_whitespace():
    assert clean_text("a   b\n\n c\t d") == "a b c d"


def test_chunk_text_short_text_single_chunk():
    assert chunk_text("short text", chunk_size=500) == ["short text"]


def test_chunk_text_splits_long_text():
    text = ("word " * 1000).strip()
    chunks = chunk_text(text, chunk_size=100, chunk_overlap=10)
    assert len(chunks) > 1
    assert all(len(c) <= 130 for c in chunks)
    assert "".join(chunks).replace(" ", "").replace("word", "w")  # sanity: non-empty


def test_chunk_text_empty_returns_empty():
    assert chunk_text("   \n  ") == []
