import re
from typing import List


def clean_text(text: str) -> str:
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def chunk_text(text: str, chunk_size: int = 500, chunk_overlap: int = 50) -> List[str]:
    text = clean_text(text)
    if not text:
        return []
    if len(text) <= chunk_size:
        return [text]

    chunks: List[str] = []
    start = 0
    length = len(text)
    while start < length:
        end = min(start + chunk_size, length)
        if end < length:
            end = _find_sentence_break(text, start, end)
        chunks.append(text[start:end])
        if end >= length:
            break
        start = max(end - chunk_overlap, start + 1)
    return chunks


def _find_sentence_break(text: str, start: int, end: int) -> int:
    window = text[start:end]
    for separator in ("\n", ". ", "! ", "? ", "; ", ", "):
        index = window.rfind(separator)
        if index != -1:
            return start + index + len(separator)
    return end
