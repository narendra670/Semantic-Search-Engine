import pytest

from app.search_engine import SearchEngine
from tests.fakes import FakeEmbeddingGenerator


@pytest.fixture()
def engine(tmp_path):
    return SearchEngine(
        persist_directory=str(tmp_path / "chroma"),
        embedding_generator=FakeEmbeddingGenerator(),
        chunk_size=200,
        chunk_overlap=20,
    )


def _write_docs(directory):
    (directory / "animals.txt").write_text(
        "The quick brown fox jumps over the lazy dog near the river."
    )
    (directory / "programming.md").write_text(
        "# Python\nPython is a programming language used for web development and data science."
    )
    (directory / "history.txt").write_text(
        "The ancient pyramids were built in Egypt thousands of years ago."
    )


def test_ingest_and_search_returns_ranked_results(tmp_path, engine):
    docs_dir = tmp_path / "docs"
    docs_dir.mkdir()
    _write_docs(docs_dir)

    count = engine.ingest(str(docs_dir))
    assert count == 3

    results = engine.search("lazy dog", top_k=2)
    assert len(results) == 2
    assert results[0]["score"] >= results[1]["score"]
    assert "fox" in results[0]["content"]

    assert engine.stats()["indexed_chunks"] == 3


def test_metadata_filtering(tmp_path, engine):
    docs_dir = tmp_path / "docs"
    docs_dir.mkdir()
    _write_docs(docs_dir)
    engine.ingest(str(docs_dir))

    results = engine.search("documentation", top_k=10, where={"file_type": "txt"})
    assert len(results) == 2
    assert all(r["metadata"]["file_type"] == "txt" for r in results)


def test_min_score_filter(tmp_path, engine):
    docs_dir = tmp_path / "docs"
    docs_dir.mkdir()
    _write_docs(docs_dir)
    engine.ingest(str(docs_dir))

    results = engine.search("lazy dog", top_k=3, min_score=0.99)
    assert all(r["score"] >= 0.99 for r in results)


def test_delete_document(tmp_path, engine):
    docs_dir = tmp_path / "docs"
    docs_dir.mkdir()
    (docs_dir / "x.txt").write_text("hello world example content")
    engine.ingest(str(docs_dir))

    assert len(engine.documents()) == 1
    doc_id = engine.documents()[0]["id"]
    engine.delete_document(doc_id)
    assert engine.documents() == []


def test_reingest_is_idempotent(tmp_path, engine):
    docs_dir = tmp_path / "docs"
    docs_dir.mkdir()
    (docs_dir / "x.txt").write_text("unique content to index once")
    engine.ingest(str(docs_dir))
    engine.ingest(str(docs_dir))
    assert len(engine.documents()) == 1
