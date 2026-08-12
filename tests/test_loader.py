import pytest

from documents.loader import DocumentLoader


def test_load_txt_and_markdown(tmp_path):
    (tmp_path / "note.txt").write_text("This is a plain text note. " * 5)
    (tmp_path / "doc.md").write_text(
        "# Heading\n\nSome *markdown* **content** with a [link](https://example.com)."
    )
    loader = DocumentLoader(chunk_size=300, chunk_overlap=30)
    documents = loader.load(tmp_path)

    sources = {doc.source for doc in documents}
    assert any(source.endswith("note.txt") for source in sources)
    assert any(source.endswith("doc.md") for source in sources)
    assert all(doc.content.strip() for doc in documents)
    assert all(doc.id.startswith(("note", "doc")) for doc in documents)


def test_directory_skips_unsupported_files(tmp_path):
    (tmp_path / "data.csv").write_text("a,b,c\n1,2,3")
    (tmp_path / "readme.txt").write_text("hello")
    loader = DocumentLoader()
    documents = loader.load(tmp_path)
    assert len(documents) == 1
    assert documents[0].source.endswith("readme.txt")


def test_load_file_unsupported_raises(tmp_path):
    bad = tmp_path / "data.csv"
    bad.write_text("a,b,c")
    with pytest.raises(ValueError):
        DocumentLoader().load_file(bad)


def test_missing_path_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        DocumentLoader().load(str(tmp_path / "nope"))
