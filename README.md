# Semantic Search Engine

A production-style semantic search engine built with **FastAPI**, **sentence-transformers**, and **ChromaDB**.

It ingests PDF, Markdown, and TXT documents, converts them into dense vector embeddings, stores them in a persistent ChromaDB vector database, and answers natural-language queries with the **Top-K most relevant chunks and their similarity scores** — with support for metadata filtering and score-based ranking.

## Features

- **Document Loader** — reads PDFs (`pypdf`), Markdown, and TXT files; auto-chunks text with configurable size/overlap
- **Embedding Generator** — sentence-transformer model (`all-MiniLM-L6-v2`) with lazy loading; pluggable interface
- **Vector Storage** — persistent ChromaDB collection using cosine distance
- **Similarity Search** — Top-K retrieval of semantically relevant chunks
- **Ranking** — results returned sorted by similarity score, with optional `min_score` threshold
- **Metadata Filtering** — filter results by metadata (file type, source, etc.) via ChromaDB `where` queries
- **Search API** — REST endpoints for ingesting, searching, listing, and deleting documents

## Project Structure

```
semantic-search/
├── app/                 # FastAPI app factory + search engine orchestrator
│   ├── app.py
│   └── search_engine.py
├── api/                 # REST routes
│   └── routes.py
├── documents/           # Document loader (PDF / MD / TXT)
│   └── loader.py
├── embeddings/          # Embedding generator
│   └── generator.py
├── database/            # ChromaDB vector store
│   └── vector_store.py
├── utils/               # Text cleaning & chunking helpers
│   └── text_processor.py
├── tests/               # Unit + integration tests
├── sample_documents/    # Example files to try it out
├── main.py              # Entry point (uvicorn)
└── requirements.txt
```

## Installation

```bash
cd semantic-search
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

> The first run downloads the embedding model (`all-MiniLM-L6-v2`, ~90 MB) from Hugging Face.

## Quick Start

**1. Start the server**

```bash
uvicorn main:app --reload
# or: python main.py
```

API docs are available at http://localhost:8000/docs

**2. Ingest documents (path)**

```bash
curl -X POST http://localhost:8000/api/v1/ingest/path \
  -H "Content-Type: application/json" \
  -d '{"path": "sample_documents"}'
```

**3. Ingest documents (upload)**

```bash
curl -X POST http://localhost:8000/api/v1/ingest/upload \
  -F "file=@sample_documents/machine_learning.md"
```

**4. Search**

```bash
curl -X POST http://localhost:8000/api/v1/search \
  -H "Content-Type: application/json" \
  -d '{"query": "How does the transformer attention mechanism work?", "top_k": 5}'
```

**5. Search with metadata filter + min score**

```bash
curl -X POST http://localhost:8000/api/v1/search \
  -H "Content-Type: application/json" \
  -d '{"query": "neural networks", "top_k": 5, "metadata_filter": {"file_type": "md"}, "min_score": 0.4}'
```

Metadata filters use ChromaDB `where` syntax:

```json
{"file_type": "pdf"}
{"source": {"$contains": "notes"}}
{"$and": [{"file_type": "txt"}, {"chunk_index": 0}]}
```

## API Reference

| Method | Endpoint                      | Description                          |
| ------ | ----------------------------- | ------------------------------------ |
| GET    | `/api/v1/health`              | Service status + indexed chunk count |
| POST   | `/api/v1/ingest/path`         | Index a file or directory            |
| POST   | `/api/v1/ingest/upload`       | Upload and index a file              |
| POST   | `/api/v1/search`              | Semantic search (Top-K + scores)     |
| GET    | `/api/v1/documents`           | List all indexed chunks              |
| DELETE | `/api/v1/documents/{doc_id}`  | Remove a chunk from the index        |
| GET    | `/api/v1/stats`               | Index statistics                     |

### Example search response

```json
{
  "query": "How does the transformer attention mechanism work?",
  "count": 2,
  "results": [
    {
      "id": "machine_learning_1",
      "content": "The attention mechanism ...",
      "metadata": {
        "source": "sample_documents/machine_learning.md",
        "file_type": "md",
        "chunk_index": 1,
        "total_chunks": 3
      },
      "score": 0.823451
    }
  ]
}
```

## Using the Library Directly

```python
from app.search_engine import SearchEngine

engine = SearchEngine()                       # ChromaDB + default embedding model
engine.ingest("sample_documents")             # index a directory
results = engine.search("python web frameworks", top_k=3)
print(results)
```

## Testing

```bash
pytest -q
```

Tests run with a deterministic fake embedding generator, so they execute quickly and require no model download.

## Configuration

All knobs live in `app/search_engine.py` / `app/app.py`:

| Parameter          | Default                                        | Purpose                         |
| ------------------ | ---------------------------------------------- | ------------------------------- |
| `model_name`       | `sentence-transformers/all-MiniLM-L6-v2`       | Embedding model                 |
| `persist_directory`| `./chroma_data`                                | ChromaDB persistence location   |
| `chunk_size`       | `500`                                          | Chunk size (characters)         |
| `chunk_overlap`    | `50`                                           | Overlap between chunks          |
