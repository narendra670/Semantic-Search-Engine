# Semantic Search Engine

This repository contains a vector-based semantic search engine built with FastAPI.

## How it works

Instead of matching keywords, the engine converts text into dense vector
embeddings using a sentence-transformer model. Queries are embedded the same
way, and similarity is measured by cosine distance in a ChromaDB vector index.
This means queries phrased differently from the source text still find relevant
documents.

## Core pipeline

1. **Ingestion** — PDF, Markdown, and TXT files are parsed and split into
   overlapping chunks of a few hundred characters.
2. **Embedding** — every chunk is encoded into a 384-dimension vector.
3. **Storage** — vectors plus chunk text and metadata are upserted into a
   persistent ChromaDB collection.
4. **Search** — a query is embedded and the Top-K nearest chunks are retrieved,
   ranked by similarity score, optionally filtered by metadata and a minimum
   score threshold.

## Try it

```bash
pip install -r requirements.txt
uvicorn main:app --reload
```

Then open http://localhost:8000/docs to explore the API.
