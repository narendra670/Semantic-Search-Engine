from fastapi import FastAPI

from api.routes import router
from embeddings.generator import EmbeddingGenerator


def create_app(
    persist_directory: str = "./chroma_data",
    model_name: str = EmbeddingGenerator.DEFAULT_MODEL,
    chunk_size: int = 500,
    chunk_overlap: int = 50,
) -> FastAPI:
    from app.search_engine import SearchEngine

    engine = SearchEngine(
        persist_directory=persist_directory,
        model_name=model_name,
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
    )

    app = FastAPI(
        title="Semantic Search Engine",
        description="Vector-based semantic search over PDF, Markdown and TXT documents.",
        version="1.0.0",
    )
    app.state.engine = engine
    app.include_router(router, prefix="/api/v1")
    return app


app = create_app()
