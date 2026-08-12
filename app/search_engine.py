from typing import List, Optional

from database.vector_store import VectorStore
from documents.loader import DocumentLoader
from embeddings.generator import EmbeddingGenerator


class SearchEngine:
    def __init__(
        self,
        persist_directory: str = "./chroma_data",
        model_name: str = EmbeddingGenerator.DEFAULT_MODEL,
        chunk_size: int = 500,
        chunk_overlap: int = 50,
        embedding_generator=None,
    ):
        self.loader = DocumentLoader(chunk_size=chunk_size, chunk_overlap=chunk_overlap)
        self.embeddings = embedding_generator or EmbeddingGenerator(model_name=model_name)
        self.store = VectorStore(persist_directory=persist_directory)

    def ingest(self, path: str) -> int:
        documents = self.loader.load(path)
        if not documents:
            return 0
        contents = [doc.content for doc in documents]
        vectors = self.embeddings.embed_texts(contents)
        self.store.upsert(
            ids=[doc.id for doc in documents],
            embeddings=vectors,
            documents=contents,
            metadatas=[doc.metadata for doc in documents],
        )
        return len(documents)

    def search(
        self,
        query: str,
        top_k: int = 10,
        where: Optional[dict] = None,
        min_score: Optional[float] = None,
    ) -> List[dict]:
        query_vector = self.embeddings.embed_query(query)
        results = self.store.search(query_vector, top_k=top_k, where=where)
        if min_score is not None:
            results = [result for result in results if result["score"] >= min_score]
        return results

    def documents(self) -> List[dict]:
        return self.store.list_all()

    def delete_document(self, doc_id: str) -> None:
        self.store.delete([doc_id])

    def stats(self) -> dict:
        return {"indexed_chunks": self.store.count()}
