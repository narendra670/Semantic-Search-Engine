from pathlib import Path
from typing import Dict, List, Optional

import chromadb


class VectorStore:
    COLLECTION_NAME = "semantic_documents"

    def __init__(self, persist_directory: str = "./chroma_data"):
        self.persist_directory = persist_directory
        Path(persist_directory).mkdir(parents=True, exist_ok=True)
        self._client = chromadb.PersistentClient(path=persist_directory)
        self._collection = self._client.get_or_create_collection(
            name=self.COLLECTION_NAME,
            metadata={"hnsw:space": "cosine"},
        )

    def upsert(
        self,
        ids: List[str],
        embeddings: List[List[float]],
        documents: List[str],
        metadatas: Optional[List[Dict]] = None,
    ) -> None:
        self._collection.upsert(
            ids=ids,
            embeddings=embeddings,
            documents=documents,
            metadatas=metadatas,
        )

    def search(
        self,
        query_embedding: List[float],
        top_k: int = 10,
        where: Optional[Dict] = None,
    ) -> List[Dict]:
        kwargs = {
            "query_embeddings": [query_embedding],
            "n_results": top_k,
            "include": ["documents", "metadatas", "distances"],
        }
        if where:
            kwargs["where"] = where
        result = self._collection.query(**kwargs)
        return self._format_results(result)

    @staticmethod
    def _format_results(result: Dict) -> List[Dict]:
        formatted: List[Dict] = []
        ids = result["ids"][0]
        documents = result["documents"][0]
        metadatas = result["metadatas"][0]
        distances = result["distances"][0]
        for index, doc_id in enumerate(ids):
            formatted.append(
                {
                    "id": doc_id,
                    "content": documents[index],
                    "metadata": metadatas[index],
                    "score": round(1.0 - distances[index], 6),
                }
            )
        return formatted

    def list_all(self) -> List[Dict]:
        result = self._collection.get(include=["documents", "metadatas"])
        items: List[Dict] = []
        for index, doc_id in enumerate(result["ids"]):
            items.append(
                {
                    "id": doc_id,
                    "content": result["documents"][index],
                    "metadata": result["metadatas"][index],
                }
            )
        return items

    def delete(self, ids: List[str]) -> None:
        if ids:
            self._collection.delete(ids=ids)

    def count(self) -> int:
        return self._collection.count()
