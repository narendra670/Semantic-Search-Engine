import os
from functools import lru_cache
from pathlib import Path

from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent.parent
load_dotenv(BASE_DIR / ".env")


@lru_cache(maxsize=1)
def get_settings() -> dict:
    return {
        "mongodb_uri": os.getenv("MONGODB_URI", ""),
        "mongodb_database": os.getenv("MONGODB_DATABASE", "semantic_search"),
        "model_name": os.getenv("EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2"),
        "chroma_dir": os.getenv("CHROMA_DIR", "./chroma_data"),
    }


def get_mongodb_uri() -> str:
    uri = get_settings()["mongodb_uri"]
    if not uri:
        raise RuntimeError("MONGODB_URI is not set. Check the .env file.")
    return uri
