import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List

from utils.text_processor import chunk_text

try:
    from pypdf import PdfReader
except ImportError:  # pragma: no cover - pypdf is an optional runtime dependency
    PdfReader = None


@dataclass
class Document:
    id: str
    content: str
    source: str
    metadata: Dict = field(default_factory=dict)


class DocumentLoader:
    SUPPORTED_EXTENSIONS = {".pdf", ".md", ".markdown", ".txt"}

    def __init__(self, chunk_size: int = 500, chunk_overlap: int = 50):
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap

    def load(self, path: str) -> List[Document]:
        path = Path(path)
        if not path.exists():
            raise FileNotFoundError(f"Path does not exist: {path}")
        if path.is_dir():
            return self.load_directory(path)
        return self.load_file(path)

    def load_directory(self, directory: Path) -> List[Document]:
        documents: List[Document] = []
        for file_path in sorted(directory.rglob("*")):
            if file_path.is_file() and file_path.suffix.lower() in self.SUPPORTED_EXTENSIONS:
                documents.extend(self.load_file(file_path))
        return documents

    def load_file(self, file_path: Path) -> List[Document]:
        file_path = Path(file_path)
        extension = file_path.suffix.lower()
        if extension == ".pdf":
            text = self._load_pdf(file_path)
        elif extension in (".md", ".markdown"):
            text = self._load_markdown(file_path)
        elif extension == ".txt":
            text = self._load_txt(file_path)
        else:
            raise ValueError(f"Unsupported file type: {extension}")

        if not text.strip():
            return []

        chunks = chunk_text(text, chunk_size=self.chunk_size, chunk_overlap=self.chunk_overlap)
        documents: List[Document] = []
        for index, chunk in enumerate(chunks):
            metadata = {
                "source": str(file_path),
                "file_type": extension.lstrip("."),
                "chunk_index": index,
                "total_chunks": len(chunks),
            }
            documents.append(
                Document(
                    id=f"{file_path.stem}_{index}",
                    content=chunk,
                    source=str(file_path),
                    metadata=metadata,
                )
            )
        return documents

    def _load_pdf(self, file_path: Path) -> str:
        if PdfReader is None:
            raise ImportError("pypdf is required to load PDF files")
        reader = PdfReader(str(file_path))
        pages = [page.extract_text() or "" for page in reader.pages]
        return "\n".join(pages)

    def _load_markdown(self, file_path: Path) -> str:
        text = file_path.read_text(encoding="utf-8", errors="ignore")
        text = re.sub(r"!\[.*?\]\(.*?\)", "", text)
        text = re.sub(r"\[.*?\]\(.*?\)", "", text)
        text = re.sub(r"#{1,6}\s*", "", text)
        return text

    def _load_txt(self, file_path: Path) -> str:
        return file_path.read_text(encoding="utf-8", errors="ignore")
