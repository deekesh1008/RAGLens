import re
from pathlib import Path
from typing import Iterable

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter


def normalize_text(text: str) -> str:
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def load_documents(document_dir: Path) -> list[Document]:
    documents: list[Document] = []
    for path in sorted(document_dir.glob("*")):
        if path.suffix.lower() not in {".txt", ".md"}:
            continue
        text = normalize_text(path.read_text(encoding="utf-8"))
        metadata = parse_metadata(text, path)
        documents.append(Document(page_content=text, metadata=metadata))
    return documents


def parse_metadata(text: str, path: Path) -> dict:
    def field(name: str, default: str) -> str:
        match = re.search(rf"(?im)^{re.escape(name)}:\s*(.+?)\s*$", text)
        return match.group(1).strip() if match else default

    document_id = field("Document ID", path.stem)
    return {
        "document_id": document_id,
        "title": field("Title", path.stem.replace("-", " ").title()),
        "effective_date": field("Effective Date", "2025-01-01"),
        "status": field("Status", "Active"),
        "category": field("Category", "General"),
        "source": path.name,
        "synthetic": True,
    }


def split_documents(
    documents: Iterable[Document],
    chunk_size: int,
    chunk_overlap: int,
) -> list[Document]:
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", ". ", " ", ""],
        length_function=len,
    )
    return splitter.split_documents(list(documents))
