from pathlib import Path

from app.core.config import Settings
from app.rag.documents import load_documents, normalize_text, split_documents


def test_settings_load_defaults():
    settings = Settings(groq_api_key="")
    assert settings.chunk_size == 500
    assert settings.chunk_overlap == 100
    assert settings.top_k == 5


def test_normalization():
    assert normalize_text("hello\r\n\r\nworld") == "hello\n\nworld"


def test_document_loading_preserves_metadata():
    documents = load_documents(Path("documents"))
    assert len(documents) >= 25
    assert all(document.metadata["document_id"].startswith("POL-") for document in documents)
    assert all(document.metadata["synthetic"] is True for document in documents)


def test_chunking_preserves_metadata():
    documents = load_documents(Path("documents"))
    chunks = split_documents(documents, 500, 100)
    assert chunks
    assert all("document_id" in chunk.metadata for chunk in chunks)
