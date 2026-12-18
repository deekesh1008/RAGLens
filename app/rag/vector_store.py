from pathlib import Path

from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings


class RagIndex:
    def __init__(self, embedding_model: str, index_dir: Path):
        self.embedding_model = embedding_model
        self.index_dir = index_dir
        self.embeddings = HuggingFaceEmbeddings(model_name=embedding_model)
        self.store: FAISS | None = None

    def build(self, chunks) -> int:
        self.index_dir.mkdir(parents=True, exist_ok=True)
        self.store = FAISS.from_documents(chunks, self.embeddings)
        self.store.save_local(str(self.index_dir))
        return len(chunks)

    def load(self) -> bool:
        index_file = self.index_dir / "index.faiss"
        metadata_file = self.index_dir / "index.pkl"
        if not index_file.is_file() or not metadata_file.is_file():
            return False
        # FAISS index.pkl contains serialized metadata. Only load indexes created
        # locally from this trusted application data directory.
        self.store = FAISS.load_local(
            str(self.index_dir),
            self.embeddings,
            allow_dangerous_deserialization=True,
        )
        return True

    def similarity_search_with_score(self, query: str, k: int):
        if self.store is None:
            raise RuntimeError("Vector index is not loaded")
        return self.store.similarity_search_with_score(query, k=k)
