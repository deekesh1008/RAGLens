from functools import lru_cache
from pathlib import Path

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


PROJECT_ROOT = Path(__file__).resolve().parents[2]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=PROJECT_ROOT / ".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    app_name: str = "RAGLens"
    app_version: str = "1.0.0"
    groq_api_key: str = ""
    groq_model: str = "qwen/qwen3.8-27b"
    embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2"
    chunk_size: int = Field(default=500, ge=100, le=4000)
    chunk_overlap: int = Field(default=100, ge=0)
    top_k: int = Field(default=5, ge=1, le=20)
    document_dir: Path = PROJECT_ROOT / "documents"
    vector_store_dir: Path = PROJECT_ROOT / "vector_store"
    evaluation_dir: Path = PROJECT_ROOT / "evaluation"
    api_timeout_seconds: float = Field(default=30.0, gt=0)

    @field_validator("chunk_overlap")
    @classmethod
    def overlap_must_be_below_chunk_size(cls, value: int, info) -> int:
        chunk_size = info.data.get("chunk_size", 500)
        if value >= chunk_size:
            raise ValueError("chunk_overlap must be smaller than chunk_size")
        return value


@lru_cache
def get_settings() -> Settings:
    return Settings()
