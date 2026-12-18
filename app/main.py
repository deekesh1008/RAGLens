import json
import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException

from app.core.config import get_settings
from app.rag.answer import generate_answer, GroqUnavailableError
from app.rag.documents import load_documents, split_documents
from app.rag.vector_store import RagIndex
from app.schemas.api import (
    AskRequest,
    AskResponse,
    DocumentMetadata,
    IngestResponse,
)


logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("raglens")
settings = get_settings()

@asynccontextmanager
async def lifespan(application: FastAPI):
    if rag_index.load():
        logger.info("Loaded FAISS index")
    else:
        logger.warning("FAISS index not found; call /documents/ingest")
    yield


rag_index = RagIndex(settings.embedding_model, settings.vector_store_dir)

app = FastAPI(
    title=settings.app_name,
    description="Corporate Workspace RAG Answer Quality and Evaluation Lab",
    version=settings.app_version,
    lifespan=lifespan,
)


@app.get("/")
def home() -> dict:
    return {
        "name": "RAGLens",
        "description": "Corporate Workspace RAG Answer Quality and Evaluation Lab",
        "synthetic_documents": True,
        "health": "/health",
    }


@app.get("/health")
def health_check() -> dict:
    return {
        "status": "healthy",
        "index_loaded": rag_index.store is not None,
    }


@app.post("/documents/ingest", response_model=IngestResponse)
def ingest_documents() -> IngestResponse:
    documents = load_documents(settings.document_dir)
    if not documents:
        raise HTTPException(status_code=404, detail="No source documents found")
    chunks = split_documents(documents, settings.chunk_size, settings.chunk_overlap)
    try:
        count = rag_index.build(chunks)
    except Exception as exc:
        logger.exception("Index ingestion failed")
        raise HTTPException(status_code=500, detail="Document ingestion failed") from exc
    return IngestResponse(
        documents_loaded=len(documents),
        chunks_created=count,
        chunk_size=settings.chunk_size,
        chunk_overlap=settings.chunk_overlap,
        index_path=str(settings.vector_store_dir),
    )


@app.get("/documents", response_model=list[DocumentMetadata])
def list_documents() -> list[DocumentMetadata]:
    return [
        DocumentMetadata(**{
            "document_id": document.metadata["document_id"],
            "title": document.metadata["title"],
            "effective_date": document.metadata["effective_date"],
            "status": document.metadata["status"],
            "category": document.metadata["category"],
            "synthetic": True,
        })
        for document in load_documents(settings.document_dir)
    ]


@app.post("/ask", response_model=AskResponse)
def ask(request: AskRequest) -> AskResponse:
    if rag_index.store is None:
        raise HTTPException(status_code=503, detail="Vector index is not loaded")
    try:
        results = rag_index.similarity_search_with_score(request.question, settings.top_k)
        return generate_answer(
            settings,
            request.question,
            results,
            request.conversation_history,
        )
    except GroqUnavailableError as exc:
        detail = str(exc)
        if "limit" in detail.lower():
            raise HTTPException(status_code=429, detail=detail) from exc
        raise HTTPException(status_code=502, detail=detail) from exc
    except RuntimeError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except Exception as exc:
        logger.exception("RAG request failed")
        raise HTTPException(status_code=502, detail="Answer generation failed") from exc


@app.post("/evaluate")
def evaluate() -> dict:
    try:
        from evaluation.run_eval import run_experiment
        result = run_experiment(dataset_name="all")
        from evaluation.run_eval import write_aggregate
        write_aggregate([result])
        return result
    except Exception as exc:
        logger.exception("Evaluation run failed")
        raise HTTPException(status_code=502, detail="Evaluation could not run") from exc


@app.get("/results")
def get_results() -> dict:
    path = settings.evaluation_dir / "results.json"
    if not path.is_file():
        raise HTTPException(status_code=404, detail="No evaluation results found")
    return json.loads(path.read_text(encoding="utf-8"))

