from pydantic import BaseModel, Field


class ConversationMessage(BaseModel):
    role: str = Field(pattern="^(user|assistant)$")
    content: str = Field(min_length=1, max_length=3000)


class AskRequest(BaseModel):
    question: str = Field(min_length=3, max_length=1000)
    conversation_history: list[ConversationMessage] = Field(default_factory=list, max_length=12)
class AskResponse(BaseModel):
    question: str
    answer: str
    citations: list[str] = Field(default_factory=list)
    retrieved_document_ids: list[str] = Field(default_factory=list)


class IngestResponse(BaseModel):
    documents_loaded: int
    chunks_created: int
    chunk_size: int
    chunk_overlap: int
    index_path: str


class DocumentMetadata(BaseModel):
    document_id: str
    title: str
    effective_date: str
    status: str
    category: str
    synthetic: bool = True


