from app.rag.answer import infer_citations, normalize_citations
from app.schemas.api import AskRequest, AskResponse


def test_normalize_doc_prefixed_citation():
    answer, citations = normalize_citations(
        "Annual leave is 20 days [DOC-POL-002].",
        ["POL-002"],
    )
    assert citations == ["POL-002"]
    assert "[POL-002]" in answer
    assert "[DOC-POL-002]" not in answer


def test_invalid_citation_is_removed():
    answer, citations = normalize_citations(
        "This claim is unsupported [POL-999].",
        ["POL-002"],
    )
    assert citations == []
    assert "[POL-999]" not in answer


def test_inferred_citation_uses_retrieved_documents():
    class Document:
        metadata = {"document_id": "POL-002"}
        page_content = "Annual leave is 20 paid days."

    answer = "Annual leave provides 20 paid days."
    assert infer_citations(answer, [(Document(), 0.1)]) == ["POL-002"]


def test_chat_request_accepts_limited_conversation_history():
    request = AskRequest(
        question="How many days are carried forward?",
        conversation_history=[
            {"role": "user", "content": "What is annual leave?"},
            {"role": "assistant", "content": "It provides 20 paid days."},
        ],
    )
    assert len(request.conversation_history) == 2


def test_chat_response_includes_valid_citation_fields():
    response = AskResponse(
        question="What is annual leave?",
        answer="Full-time employees receive 20 days [POL-002].",
        citations=["POL-002"],
        retrieved_document_ids=["POL-002"],
    )
    assert response.citations == ["POL-002"]
