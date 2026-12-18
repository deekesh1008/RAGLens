from fastapi.testclient import TestClient

from app.main import app


client = TestClient(app)


def test_root_and_health():
    assert client.get("/").status_code == 200
    health = client.get("/health")
    assert health.status_code == 200
    assert "status" in health.json()


def test_invalid_ask_request_is_validated():
    response = client.post("/ask", json={"question": "a"})
    assert response.status_code == 422


def test_missing_index_returns_service_unavailable():
    from app.main import rag_index
    rag_index.store = None
    response = client.post("/ask", json={"question": "What are annual leave rules?"})
    assert response.status_code == 503
