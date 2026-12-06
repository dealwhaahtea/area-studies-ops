from unittest.mock import MagicMock, patch

from fastapi.testclient import TestClient

from app.main import app


def test_health_loading() -> None:
    client = TestClient(app)
    resp = client.get("/health")
    assert resp.status_code == 200
    data = resp.json()
    assert data["status"] == "loading"
    assert "ram_used_mb" in data


def test_generate_with_mocked_llm() -> None:
    fake_llm = MagicMock()
    fake_llm.create_chat_completion.return_value = {
        "choices": [{"message": {"content": "بغداد تأسست عام 762م."}}],
        "usage": {"completion_tokens": 8},
    }
    with patch("app.main.llm_instance", fake_llm):
        client = TestClient(app)
        resp = client.post("/generate", json={"prompt": "متى تأسست بغداد؟"})
        assert resp.status_code == 200
        body = resp.json()
        assert body["answer"] == "بغداد تأسست عام 762م."
        assert body["completion_tokens"] == 8
        assert body["tokens_per_sec"] >= 0.0


def test_metrics_endpoint() -> None:
    client = TestClient(app)
    resp = client.get("/metrics")
    assert resp.status_code == 200
    assert "http_requests_total" in resp.text


def test_generate_validation_error_on_empty_prompt() -> None:
    client = TestClient(app)
    resp = client.post("/generate", json={"prompt": "", "temperature": 5.0})
    assert resp.status_code == 422
