from unittest.mock import MagicMock, patch

from fastapi.testclient import TestClient

from app.engine import InferenceResult
from app.main import app


def test_health_loading() -> None:
    client = TestClient(app)
    resp = client.get("/health")
    assert resp.status_code == 200
    data = resp.json()
    assert data["status"] == "loading"
    assert "ram_used_mb" in data


def test_generate_with_mocked_engine() -> None:
    fake_engine = MagicMock()
    fake_engine.generate.return_value = InferenceResult(
        model_name="test-model.gguf",
        answer="بغداد تأسست عام 762م.",
        prompt_tokens=10,
        completion_tokens=8,
        latency_sec=0.5,
        end_to_end_tps=16.0,
    )
    with patch("app.main.engine", fake_engine):
        client = TestClient(app)
        resp = client.post("/generate", json={"prompt": "متى تأسست بغداد؟"})
        assert resp.status_code == 200
        body = resp.json()
        assert body["model"] == "test-model.gguf"
        assert body["answer"] == "بغداد تأسست عام 762م."
        assert body["completion_tokens"] == 8
        assert body["tokens_per_sec"] == 16.0


def test_metrics_endpoint() -> None:
    client = TestClient(app)
    resp = client.get("/metrics")
    assert resp.status_code == 200
    assert "http_requests_total" in resp.text


def test_generate_validation_error_on_empty_prompt() -> None:
    client = TestClient(app)
    resp = client.post("/generate", json={"prompt": "", "temperature": 5.0})
    assert resp.status_code == 422


def test_internal_error_hides_stacktrace(monkeypatch: object) -> None:
    """CWE-209: internal paths and exception details must not leak to clients."""
    from unittest.mock import MagicMock

    import pytest
    from fastapi.testclient import TestClient

    import app.main as main_mod

    assert isinstance(monkeypatch, pytest.MonkeyPatch)
    broken_engine = MagicMock()
    broken_engine.generate.side_effect = RuntimeError(
        "/opt/area-studies-ops/secret_internal_path"
    )
    monkeypatch.setattr(main_mod, "engine", broken_engine)

    client = TestClient(main_mod.app, raise_server_exceptions=False)
    resp = client.post("/generate", json={"prompt": "test prompt"})
    assert resp.status_code == 500
    assert resp.json() == {"detail": "Internal inference error"}
    assert "/opt/" not in resp.text


def test_engine_busy_returns_429(monkeypatch: object) -> None:
    import pytest

    import app.main as main_mod
    from app.engine import EngineBusyError

    assert isinstance(monkeypatch, pytest.MonkeyPatch)
    busy_engine = MagicMock()
    busy_engine.generate.side_effect = EngineBusyError("busy")
    monkeypatch.setattr(main_mod, "engine", busy_engine)

    client = TestClient(main_mod.app)
    resp = client.post("/generate", json={"prompt": "hello"})
    assert resp.status_code == 429
