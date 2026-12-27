
import asyncio
import logging
import os

from types import SimpleNamespace

from fastapi import FastAPI
from fastapi.testclient import TestClient
from pydantic import SecretStr

from agentproof.observability.context import (
    get_request_id,
    reset_request_id,
    set_request_id,
)
from agentproof.observability.langsmith import configure_langsmith
from agentproof.observability.middleware import RequestContextMiddleware
from agentproof.observability.timing import timed_node


def make_settings(
    enabled=False,
    api_key=None,
):
    return SimpleNamespace(
        langsmith_enabled=enabled,
        langsmith_api_key=api_key,
        langsmith_endpoint="https://api.smith.langchain.com",
        langsmith_project="agentproof-test",
    )


def test_request_context_can_be_set_and_reset():
    token = set_request_id("test-request-id")

    try:
        assert get_request_id() == "test-request-id"
    finally:
        reset_request_id(token)

    assert get_request_id() == "background"


def test_middleware_generates_request_id():
    app = FastAPI()
    app.add_middleware(RequestContextMiddleware)

    @app.get("/test")
    def test_endpoint():
        return {"status": "ok"}

    with TestClient(app) as client:
        response = client.get("/test")

    assert response.status_code == 200
    assert len(response.headers["x-request-id"]) == 36


def test_middleware_preserves_valid_request_id():
    app = FastAPI()
    app.add_middleware(RequestContextMiddleware)

    @app.get("/test")
    def test_endpoint():
        return {"status": "ok"}

    expected_id = "12345678-1234-5678-1234-567812345678"

    with TestClient(app) as client:
        response = client.get(
            "/test",
            headers={"X-Request-ID": expected_id},
        )

    assert response.status_code == 200
    assert response.headers["x-request-id"] == expected_id


def test_middleware_replaces_invalid_request_id():
    app = FastAPI()
    app.add_middleware(RequestContextMiddleware)

    @app.get("/test")
    def test_endpoint():
        return {"status": "ok"}

    with TestClient(app) as client:
        response = client.get(
            "/test",
            headers={"X-Request-ID": "not-a-valid-uuid"},
        )

    assert response.status_code == 200
    assert response.headers["x-request-id"] != "not-a-valid-uuid"


def test_timed_node_logs_success(caplog):
    def sample_node(state):
        return {"result": "success"}

    wrapped_node = timed_node("sample_node", sample_node)

    with caplog.at_level(logging.INFO):
        result = asyncio.run(wrapped_node({}))

    assert result == {"result": "success"}
    assert any(
        getattr(record, "event", None) == "graph_node_completed"
        for record in caplog.records
    )


def test_timed_node_logs_failure(caplog):
    def failing_node(state):
        raise ValueError("Test failure")

    wrapped_node = timed_node("failing_node", failing_node)

    with caplog.at_level(logging.ERROR):
        try:
            asyncio.run(wrapped_node({}))
            assert False, "Expected ValueError"
        except ValueError:
            pass

    assert any(
        getattr(record, "event", None) == "graph_node_failed"
        for record in caplog.records
    )


def test_langsmith_disabled_clears_stale_environment(monkeypatch):
    monkeypatch.setenv("LANGSMITH_TRACING", "true")
    monkeypatch.setenv("LANGSMITH_API_KEY", "stale-key")
    monkeypatch.setenv("LANGSMITH_ENDPOINT", "https://old.example.com")
    monkeypatch.setenv("LANGSMITH_PROJECT", "old-project")

    configure_langsmith(make_settings(enabled=False))

    assert os.environ["LANGSMITH_TRACING"] == "false"
    assert "LANGSMITH_API_KEY" not in os.environ
    assert "LANGSMITH_ENDPOINT" not in os.environ
    assert "LANGSMITH_PROJECT" not in os.environ


def test_langsmith_missing_key_stays_disabled(monkeypatch):
    monkeypatch.setenv("LANGSMITH_TRACING", "true")
    monkeypatch.setenv("LANGSMITH_API_KEY", "stale-key")

    configure_langsmith(make_settings(enabled=True, api_key=None))

    assert os.environ["LANGSMITH_TRACING"] == "false"
    assert "LANGSMITH_API_KEY" not in os.environ


def test_langsmith_enabled_with_key(monkeypatch):
    settings = make_settings(
        enabled=True,
        api_key=SecretStr("test-key"),
    )

    configure_langsmith(settings)

    assert os.environ["LANGSMITH_TRACING"] == "true"
    assert os.environ["LANGSMITH_API_KEY"] == "test-key"
    assert (
        os.environ["LANGSMITH_ENDPOINT"]
        == "https://api.smith.langchain.com"
    )
    assert os.environ["LANGSMITH_PROJECT"] == "agentproof-test"
