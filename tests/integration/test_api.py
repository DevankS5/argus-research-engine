from __future__ import annotations

import time
from collections.abc import Iterator

import pytest
from fastapi.testclient import TestClient
from pydantic import SecretStr

from argus.api import create_app
from argus.api.app import build_container
from argus.core.config import Settings
from argus.runtime import Engine
from argus.storage import InMemoryRepository

pytestmark = pytest.mark.integration


def _client(settings: Settings) -> TestClient:
    container = build_container(
        settings, engine=Engine.from_settings(settings, configure=False), repo=InMemoryRepository()
    )
    return TestClient(create_app(settings, container=container))


@pytest.fixture
def client(settings: Settings) -> Iterator[TestClient]:
    with _client(settings) as c:
        yield c


def _wait_for(client: TestClient, run_id: str, timeout: float = 10.0) -> dict[str, object]:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        run = client.get(f"/v1/runs/{run_id}").json()
        if run["status"] in {"succeeded", "failed", "cancelled"}:
            return run
        time.sleep(0.02)
    raise AssertionError("run did not finish")


def test_health_and_metrics(client: TestClient) -> None:
    assert client.get("/healthz").json() == {"status": "ok"}
    assert client.get("/readyz").json()["status"] == "ready"
    assert client.get("/metrics").status_code == 200


def test_run_lifecycle(client: TestClient) -> None:
    created = client.post("/v1/runs", json={"topic": "speculative decoding inference latency"})
    assert created.status_code == 202
    run_id = created.json()["id"]
    assert created.headers["location"] == f"/v1/runs/{run_id}"
    assert created.headers["x-request-id"].startswith("req_")

    run = _wait_for(client, run_id)
    assert run["status"] == "succeeded", run
    assert run["usage"]["llm_calls"] > 0

    brief = client.get(f"/v1/briefs/{run['brief_id']}").json()
    assert brief["claims"]
    markdown = client.get(f"/v1/briefs/{run['brief_id']}/markdown").text
    assert markdown.startswith("# ")
    assert "## References" in markdown

    trace = client.get(f"/v1/runs/{run_id}/trace").json()
    assert any(span["name"] == "pipeline.run" for span in trace)

    events = client.get(f"/v1/runs/{run_id}/events").text
    assert "event: run.succeeded" in events

    listed = client.get("/v1/runs", params={"status": "succeeded"}).json()
    assert [r["id"] for r in listed] == [run_id]
    assert "argus_llm_calls_total" in client.get("/metrics").text


def test_validation_and_not_found(client: TestClient) -> None:
    assert client.post("/v1/runs", json={"topic": "x"}).status_code == 422
    missing = client.get("/v1/runs/run_nope")
    assert missing.status_code == 404
    assert missing.json()["error"] == "not_found"


def test_api_key_enforced_when_configured(settings: Settings) -> None:
    secured = settings.model_copy(
        update={"api": settings.api.model_copy(update={"api_keys": [SecretStr("s3cret")]})}
    )
    with _client(secured) as c:
        assert c.get("/v1/runs").status_code == 401
        assert c.get("/v1/runs", headers={"x-api-key": "wrong"}).status_code == 401
        assert c.get("/v1/runs", headers={"x-api-key": "s3cret"}).status_code == 200
        assert c.get("/healthz").status_code == 200  # ops routes stay open
