"""Integration tests for the FastAPI service endpoints."""

from pathlib import Path

from fastapi.testclient import TestClient

from src.api.main import create_app
from src.config import Settings
from src.ragops.data_manager import save_manifest


def test_api_health_ready_ask_metrics_and_ingest_guard(
    tmp_path: Path, seeded_store, mock_generator, metrics_registry
):
    manifest_path = tmp_path / "manifest.json"
    save_manifest(manifest_path, {"dataset_version": "v1.1.0", "active_docs": {}})
    settings = Settings(
        manifest_path=manifest_path,
        chroma_dir=tmp_path / "chroma",
        traces_path=tmp_path / "traces.jsonl",
        query_log_path=tmp_path / "traces.jsonl",
        mock_llm=True,
        min_similarity=0.10,
        allow_api_ingest=False,
    )
    app = create_app(
        settings,
        vector_store=seeded_store,
        generator=mock_generator,
        metrics=metrics_registry,
    )

    with TestClient(app) as client:
        assert client.get("/").status_code == 200
        assert client.get("/health").status_code == 200
        ready_res = client.get("/ready")
        assert ready_res.status_code == 200
        assert ready_res.json()["active_chunks"] == 3

        ask_res = client.post("/ask", json={"question": "What are the three layers in the architecture?"})
        assert ask_res.status_code == 200
        body = ask_res.json()
        assert body["abstained"] is False
        assert body["trace_id"]
        assert "X-Request-ID" in ask_res.headers

        # API ingest disabled when ALLOW_API_INGEST=false (K8s sole-writer guarantee)
        ingest_res = client.post("/ingest", json={"force": False})
        assert ingest_res.status_code == 403

        metrics_res = client.get("/metrics")
        assert metrics_res.status_code == 200
        assert metrics_res.json()["total_requests"] == 1
