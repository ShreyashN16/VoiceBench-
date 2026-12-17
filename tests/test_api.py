"""FastAPI integration tests for all VoiceBench endpoints."""

from __future__ import annotations

import json

from fastapi.testclient import TestClient

from backend.config import settings
from tests.conftest import make_trace


def test_full_api_workflow(client: TestClient) -> None:
    # 1. Health
    r_health = client.get("/health")
    assert r_health.status_code == 200
    assert r_health.json()["status"] == "ok"

    # 2. Upload traces
    t1 = make_trace("api_call_1", version="v1.2.0", expected_outcome="booked").model_dump(mode="json")
    t2 = make_trace("api_call_2", version="v1.3.0", expected_outcome="booked").model_dump(mode="json")
    payload = json.dumps(t1) + "\n" + json.dumps(t2)
    r_up = client.post("/api/traces/upload", content=payload)
    assert r_up.status_code == 201
    assert r_up.json()["ingested_count"] == 2

    # 3. List & Get Trace
    r_list = client.get("/api/traces")
    assert r_list.status_code == 200
    assert len(r_list.json()) == 2

    r_get = client.get("/api/traces/api_call_1")
    assert r_get.status_code == 200
    assert r_get.json()["call_id"] == "api_call_1"

    r_404 = client.get("/api/traces/nonexistent")
    assert r_404.status_code == 404

    # 4. Analysis & Summary
    r_ana = client.get("/api/traces/api_call_1/analysis")
    assert r_ana.status_code == 200
    assert r_ana.json()["evaluation"]["task_completed"] is True

    r_sum = client.get("/api/metrics/summary")
    assert r_sum.status_code == 200
    assert r_sum.json()["total_calls"] == 2

    # 5. Evaluations & Failures
    r_run = client.post("/api/evaluations/run", json={})
    assert r_run.status_code == 200
    assert len(r_run.json()) == 2

    r_evals = client.get("/api/evaluations")
    assert r_evals.status_code == 200
    assert len(r_evals.json()) == 2

    r_fail = client.get("/api/failures")
    assert r_fail.status_code == 200

    # 6. Benchmarks compare
    r_cmp = client.post(
        "/api/benchmarks/compare",
        json={"baseline_version": "v1.2.0", "candidate_version": "v1.3.0", "use_golden_dataset": True},
    )
    assert r_cmp.status_code == 200
    assert r_cmp.json()["baseline"]["case_count"] >= 15

    # 7. Audio analyze upload
    sample_wav = settings.sample_audio_dir / "sample_clean_appointment_call.wav"
    with sample_wav.open("rb") as f:
        r_aud = client.post(
            "/api/audio/analyze",
            files={"file": ("sample_clean_appointment_call.wav", f, "audio/wav")},
            data={"conversation_language": "en", "ingest_trace": "true"},
        )
    assert r_aud.status_code == 200
    assert r_aud.json()["turn_count"] >= 3
