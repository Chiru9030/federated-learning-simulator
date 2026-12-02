from __future__ import annotations

from fastapi.testclient import TestClient

from app.api import create_app
from app.config import Settings
from app.fedavg import run_fedavg_simulation
from app.storage import FLStore


def _build_settings(tmp_path) -> Settings:
    return Settings(
        host="127.0.0.1",
        port=8000,
        data_dir=str(tmp_path),
        fl_api_key="test-fl-coordinator-key-32-chars",
        session_secret="test-fl-hmac-secret-32-chars!!!",
        default_nodes=5,
        default_rounds=8,
        rate_limit_rpm=120,
        log_level="WARNING",
        app_base_url="",
    )


def test_fedavg_convergence_improves_global_accuracy():
    res = run_fedavg_simulation(num_nodes=5, rounds=8, local_epochs=3, dp_noise=0.01)
    assert len(res["round_history"]) == 8
    assert res["final_accuracy"] >= 82.0
    assert res["final_loss"] < res["round_history"][0]["global_loss"]


def test_federated_api_auth_simulation_and_sqlite_durability(tmp_path):
    cfg = _build_settings(tmp_path)
    app = create_app(cfg)
    client = TestClient(app)

    h = client.get("/readyz")
    assert h.status_code == 200
    assert h.headers["x-frame-options"] == "DENY"
    assert h.headers["x-content-type-options"] == "nosniff"

    assert client.get("/api/simulations").status_code == 401

    auth = client.post("/api/auth/session", json={"api_key": cfg.fl_api_key})
    assert auth.status_code == 200
    headers = {"Authorization": f"Bearer {auth.json()['token']}"}

    sim = client.post(
        "/api/simulations",
        headers=headers,
        json={"num_nodes": 5, "rounds": 6, "local_epochs": 3, "dp_noise": 0.02},
    )
    assert sim.status_code == 201
    assert sim.json()["final_accuracy"] >= 80.0

    app.state.store.close()
    reopened = FLStore(str(tmp_path))
    assert len(reopened.list_runs()) == 1
    reopened.close()
