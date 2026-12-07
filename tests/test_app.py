"""Integration tests for the FastAPI endpoints and in-memory restock workflow."""
from __future__ import annotations

from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app.main import DATA_DIR, app


def test_api_health_and_light_ui():
    with TestClient(app) as client:
        res = client.get("/api/health")
        assert res.status_code == 200
        assert res.json()["status"] == "ok"

        home = client.get("/")
        assert home.status_code == 200
        assert "Nimbus Mart" in home.text
        assert 'content="light"' in home.text


def test_api_scan_restock_and_inspect_flow():
    if not (DATA_DIR / "labels.json").exists():
        pytest.skip("run: python data/generate.py --me <your invitation email>")

    with TestClient(app) as client:
        # 1. Run a sample scan of 12 bays
        scan = client.post("/api/scans/run", json={"split": "sample"})
        assert scan.status_code == 200
        payload = scan.json()
        assert payload["image_count"] == 12
        assert payload["avg_ms_per_photo"] < 500.0

        # 2. Fetch restock queue and toggle first task
        q = client.get("/api/restock?status=pending").json()
        if q["total"] > 0:
            task_id = q["items"][0]["id"]
            patched = client.patch(f"/api/restock/{task_id}", json={"status": "restocked"})
            assert patched.status_code == 200
            assert patched.json()["status"] == "restocked"

        # 3. Export plain-text restock.txt
        txt = client.get("/api/restock?format=txt")
        assert txt.status_code == 200

        # 4. Inspect a single bay
        bay = client.get("/api/shelves/shelf_0001.jpg")
        assert bay.status_code == 200
        bay_data = bay.json()
        assert bay_data["image_name"] == "shelf_0001.jpg"
        assert len(bay_data["detections"]) > 0
