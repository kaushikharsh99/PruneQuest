"""API tests for Studio recipe gallery endpoint."""

from fastapi.testclient import TestClient

from prunequest.studio.server import create_app


def test_models_recipes_endpoint_returns_and_filters_recipes():
    client = TestClient(create_app())

    res = client.get("/api/v1/models/recipes")
    assert res.status_code == 200
    recipes = res.json()
    assert len(recipes) >= 5
    assert any(r["id"] == "qwen25-0.5b-quick-gsm8k" for r in recipes)

    filtered = client.get("/api/v1/models/recipes", params={"family": "llama", "max_vram_gb": 5.0})
    assert filtered.status_code == 200
    body = filtered.json()
    assert body
    assert all(r["family"] == "llama" and r["estimated_min_vram_gb"] <= 5.0 for r in body)
