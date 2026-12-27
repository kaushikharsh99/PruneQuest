"""Offline tests for /api/v1/system and /api/v1/system/diagnostics (#240)."""

from __future__ import annotations

from fastapi.testclient import TestClient
import pytest

from prunequest import __version__
from prunequest.studio.api import routes_system
from prunequest.studio.server import create_app


def test_system_info_and_diagnostics_do_not_leak_hf_token(monkeypatch: pytest.MonkeyPatch):
    secret = "hf_supersecret_token_value_123456"
    monkeypatch.setenv("HF_TOKEN", secret)
    monkeypatch.setattr(routes_system, "_fetch_latest_pypi_version", lambda: "9.9.9")

    with TestClient(create_app()) as client:
        sys_res = client.get("/api/v1/system")
        assert sys_res.status_code == 200
        assert secret not in sys_res.text
        body = sys_res.json()
        assert body["prunequest_version"] == __version__
        assert set(body["optional_extras"].keys()) == {"eval", "recovery", "quantization", "llama.cpp"}
        assert body["hf_auth"]["logged_in"] is True
        assert body["hf_auth"]["source"] == "HF_TOKEN"
        assert "runs_root" in body

        diag_res = client.get("/api/v1/system/diagnostics?check_updates=true")
        assert diag_res.status_code == 200
        diag = diag_res.json()
        assert diag["checked_updates"] is True
        assert diag["latest_version"] == "9.9.9"
        assert diag["update_available"] is True
        assert secret not in diag_res.text
