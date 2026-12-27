"""
Security tests for PruneQuest Studio: host header validation,
CSRF origin protection, path traversal defenses, and token masking.
"""

from fastapi.testclient import TestClient
from prunequest.studio.server import create_app
from prunequest.studio.security.middleware import (
    CONTENT_SECURITY_POLICY,
    sanitize_sensitive_data,
    validate_safe_path,
)
import pytest


def test_untrusted_host_header_blocked():
    app = create_app(allowed_hosts={"127.0.0.1", "localhost"})
    client = TestClient(app)

    # Request with hostile host header
    res = client.get("/api/v1/health", headers={"Host": "malicious-site.com"})
    assert res.status_code == 403
    assert "Forbidden" in res.json()["error"]

    # Request with trusted host header
    res_valid = client.get("/api/v1/health", headers={"Host": "127.0.0.1:8765"})
    assert res_valid.status_code == 200


def test_cross_origin_mutating_request_blocked():
    app = create_app(allowed_hosts={"127.0.0.1", "localhost"})
    client = TestClient(app)

    # Cross-origin POST request from untrusted origin
    res = client.post(
        "/api/v1/models/inspect",
        json={"model_id": "test"},
        headers={"Origin": "https://attacker-evil-origin.com"},
    )
    assert res.status_code == 403
    assert "Forbidden" in res.json()["error"]


def test_safe_path_validation(tmp_path):
    root = tmp_path / "runs"
    child = root / "my-run"
    assert validate_safe_path(str(root), str(root)) == str(root)
    assert validate_safe_path(str(child), str(root)) == str(child)

    for outside in (tmp_path / "runs-other", tmp_path / "other"):
        with pytest.raises(ValueError, match="escapes authorized base"):
            validate_safe_path(str(outside), str(root))


def test_safe_path_resolves_symlinks_before_checking_ancestry(tmp_path):
    root = tmp_path / "runs"
    root.mkdir()
    outside = tmp_path / "other"
    outside.mkdir()
    alias = root / "alias"
    try:
        alias.symlink_to(outside, target_is_directory=True)
    except (NotImplementedError, OSError):
        pytest.skip("Directory symlinks are unavailable")
    with pytest.raises(ValueError, match="escapes authorized base"):
        validate_safe_path(str(alias / "record.json"), str(root))


def test_sensitive_data_sanitization():
    raw = {
        "model_id": "meta-llama/Llama-3.2-1B",
        "hf_token": "hf_secret_12345",
        "user_api_key": "secret_key_abc",
        "tokens_generated": 42,
        "nested": {"access_token": "bearer_999", "samples": 100},
    }
    cleaned = sanitize_sensitive_data(raw)
    assert cleaned["model_id"] == "meta-llama/Llama-3.2-1B"
    assert cleaned["hf_token"] == "[REDACTED]"
    assert cleaned["user_api_key"] == "[REDACTED]"
    assert cleaned["tokens_generated"] == 42
    assert cleaned["nested"]["access_token"] == "[REDACTED]"
    assert cleaned["nested"]["samples"] == 100


@pytest.mark.parametrize(
    ("configured", "authority"),
    [
        ("127.0.0.1", "127.0.0.1:8765"),
        ("::1", "[::1]:8765"),
        ("[::1]", "[0:0:0:0:0:0:0:1]"),
        ("localhost", "LOCALHOST:8765"),
    ],
)
def test_allowed_http_authority_for_host_and_origin(configured, authority):
    with TestClient(create_app(allowed_hosts={configured})) as client:
        response = client.get("/api/v1/health", headers={"Host": authority})
        assert response.status_code == 200
        # An empty request reaches request validation only after passing middleware.
        response = client.post(
            "/api/v1/models/inspect",
            headers={"Host": authority, "Origin": f"http://{authority}"},
            json={},
        )
        assert response.status_code == 422


def test_rejects_invalid_port_in_host_and_origin():
    with TestClient(create_app()) as client:
        assert client.get("/api/v1/health", headers={"Host": "[::1]:70000"}).status_code == 403
        assert client.post(
            "/api/v1/models/inspect", headers={"Origin": "http://[::1]:70000"}, json={}
        ).status_code == 403


def test_security_headers_include_offline_csp(tmp_path):
    # Check API, bundled SPA HTML, and fallback HTML emit the strict zero-CDN CSP.
    missing_static = tmp_path / "missing-static"
    with TestClient(create_app()) as client:
        for path in ("/api/v1/health", "/", "/favicon.svg"):
            res = client.get(path)
            assert res.status_code == 200
            assert res.headers["X-Content-Type-Options"] == "nosniff"
            assert res.headers["X-Frame-Options"] == "DENY"
            assert res.headers["Referrer-Policy"] == "same-origin"
            csp = res.headers["Content-Security-Policy"]
            assert csp == CONTENT_SECURITY_POLICY
            assert "default-src 'self'" in csp
            assert "script-src 'self'" in csp
            assert "connect-src 'self'" in csp
            assert "object-src 'none'" in csp
            assert "base-uri 'self'" in csp
            assert "frame-ancestors 'none'" in csp
            assert "form-action 'self'" in csp
            assert "unsafe-eval" not in csp
            assert "https://" not in csp
            assert "http://" not in csp

        # Unmatched docs subpaths return 404 and keep the strict Studio CSP.
        res_404 = client.get("/docs/missing")
        assert res_404.status_code == 404
        assert res_404.headers["Content-Security-Policy"] == CONTENT_SECURITY_POLICY

        # Built-in Swagger UI (/docs) gets a narrowly scoped CSP so FastAPI docs keep rendering.
        res_docs = client.get("/docs")
        assert res_docs.status_code == 200
        docs_csp = res_docs.headers["Content-Security-Policy"]
        assert "script-src 'self' 'unsafe-inline' https://cdn.jsdelivr.net" in docs_csp
        assert "style-src 'self' 'unsafe-inline' https://cdn.jsdelivr.net" in docs_csp
        assert "frame-ancestors 'none'" in docs_csp

    with TestClient(create_app(static_dir=str(missing_static))) as fallback_client:
        fallback = fallback_client.get("/")
        assert fallback.status_code == 200
        assert fallback.headers["Content-Security-Policy"] == CONTENT_SECURITY_POLICY
