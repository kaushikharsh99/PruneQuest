"""
Tests for fail-closed Cloudflare HTTPS quick tunnel (--secure) and
PRUNEQUEST_STUDIO_PROXY_HOSTS reverse-proxy allowlist support (#233).
"""

import io
import subprocess
from unittest.mock import Mock

import pytest
from fastapi.testclient import TestClient

from prunequest.studio import launcher, server, tunnel
from prunequest.studio.security.middleware import parse_proxy_hosts
from prunequest.studio.server import create_app


def test_parse_proxy_hosts_accepts_exact_hosts_and_rejects_wildcards_and_paths():
    raw = (
        "Studio.Example.COM, https://tunnel.example.org:8443/ "
        "http://internal.local:9000 "
        "[::1]:8765 "
        "* *.example.com https://*.bad.com "
        "https://evil.com/path https://evil.com?x=1 https://evil.com#frag "
        "user:pass@host.example.com https://[bad-ipv6 "
        "studio.example.com:70000"
    )
    assert parse_proxy_hosts(raw) == {
        "studio.example.com",
        "tunnel.example.org",
        "internal.local",
        "::1",
    }


def test_middleware_reads_proxy_hosts_env_and_blocks_unlisted_hosts(monkeypatch):
    monkeypatch.setenv(
        "PRUNEQUEST_STUDIO_PROXY_HOSTS",
        "studio.myproxy.example, https://edge.myproxy.example:443, *.evil.example",
    )
    with TestClient(create_app(allowed_hosts={"127.0.0.1", "localhost"})) as client:
        assert client.get("/api/v1/health", headers={"Host": "studio.myproxy.example"}).status_code == 200
        assert client.get("/api/v1/health", headers={"Host": "edge.myproxy.example:443"}).status_code == 200
        res_post = client.post(
            "/api/v1/models/inspect",
            headers={
                "Host": "studio.myproxy.example",
                "Origin": "https://studio.myproxy.example",
            },
            json={},
        )
        # Reaches FastAPI schema validation only after middleware allows Host + Origin.
        assert res_post.status_code == 422

        assert client.get("/api/v1/health", headers={"Host": "sub.evil.example"}).status_code == 403
        assert client.get("/api/v1/health", headers={"Host": "other.example"}).status_code == 403


def test_quick_tunnel_fails_closed_when_cloudflared_missing(monkeypatch):
    monkeypatch.setattr(tunnel, "find_cloudflared", lambda: None)
    qt = tunnel.CloudflareQuickTunnel("http://127.0.0.1:8765")
    with pytest.raises(tunnel.TunnelError, match="cloudflared") as exc:
        qt.start()
    assert "brew install cloudflared" in str(exc.value)
    assert "winget install" in str(exc.value)


def test_quick_tunnel_parses_url_and_stops_cleanly(monkeypatch):
    fake_proc = Mock()
    fake_proc.stdout = io.StringIO(
        "2026-12-27T00:00:00Z INF Requesting new quick Tunnel\n"
        "2026-12-27T00:00:01Z INF |  https://Demo-PruneQuest-123.trycloudflare.com  |\n"
    )
    fake_proc.poll.return_value = None
    fake_proc.returncode = None

    monkeypatch.setattr(tunnel.subprocess, "Popen", lambda *args, **kwargs: fake_proc)
    qt = tunnel.CloudflareQuickTunnel("http://127.0.0.1:8765", cloudflared_bin="/usr/bin/cloudflared")
    url = qt.start()
    assert url == "https://demo-prunequest-123.trycloudflare.com"
    assert qt.hostname == "demo-prunequest-123.trycloudflare.com"

    qt.stop()
    fake_proc.terminate.assert_called_once()
    fake_proc.wait.assert_called_once_with(timeout=5.0)


def test_quick_tunnel_early_exit_raises_tunnel_error_with_tail(monkeypatch):
    fake_proc = Mock()
    fake_proc.stdout = io.StringIO("ERR failed to connect to Cloudflare edge\n")
    fake_proc.poll.return_value = 1
    fake_proc.returncode = 1

    monkeypatch.setattr(tunnel.subprocess, "Popen", lambda *args, **kwargs: fake_proc)
    qt = tunnel.CloudflareQuickTunnel("http://127.0.0.1:8765", cloudflared_bin="/usr/bin/cloudflared")
    with pytest.raises(tunnel.TunnelError, match="exited before providing a tunnel URL"):
        qt.start()


def test_quick_tunnel_timeout_kills_process_and_raises(monkeypatch):
    fake_proc = Mock()
    fake_proc.stdout = io.StringIO("still connecting...\n")
    fake_proc.poll.return_value = None
    fake_proc.wait.side_effect = [subprocess.TimeoutExpired("cloudflared", 5.0), 0]

    monkeypatch.setattr(tunnel.subprocess, "Popen", lambda *args, **kwargs: fake_proc)
    qt = tunnel.CloudflareQuickTunnel(
        "http://127.0.0.1:8765",
        timeout_sec=0.15,
        cloudflared_bin="/usr/bin/cloudflared",
    )
    with pytest.raises(tunnel.TunnelError, match="Timed out"):
        qt.start()
    fake_proc.terminate.assert_called_once()
    fake_proc.kill.assert_called_once()


def test_launch_studio_rejects_secure_with_non_loopback_host(monkeypatch):
    monkeypatch.setattr(launcher, "check_studio_dependencies", lambda: True)
    monkeypatch.setattr(launcher.console, "print", Mock())
    with pytest.raises(SystemExit) as exc:
        launcher.launch_studio(host="0.0.0.0", port=8765, no_browser=True, allow_remote=True, secure=True)
    assert exc.value.code == 2


def test_launch_studio_secure_fails_closed_without_starting_server(monkeypatch):
    import uvicorn

    class FailingTunnel:
        def __init__(self, local_url):
            self.local_url = local_url

        def start(self):
            raise tunnel.TunnelError("cloudflared missing")

    create_app_mock = Mock()
    server_mock = Mock()
    monkeypatch.setattr(launcher, "check_studio_dependencies", lambda: True)
    monkeypatch.setattr(launcher.console, "print", Mock())
    monkeypatch.setattr(tunnel, "CloudflareQuickTunnel", FailingTunnel)
    monkeypatch.setattr(server, "create_app", create_app_mock)
    monkeypatch.setattr(uvicorn, "Server", server_mock)

    with pytest.raises(SystemExit) as exc:
        launcher.launch_studio(host="127.0.0.1", port=8765, no_browser=True, secure=True)
    assert exc.value.code == 1
    create_app_mock.assert_not_called()
    server_mock.assert_not_called()


def test_launch_studio_secure_allows_tunnel_and_proxy_hosts_and_stops_in_finally(monkeypatch):
    import uvicorn

    stopped = Mock()

    class FakeTunnel:
        def __init__(self, local_url):
            self.local_url = local_url
            self.hostname = "secure-demo.trycloudflare.com"

        def start(self):
            return "https://secure-demo.trycloudflare.com"

        def stop(self):
            stopped()

    create_app_mock = Mock()
    server_instance = Mock()
    server_instance.run.side_effect = RuntimeError("simulated server crash")
    print_mock = Mock()

    monkeypatch.setenv("PRUNEQUEST_STUDIO_PROXY_HOSTS", "reverse.example.com")
    monkeypatch.setattr(launcher, "check_studio_dependencies", lambda: True)
    monkeypatch.setattr(launcher.console, "print", print_mock)
    monkeypatch.setattr(tunnel, "CloudflareQuickTunnel", FakeTunnel)
    monkeypatch.setattr(server, "create_app", create_app_mock)
    monkeypatch.setattr(uvicorn, "Config", Mock())
    monkeypatch.setattr(uvicorn, "Server", Mock(return_value=server_instance))

    with pytest.raises(RuntimeError, match="simulated server crash"):
        launcher.launch_studio(host="127.0.0.1", port=8765, no_browser=True, secure=True)

    allowed_hosts = create_app_mock.call_args.kwargs["allowed_hosts"]
    assert "secure-demo.trycloudflare.com" in allowed_hosts
    assert "reverse.example.com" in allowed_hosts
    panel_text = print_mock.call_args.args[0].renderable
    assert "https://secure-demo.trycloudflare.com" in panel_text
    assert "no built-in user auth" in panel_text
    stopped.assert_called_once()
