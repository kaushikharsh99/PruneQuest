import threading
from unittest.mock import Mock

import pytest

from prunequest.studio import launcher, server


@pytest.mark.parametrize(
    ("host", "url_host"),
    [("::1", "[::1]"), ("127.0.0.1", "127.0.0.1"), ("localhost", "localhost")],
)
def test_studio_launch_formats_url_and_preserves_socket_host(monkeypatch, host, url_host):
    import uvicorn

    port = 8765
    url = f"http://{url_host}:{port}"
    browser = Mock()
    ready = Mock(return_value=True)
    config = Mock()
    print_panel = Mock()
    monkeypatch.setattr(launcher, "check_studio_dependencies", lambda: True)
    monkeypatch.setattr(launcher, "wait_for_server_ready", ready)
    monkeypatch.setattr(launcher.time, "sleep", Mock())
    monkeypatch.setattr(launcher.webbrowser, "open", browser)
    monkeypatch.setattr(launcher.console, "print", print_panel)
    monkeypatch.setattr(threading, "Thread", lambda target, daemon: Mock(start=target))
    monkeypatch.setattr(server, "create_app", Mock())
    monkeypatch.setattr(uvicorn, "Config", config)
    monkeypatch.setattr(uvicorn, "Server", Mock())

    launcher.launch_studio(host=host, port=port)

    browser.assert_called_once_with(url)
    ready.assert_called_once_with(host, port)
    assert config.call_args.kwargs["host"] == host
    assert url in print_panel.call_args.args[0].renderable
