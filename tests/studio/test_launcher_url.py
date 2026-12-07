import json
import os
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


def test_studio_reload_uses_uvicorn_supervisor_and_preserves_settings(monkeypatch, tmp_path):
    import uvicorn

    static_dir = str(tmp_path / "custom-static")
    previous_static_dir = "previous-static"
    previous_allowed_hosts = '["previous-host"]'
    monkeypatch.setenv(launcher._RELOAD_STATIC_DIR_ENV, previous_static_dir)
    monkeypatch.setenv(launcher._RELOAD_ALLOWED_HOSTS_ENV, previous_allowed_hosts)
    run = Mock()
    monkeypatch.setattr(launcher, "check_studio_dependencies", lambda: True)
    monkeypatch.setattr(launcher.console, "print", Mock())
    monkeypatch.setattr(uvicorn, "run", run)

    def assert_settings_during_supervision(*args, **kwargs):
        assert os.environ[launcher._RELOAD_STATIC_DIR_ENV] == static_dir
        assert set(json.loads(os.environ[launcher._RELOAD_ALLOWED_HOSTS_ENV])) == {
            "127.0.0.1",
            "[::1]",
            "localhost",
        }

    run.side_effect = assert_settings_during_supervision
    launcher.launch_studio(
        host="localhost",
        port=9000,
        no_browser=True,
        reload=True,
        static_dir=static_dir,
    )

    run.assert_called_once_with(
        "prunequest.studio.launcher:_create_reload_app",
        host="localhost",
        port=9000,
        log_level="info",
        reload=True,
        reload_dirs=[os.path.dirname(os.path.dirname(os.path.abspath(launcher.__file__)))],
        factory=True,
    )
    assert os.environ[launcher._RELOAD_STATIC_DIR_ENV] == previous_static_dir
    assert os.environ[launcher._RELOAD_ALLOWED_HOSTS_ENV] == previous_allowed_hosts


def test_studio_reload_app_factory_uses_inherited_settings(monkeypatch, tmp_path):
    static_dir = str(tmp_path / "custom-static")
    allowed_hosts = {"127.0.0.1", "custom.example"}
    create_app = Mock(return_value=object())
    monkeypatch.setenv(launcher._RELOAD_STATIC_DIR_ENV, static_dir)
    monkeypatch.setenv(launcher._RELOAD_ALLOWED_HOSTS_ENV, json.dumps(sorted(allowed_hosts)))
    monkeypatch.setattr(server, "create_app", create_app)

    result = launcher._create_reload_app()

    assert result is create_app.return_value
    create_app.assert_called_once_with(static_dir=static_dir, allowed_hosts=allowed_hosts)
