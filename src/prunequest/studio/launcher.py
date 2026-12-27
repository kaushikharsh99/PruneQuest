"""
Studio launcher and server lifecycle management for PruneQuest Studio.
Handles dependency checking, port discovery, readiness polling,
and automatic browser opening.
"""

from ipaddress import ip_address
import json
import os
import socket
import sys
import time
import webbrowser
from typing import Optional
from rich.console import Console
from rich.panel import Panel

console = Console()
_RELOAD_STATIC_DIR_ENV = "PRUNEQUEST_STUDIO_RELOAD_STATIC_DIR"
_RELOAD_ALLOWED_HOSTS_ENV = "PRUNEQUEST_STUDIO_RELOAD_ALLOWED_HOSTS"


def check_studio_dependencies() -> bool:
    """Verifies that web-server dependencies (fastapi, uvicorn, sse-starlette) are present."""
    missing = []
    for pkg in ("fastapi", "uvicorn", "sse_starlette"):
        try:
            __import__(pkg)
        except ImportError:
            missing.append(pkg)
    return len(missing) == 0


def find_available_port(start_port: int = 8765, max_attempts: int = 50) -> int:
    """Finds an available TCP port starting from start_port."""
    for port in range(start_port, start_port + max_attempts):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            try:
                sock.bind(("127.0.0.1", port))
                return port
            except OSError:
                continue
    raise RuntimeError(f"Could not find an available port in range {start_port}-{start_port + max_attempts}")


def wait_for_server_ready(host: str, port: int, timeout: float = 10.0) -> bool:
    """Polls TCP connection until server is listening or timeout expires."""
    start_time = time.time()
    # Normalize host for local socket connection
    if host == "0.0.0.0":
        check_host = "127.0.0.1"
    elif host == "::":
        check_host = "::1"
    elif host.startswith("[") and host.endswith("]"):
        check_host = host[1:-1]
    else:
        check_host = host
    while time.time() - start_time < timeout:
        try:
            with socket.create_connection((check_host, port), timeout=0.5):
                return True
        except (OSError, ConnectionRefusedError):
            time.sleep(0.1)
    return False


def _create_reload_app():
    from prunequest.studio.server import DEFAULT_STATIC_DIR, create_app

    static_dir = os.environ.get(_RELOAD_STATIC_DIR_ENV, DEFAULT_STATIC_DIR)
    allowed_hosts = set(json.loads(os.environ[_RELOAD_ALLOWED_HOSTS_ENV]))
    return create_app(static_dir=static_dir, allowed_hosts=allowed_hosts)


def is_loopback_host(host: str) -> bool:
    """Return True when host resolves strictly to a loopback interface."""
    normalized = host.strip().lower().removeprefix("[").removesuffix("]")
    if normalized == "localhost":
        return True
    try:
        return ip_address(normalized).is_loopback
    except ValueError:
        return False


def launch_studio(
    host: str = "127.0.0.1",
    port: Optional[int] = None,
    no_browser: bool = False,
    reload: bool = False,
    static_dir: Optional[str] = None,
    allow_remote: bool = False,
    secure: bool = False,
):
    """
    Main entry point for 'prunequest studio' command.
    """
    # 0. Guard non-loopback binds (Studio has no built-in user authentication)
    if secure and not is_loopback_host(host):
        console.print(
            Panel(
                f"[bold red]Cannot combine --secure with non-loopback host '{host}'.[/bold red]\n\n"
                "Secure tunnel mode binds Studio strictly to loopback so the raw local port is "
                "never exposed without HTTPS.\n\n"
                "Run with default loopback binding instead:\n"
                f"    [bold green]prunequest studio --secure{f' -p {port}' if port is not None else ''}[/bold green]",
                border_style="red",
            )
        )
        sys.exit(2)

    if not is_loopback_host(host) and not allow_remote:
        port_hint = f" -p {port}" if port is not None else ""
        console.print(
            Panel(
                f"[bold yellow]Refusing to bind PruneQuest Studio to non-loopback host '{host}'.[/bold yellow]\n\n"
                "PruneQuest Studio does not include user authentication. Exposing it on a LAN or "
                "public interface allows anyone who can reach the port to inspect runs and launch jobs.\n\n"
                f"To proceed intentionally, pass [bold]--allow-remote[/bold]:\n"
                f"    [bold green]prunequest studio -H {host}{port_hint} --allow-remote[/bold green]",
                border_style="yellow",
            )
        )
        sys.exit(2)

    # 1. Dependency Check
    if not check_studio_dependencies():
        console.print(
            "[bold red]Studio dependencies not found.[/bold red]\n\n"
            "PruneQuest Studio requires FastAPI and Uvicorn. Install them with:\n\n"
            "    [bold green]pip install \"prunequest[studio] @ git+https://github.com/kaushikharsh99/PruneQuest.git\"[/bold green]\n"
            "or from a local checkout:\n"
            "    [bold green]pip install -e \".[studio]\"[/bold green]\n"
        )
        sys.exit(1)

    import uvicorn
    from prunequest.studio.server import create_app, DEFAULT_STATIC_DIR

    # 2. Port resolution
    target_port = port or find_available_port(start_port=8765)
    url_host = f"[{host}]" if ":" in host and not host.startswith("[") else host
    url = f"http://{url_host}:{target_port}"

    # 2b. Optional fail-closed Cloudflare HTTPS quick tunnel (#233)
    tunnel = None
    tunnel_url: Optional[str] = None
    allowed_hosts = {host, "127.0.0.1", "localhost", "[::1]"}
    from prunequest.studio.security.middleware import parse_proxy_hosts

    allowed_hosts.update(parse_proxy_hosts())
    if secure:
        from prunequest.studio.tunnel import CloudflareQuickTunnel, TunnelError

        tunnel = CloudflareQuickTunnel(url)
        try:
            tunnel_url = tunnel.start()
        except TunnelError as exc:
            console.print(
                Panel(
                    f"[bold red]Failed to establish secure Cloudflare HTTPS tunnel.[/bold red]\n\n"
                    f"{exc}\n\n"
                    "Failing closed — PruneQuest Studio was not started.",
                    border_style="red",
                )
            )
            sys.exit(1)
        if tunnel.hostname:
            allowed_hosts.add(tunnel.hostname)

    # 3. Static assets inspection
    resolved_static = static_dir or DEFAULT_STATIC_DIR
    has_ui = os.path.exists(os.path.join(resolved_static, "index.html"))

    tunnel_line = (
        f"Public HTTPS Tunnel: [bold underline]{tunnel_url}[/bold underline]\n"
        f"[yellow]Security note: Treat this URL as a secret — Studio has no built-in user auth yet (#199).[/yellow]\n"
        if tunnel_url
        else ""
    )
    panel_text = (
        f"[bold #2d5a3f]PruneQuest Studio[/bold #2d5a3f]\n\n"
        f"Local URL: [bold underline]{url}[/bold underline]\n"
        f"{tunnel_line}"
        f"Host: [dim]{host}[/dim] | Port: [dim]{target_port}[/dim]\n"
        f"Frontend UI: [green]{'Ready (Compiled)' if has_ui else 'API Mode (Fallback)'}[/green]\n\n"
        f"[dim]Press Ctrl+C to gracefully stop the studio server.[/dim]"
    )
    console.print(Panel(panel_text, border_style="#4a7c59"))

    # 4. Asynchronous browser opening in background thread
    if not no_browser:
        import threading

        def _open_browser_when_ready():
            if wait_for_server_ready(host, target_port):
                time.sleep(0.2)
                try:
                    webbrowser.open(url)
                except Exception:
                    pass

        threading.Thread(target=_open_browser_when_ready, daemon=True).start()

    # 5. Start Uvicorn Server
    if not is_loopback_host(host):
        console.print(
            f"[bold yellow]Warning:[/bold yellow] Studio is bound to non-loopback host "
            f"[bold]{host}[/bold] without authentication. Only use on a trusted network."
        )
    try:
        if reload:
            env_keys = (_RELOAD_STATIC_DIR_ENV, _RELOAD_ALLOWED_HOSTS_ENV)
            previous_env = {key: os.environ.get(key) for key in env_keys}
            try:
                os.environ[_RELOAD_STATIC_DIR_ENV] = resolved_static
                os.environ[_RELOAD_ALLOWED_HOSTS_ENV] = json.dumps(sorted(allowed_hosts))
                uvicorn.run(
                    "prunequest.studio.launcher:_create_reload_app",
                    host=host,
                    port=target_port,
                    log_level="info",
                    reload=True,
                    reload_dirs=[os.path.dirname(os.path.dirname(os.path.abspath(__file__)))],
                    factory=True,
                )
            except (KeyboardInterrupt, SystemExit):
                console.print("\n[yellow]PruneQuest Studio server stopped.[/yellow]")
            finally:
                for key, value in previous_env.items():
                    if value is None:
                        os.environ.pop(key, None)
                    else:
                        os.environ[key] = value
            return

        app = create_app(static_dir=resolved_static, allowed_hosts=allowed_hosts)
        config = uvicorn.Config(
            app=app,
            host=host,
            port=target_port,
            log_level="info",
            reload=False,
        )
        server = uvicorn.Server(config)
        try:
            server.run()
        except (KeyboardInterrupt, SystemExit):
            console.print("\n[yellow]PruneQuest Studio server stopped.[/yellow]")
    finally:
        if tunnel is not None:
            tunnel.stop()
