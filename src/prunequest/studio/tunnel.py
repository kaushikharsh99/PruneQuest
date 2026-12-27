"""
Fail-closed Cloudflare HTTPS Quick Tunnel helper for PruneQuest Studio (#233).
"""

from __future__ import annotations

import os
import re
import shutil
import subprocess
import threading
import time
from typing import Mapping, Optional
from urllib.parse import urlsplit

CLOUDFLARED_INSTALL_HINT = (
    "Install cloudflared and retry:\n"
    "  - macOS:   brew install cloudflared\n"
    "  - Windows: winget install --id Cloudflare.cloudflared -e\n"
    "  - Linux:   https://developers.cloudflare.com/cloudflare-one/connections/connect-networks/downloads/"
)

_TRYCLOUDFLARE_URL_RE = re.compile(r"https://[a-z0-9-]+\.trycloudflare\.com\b", re.IGNORECASE)


class TunnelError(RuntimeError):
    """Raised when a secure HTTPS tunnel cannot be started."""


def find_cloudflared(env: Optional[Mapping[str, str]] = None) -> Optional[str]:
    """Locates the `cloudflared` binary on PATH."""
    path_arg = env.get("PATH") if env is not None else None
    return shutil.which("cloudflared", path=path_arg)


class CloudflareQuickTunnel:
    """Manages a fail-closed `cloudflared tunnel --url ...` subprocess."""

    def __init__(
        self,
        local_url: str,
        *,
        timeout_sec: float = 25.0,
        cloudflared_bin: Optional[str] = None,
    ):
        self.local_url = local_url
        self.timeout_sec = timeout_sec
        self.cloudflared_bin = cloudflared_bin
        self.url: Optional[str] = None
        self._proc: Optional[subprocess.Popen[str]] = None
        self._reader_thread: Optional[threading.Thread] = None
        self._url_ready = threading.Event()
        self._tail_lines: list[str] = []
        self._lock = threading.Lock()

    @property
    def hostname(self) -> Optional[str]:
        if not self.url:
            return None
        return urlsplit(self.url).hostname

    def start(self) -> str:
        """Starts cloudflared and waits for the public HTTPS URL; fails closed on any error."""
        binary = self.cloudflared_bin or find_cloudflared()
        if not binary:
            raise TunnelError(
                f"`--secure` requires 'cloudflared', which was not found on PATH.\n{CLOUDFLARED_INSTALL_HINT}"
            )

        cmd = [binary, "tunnel", "--url", self.local_url, "--no-autoupdate"]
        try:
            self._proc = subprocess.Popen(
                cmd,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                bufsize=1,
            )
        except OSError as exc:
            raise TunnelError(f"Failed to launch cloudflared ('{binary}'): {exc}") from exc

        self._reader_thread = threading.Thread(
            target=self._drain_output,
            args=(self._proc,),
            daemon=True,
            name="PruneQuestCloudflaredReader",
        )
        self._reader_thread.start()

        deadline = time.monotonic() + self.timeout_sec
        try:
            while time.monotonic() < deadline:
                if self._url_ready.wait(timeout=0.1) and self.url:
                    return self.url
                if self._proc.poll() is not None:
                    exit_code = self._proc.returncode
                    details = self._format_tail()
                    self.stop()
                    raise TunnelError(
                        f"cloudflared exited before providing a tunnel URL (exit {exit_code})."
                        + (f"\n{details}" if details else "")
                    )
        except BaseException:
            self.stop()
            raise

        details = self._format_tail()
        self.stop()
        raise TunnelError(
            f"Timed out after {self.timeout_sec:.0f}s waiting for Cloudflare tunnel URL."
            + (f"\n{details}" if details else "")
        )

    def stop(self) -> None:
        """Terminates the cloudflared subprocess cleanly if running."""
        proc = self._proc
        self._proc = None
        if proc is None:
            return
        if proc.poll() is None:
            try:
                proc.terminate()
                proc.wait(timeout=5.0)
            except subprocess.TimeoutExpired:
                proc.kill()
                try:
                    proc.wait(timeout=2.0)
                except subprocess.TimeoutExpired:
                    pass
            except OSError:
                pass
        if proc.stdout is not None:
            try:
                proc.stdout.close()
            except OSError:
                pass

    def __enter__(self) -> "CloudflareQuickTunnel":
        self.start()
        return self

    def __exit__(self, _exc_type, _exc, _tb) -> None:
        self.stop()

    def _drain_output(self, proc: subprocess.Popen[str]) -> None:
        stream = proc.stdout
        if stream is None:
            return
        try:
            for line in stream:
                text = line.strip()
                if text:
                    with self._lock:
                        self._tail_lines.append(text)
                        if len(self._tail_lines) > 12:
                            self._tail_lines.pop(0)
                if not self._url_ready.is_set():
                    match = _TRYCLOUDFLARE_URL_RE.search(line)
                    if match:
                        self.url = match.group(0).lower()
                        self._url_ready.set()
        except (OSError, ValueError):
            pass

    def _format_tail(self) -> str:
        with self._lock:
            return "\n".join(self._tail_lines[-5:])


def parse_proxy_env_hosts(env: Optional[Mapping[str, str]] = None) -> set[str]:
    """Convenience wrapper reading PRUNEQUEST_STUDIO_PROXY_HOSTS from env."""
    source = os.environ if env is None else env
    raw = source.get("PRUNEQUEST_STUDIO_PROXY_HOSTS", "")
    from prunequest.studio.security.middleware import parse_proxy_hosts

    return parse_proxy_hosts(raw)
