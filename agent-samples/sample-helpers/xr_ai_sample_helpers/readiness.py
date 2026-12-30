# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Optional loopback readiness endpoint for source applications."""

import asyncio
import json
import logging
import tempfile
import threading
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager, contextmanager, nullcontext
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlsplit


@contextmanager
def serve_readiness(port: int | None):
    """Bind before service startup and expose only the inline app's readiness."""
    if port is None:
        yield nullcontext
        return
    if type(port) is not int or not 1 <= port <= 65535:
        raise ValueError("health_port must be an integer port from 1 to 65535")

    marker = None

    @asynccontextmanager
    async def app_ready() -> AsyncIterator[Path]:
        # Enter after run_stack. VoiceAgent touches this file when initialized.
        # Exit first so health is withdrawn before dependency shutdown.
        nonlocal marker
        with tempfile.TemporaryDirectory(prefix="xr-ai-sample-") as directory:
            owner = asyncio.current_task()
            assert owner is not None
            path = Path(directory) / "app.ready"
            marker = (path, owner)
            try:
                yield path
            finally:
                marker = None

    class Handler(BaseHTTPRequestHandler):
        timeout = 2.0

        def handle(self) -> None:
            try:
                super().handle()
            except ConnectionError:
                # ignored: a polling client can close its socket before receiving a response.
                return

        def do_GET(self) -> None:
            hosts = self.headers.get_all("Host", [])
            try:
                host = urlsplit(f"//{hosts[0]}") if len(hosts) == 1 else None
                valid_host = (
                    host is not None and host.hostname in {"localhost", "127.0.0.1", "::1"}
                    and host.username is None and host.password is None
                    and not (host.path or host.query or host.fragment)
                )
                if host is not None:
                    _ = host.port
            except ValueError:
                valid_host = False
            if not valid_host:
                self.send_error(400, "unrecognized Host header")
                return
            if urlsplit(self.path).path.rstrip("/") != "/healthz":
                self.send_error(404)
                return
            current = marker
            # Cancellation starts before the app's async cleanup can remove its file.
            healthy = False
            if current is not None:
                path, owner = current
                healthy = path.is_file() and not owner.cancelling()
            body = json.dumps({"status": "ready" if healthy else "not_ready"}).encode()
            self.send_response(200 if healthy else 503)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            if self.command != "HEAD":
                self.wfile.write(body)

        def do_HEAD(self) -> None:
            self.do_GET()

        def log_message(self, _format: str, *args: object) -> None:
            # Health polling is intentionally quiet; no request payload is logged.
            return

    try:
        server = ThreadingHTTPServer(("127.0.0.1", port), Handler)
    except OSError as exc:
        raise OSError(f"health_port={port}: {exc}") from exc
    with server:
        logging.getLogger(__name__).info("Sample health endpoint: http://127.0.0.1:%s/healthz", port)
        thread = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.1}, daemon=True)
        thread.start()
        try:
            yield app_ready
        finally:
            server.shutdown()
            thread.join()
