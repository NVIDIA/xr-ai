# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Exercise the independent frontend and development LiveKit HTTP endpoints."""

import httpx
from livekit_server._https import _build_app
from livekit_server.config import load_server_config
from web_frontend.__main__ import _app, _load_config


async def test_frontend_serves_defaults_without_token_or_signaling_routes(tmp_path):
    (tmp_path / "index.html").write_text("<html><head></head><body>Example</body></html>")
    frontend_yaml = tmp_path / "frontend.yaml"
    frontend_yaml.write_text(
        'assets: .\nsignaling_url: "wss://rtc.example"\ntoken_url: "https://issuer.example/token"\n',
    )
    app = _app(_load_config(frontend_yaml), None)
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="https://web.example") as client:
        response = await client.get("/")
        assert response.status_code == 200
        assert '<meta name="xr-ai-livekit-url" content="wss://rtc.example">' in response.text
        assert '<meta name="xr-ai-token-url" content="https://issuer.example/token">' in response.text
        assert (await client.get("/token")).status_code == 404
        assert (await client.get("/rtc/validate")).status_code == 404


async def test_livekit_issuer_allows_cross_origin_browser_fetch():
    cfg = load_server_config(None)
    async with httpx.AsyncClient() as upstream:
        app = _build_app(cfg, upstream)
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="https://rtc.example") as client:
            response = await client.get("/token?identity=browser", headers={"Origin": "https://web.example"})
    assert response.status_code == 200
    assert response.headers["Access-Control-Allow-Origin"] == "*"
    assert response.headers["Cache-Control"] == "no-store"
    assert response.json()["room"] == cfg.room_name
    assert response.json()["token"]
