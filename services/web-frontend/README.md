<!--
  SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
  SPDX-License-Identifier: Apache-2.0
-->

# Web frontend

The frontend serves the browser app, public CA download at `/cert`, and browser
settings at `/connection-config.json`. It forwards HTTP and WebSocket requests
according to its own YAML. Stock samples declare it on port 8080 alongside their
upstream services. Select a different YAML with `--frontend-config` or skip it
with `--no-web-frontend` when the deployment serves the web client.

From the repository root, start a frontend independently with:

```bash
uv run --project services/web-frontend web_frontend --config services/web-frontend/web_frontend.yaml
```

Use the bundled [web frontend config](web_frontend.yaml) or the [XR Render
config](../../agent-samples/xr-render-demo/yaml/web_frontend.yaml) as a starting
point. XR Render also ships a [native client
config](../../agent-samples/xr-render-demo/yaml/native_frontend.yaml). Paths to
files and client assets resolve relative to the frontend YAML. The frontend
follows symlinks inside `web_client_dir` and serves their contents.

- `host` and `port` set the listener. Set `development_tls: true` for the shared
  development certificate, or supply `cert_file` and `key_file`. Use
  `extra_sans` for additional IP addresses or DNS names on the development
  certificate. Optionally set `ca_file` to offer a public CA download for your
  own TLS.
- `client_defaults` passes public keys through to the browser as JSON. Set
  `liveKitURL`, `tokenURL`, and WebXR settings to the browser-reachable
  addresses. Each service can use a public route on this listener or its own
  origin. Update the URLs when changing the public host or port.
- Each `routes` entry maps one literal `path` to one `upstream` URL. The
  upstream scheme selects HTTP or WebSocket forwarding. The frontend sends the
  original query string and keeps browser cookies local. HTTP uses an explicit
  header allowlist. Routes default to GET and HEAD and can declare allowed
  `methods`. Other methods accept request bodies up to 64 KiB. WebSocket routes
  omit Host, cookies, and handshake-managed headers. Set `same_origin: true` to
  require an Origin matching the public listener scheme, host, and port. Set
  `keepalive: false` to leave upstream WebSocket pings to the service. Set
  `upstream_ca_file` when upstream TLS uses a separate private CA.

Use `--check-config` to validate bindings, routes, and TLS before startup. When
development TLS is enabled, this check can generate or renew the development
certificate. The sample launcher uses `--prepare-tls` to share development TLS
with LiveKit and `--ready-file` to observe when the listener is ready. Use
`--reserved-port PORT=OWNER` and `--reserved-upstream HOST:PORT` to reserve
listeners and restrict routes to private services.

To forward another WebSocket protocol, add an entry such as:

```yaml
routes:
  - path: /transport
    upstream: ws://127.0.0.1:8109/session
    same_origin: true
```

For stock setup and network details, see
[Getting started](https://nvidia.github.io/xr-ai/latest/getting_started/quickstart.html)
and
[Networking](https://nvidia.github.io/xr-ai/latest/getting_started/networking.html).
