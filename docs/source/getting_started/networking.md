<!--
  SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
  SPDX-License-Identifier: Apache-2.0
-->

# Networking and firewall

## Overview

Configure the network connections between your clients and the XR AI host,
including firewall ports, TLS, and proxies. This is relevant when connecting
from another device, using a remote host, or adding CloudXR or an application
viewer.

## Required ports

For a client on another machine, use automatic sample startup or a
{ref}`LiveKit setup <configured-livekit-server>` with a token issuer.

DeviceIOHub, CloudXR, and optional application viewers use the following
ports. Open only the externally reachable ports required by the deployment.

| Port | Protocol | Purpose |
|------|----------|---------|
| 7880 | TCP | Plaintext signaling behind the HTTPS endpoints (also available for trusted native-client debugging) |
| 7881 | TCP | LiveKit WebRTC TCP fallback (DTLS/SRTP — already encrypted) |
| 7882 | UDP | LiveKit WebRTC UDP media (DTLS/SRTP — already encrypted) |
| 7883 | TCP | Standalone LiveKit tokens and signaling (HTTPS and WSS with a certificate, loopback HTTP without) |
| 8080 | TCP | Stock sample page, development CA, LiveKit tokens and WSS, and WebXR signaling |
| 8092 | TCP | Optional live agent-event viewer (plain HTTP — bound to 127.0.0.1 by default; do not expose to an untrusted network) |
| 47998 | UDP | CloudXR WebXR media (XR Render) |
| 48322 | TCP | Standalone CloudXR WebSocket proxy for WebRTC profiles |

(onnx-runtime-telemetry)=
## ONNX Runtime telemetry

The voice pipeline uses ONNX Runtime through `xr-ai-vad` for Silero VAD.
ONNX Runtime 1.31 enables native 1DS telemetry by default in the inspected
official Python 3.12 wheels for Linux x86_64 and aarch64 and macOS arm64.
This includes an outbound HTTPS uploader to Microsoft's telemetry service and
a persistent local device identifier, whose hashed value is sent with telemetry.
Other platforms and custom builds require separate verification.

If outbound ONNX Runtime telemetry is unwanted, set `ORT_DISABLE_TELEMETRY=1`
in the launch environment **before starting the process**. From the repository
root, for example:

```bash
export ORT_DISABLE_TELEMETRY=1
uv run --project agent-samples/simple-vlm-example simple_vlm_example
```

The sample launcher passes the exported setting to its child processes. For
a service or container deployment, set the variable in the service's or
container's environment before startup; exporting it only on the host does
not automatically configure a container. Restart existing processes with the
setting applied.

The environment opt-out is latched during native telemetry initialization and
prevents uploader creation, event emission, and device-identifier persistence.
Calling `onnxruntime.disable_telemetry_events()` later in Python does not undo
initialization effects and is insufficient for this startup opt-out. Refer to
the upstream [1DS implementation](https://github.com/microsoft/onnxruntime/blob/v1.31.0/onnxruntime/core/platform/telemetry_1ds.cc)
and [environment opt-out handling](https://github.com/microsoft/onnxruntime/blob/v1.31.0/onnxruntime/core/platform/telemetry_environment.h).

## Ubuntu or Debian (`ufw`)

```bash
sudo ufw allow 7881/tcp     # WebRTC TCP fallback
sudo ufw allow 7882/udp     # WebRTC UDP media
sudo ufw allow 8080/tcp     # Web frontend HTTPS
sudo ufw reload
```

These rules intentionally omit port 7880. The generated LiveKit configuration
does not set `bind_addresses`, and the container uses host networking, so the
plaintext listener can accept connections on the host's network interfaces.
Merely omitting an allow rule protects it only when the host firewall and any
cloud security group reject other inbound traffic.

In XR Render's WebXR mode, allow UDP 47998 for
[CloudXR media](https://docs.nvidia.com/cloudxr-sdk/latest/requirement/network_setup.html#web-client-ports).
Native Apple CloudXR uses
[native signaling and media ports](https://docs.nvidia.com/cloudxr-sdk/latest/requirement/network_setup.html#apple-native-client-ports).

Keep the bundled development issuer and any web frontend route to it on a
trusted network. It signs a token for any identity a request names, including
the hub's, for any caller that can reach it. Production token issuance and
authorization belong to the application's own issuer.

The native C++ executable defaults to port 7880 for direct, insecure debugging.
Keep that traffic on the XR AI host whenever possible. If a native client must
connect directly from a trusted development network, restrict access to its
source subnet. For example, with a `192.168.1.0/24` development network:

```bash
sudo ufw allow from 192.168.1.0/24 to any port 7880 proto tcp
sudo ufw reload
```

Apply the equivalent source restriction to the cloud security group. Do not
expose port 7880 to the public Internet: it carries plaintext signaling, and a
LiveKit bearer token authenticates a client but does not encrypt the transport.

## Cloud VMs behind NAT

LiveKit advertises an ICE address that clients can use on ports 7881 and 7882.
Media goes directly to LiveKit. On a cloud VM with only a private address,
enable STUN-based public-IP discovery in the LiveKit YAML. For a sample-owned
server, configure `livekit.config` in the sample's
{ref}`services.toml <sample-service-configuration>` and set in the LiveKit YAML:

```yaml
lk_use_external_ip: true
```

LiveKit validates the discovered address with a self-ping before advertising
it. If the provider's NAT does not support that hairpin path, also skip the
validation:

```yaml
lk_use_external_ip: true
lk_skip_external_ip_validation: true
```

Skipping validation does not make a closed port reachable. Ensure the VM's
cloud firewall and host firewall allow 7881/TCP and 7882/UDP. Keep both options
disabled for local and private-network deployments.

NAT also affects the TLS certificate. Include the public IP that clients dial in
the frontend YAML's `extra_sans`. See [TLS for clients](#tls-for-the-web-client)
for the sample configuration paths.

## Deployment-owned hub configuration

Keep hub listener ports, TLS, and browser assets in one deployment-owned hub
YAML. Configure LiveKit listener ports and ICE on the server. Application
workers retain their own prompts, tools, and model-client settings. The sample's
checked-in hub YAML remains a standalone convenience default.

Each shipped agent sample accepts `--hub-config PATH`. For example, from
`agent-samples/simple-vlm-example/`, after starting its required model services:

```bash
uv run simple_vlm_example --hub-config /srv/xr-ai/hub.yaml
```

The sample passes the file to DeviceIOHub as its complete configuration. The CLI
path resolves relative to the launch directory.

(sample-service-configuration)=
## Sample service configuration

The stock sample starts LiveKit and the web frontend using their defaults. To
customize startup, save `services.toml` next to the sample's `main.py`. This
example reuses an existing LiveKit instance and starts a local frontend with
deployment-specific routes.

```toml
[livekit]
launch_mode = "reuse"

[web-frontend]
config = "/srv/xr-ai/frontend.yaml"
```

The file accepts a `[livekit]` and a `[web-frontend]` table, each with optional
`config` and `launch_mode` keys. Any other table or key, or a `launch_mode`
other than `"own"` or `"reuse"`, stops the launch. The `config` key selects a
service YAML. A `config` that names no file, or one beside
`launch_mode = "reuse"`, also stops the launch. Relative paths in
`services.toml` resolve against the sample directory, and `~` expands to your
home directory. Paths inside a service YAML resolve against that YAML's
directory. To start from the defaults, copy
`services/livekit-server/livekit_server/default.yaml` or
`services/web-frontend/web_frontend.yaml`.

With `launch_mode = "reuse"`, the sample leaves service startup, shutdown and
health checks to the deployment. For a reused LiveKit, set the hub's
`lk_internal_url` and `lk_token_url` to that server and use a certificate the
hub host already trusts. The hub receives the development CA only for a LiveKit
that the sample starts or finds on its own. Reuse the web frontend when another
service or DeviceIOHub serves the page. The stock frontend points to loopback on
TCP 7880 and 7883. When the sample starts LiveKit, match the hub endpoints and
room to the LiveKit YAML.

The file applies to every run of that sample in the checkout, and Git ignores it
in the repository samples. For a second setup of the same sample, use a separate
checkout with its own `services.toml`.

XR Render selects its own frontend YAML based on the CloudXR device profile. A
custom frontend for the WebRTC profile needs the CloudXR routes in
`yaml/web_frontend.yaml`.

The hub dials `lk_internal_url`, which defaults to `ws://127.0.0.1:7880`. Its
`lk_token_url` can differ from the token URL that clients use.

(existing-livekit-server)=
### Connect to LiveKit

Set these fields in the hub's `device_io_hub.yaml` or the deployment hub YAML
passed to your sample.

```yaml
lk_internal_url: "wss://livekit.example.com"
lk_token_url: "https://issuer.internal.example.com/livekit/token"
room_name: team-a-render-hub
```

Assign each hub a distinct `room_name` on a shared LiveKit server. All clients
in a room can send media to the hub in that room. The issuer signs tokens for
that server. Stock samples point both the hub and the frontend at the same
bundled issuer on `127.0.0.1:7883`. The hub calls it directly and the frontend
forwards client requests. When LiveKit runs on another host, configure a
reachable HTTPS issuer URL for the hub and clients. To use the bundled
development issuer across hosts, set `https_host`, `cert_file`, and `key_file`
in the LiveKit YAML, and limit access to the trusted development network.

DeviceIOHub, web clients and mobile clients request tokens the same way. Each
sends a GET with an `identity` query parameter to its configured issuer, which
returns a JSON object containing `token` or a plain JWT. DeviceIOHub refuses a
token issued for a room other than its configured `room_name`. A client can also
use a pre-issued JWT. DeviceIOHub verifies remote HTTPS issuers with the system
trust store. Install your deployment CA there if the OS does not already trust
it. For an HTTPS issuer on loopback, DeviceIOHub also trusts the development CA
that the sample launcher prepares. Configure LiveKit's advertised WebRTC ports
and ICE so the hub and its clients can reach the LiveKit host.

## RHEL, Fedora, or CentOS (`firewall-cmd`)

```bash
sudo firewall-cmd --permanent --add-port=7881/tcp
sudo firewall-cmd --permanent --add-port=7882/udp
sudo firewall-cmd --permanent --add-port=8080/tcp
sudo firewall-cmd --reload
```

## Live agent-event viewer

The `WebEventsAgent` SDK and shipped samples default to
`http://127.0.0.1:8092`. For access from another machine, keep the loopback
binding and use an SSH tunnel:

```bash
ssh -L 8092:127.0.0.1:8092 user@xr-host
```

Then open `http://127.0.0.1:8092` locally.

For direct access on a trusted private network, pass `--expose-web-events` to
the lab-instrument or tea-making sample. This binds the viewer to
`0.0.0.0:8092`. Applications can configure the same behavior when registering
their viewer with the runtime:

```python
viewer = runtime.register(
    "web-events",
    WebEventsAgent(host="0.0.0.0", port=8092),
)
```

Restrict the firewall rule to the client subnet instead of opening the port to
every source. For example, with `ufw` and a `192.168.1.0/24` development
network:

```bash
sudo ufw allow from 192.168.1.0/24 to any port 8092 proto tcp
sudo ufw reload
```

Apply the equivalent source-restricted rule to the cloud security group when
the host is behind a provider firewall. The viewer rejects unrecognized HTTP
`Host` names to prevent DNS rebinding. Connect using a literal server address;
an authenticated reverse proxy can instead rewrite `Host` to `127.0.0.1`.
The listener currently accepts IPv4 addresses only.

```{warning}
The live event viewer does not provide authentication or TLS, and its payloads
can include transcripts and camera-derived text. Do not expose port 8092 to
the public Internet. Use the loopback binding with an SSH tunnel, or put the
viewer behind an authenticated TLS reverse proxy.
```

(tls-for-the-web-client)=
## TLS for clients

Stock samples expose the page, development CA, LiveKit token endpoint, and
signaling on a single HTTPS origin on TCP 8080. XR Render also uses that origin
for WebXR signaling. LiveKit and CloudXR media use their own ports. The web
frontend serves the page directly. The native C++ client's plaintext port 7880
is reserved for trusted direct debugging.

To change the public listener, edit `host` and `port` in the frontend YAML. XR
Render uses `agent-samples/xr-render-demo/yaml/web_frontend.yaml` for WebXR and
`agent-samples/xr-render-demo/yaml/native_frontend.yaml` for native profiles.
The other five samples use `services/web-frontend/web_frontend.yaml`. Update
`client_defaults` to match the deployment. `liveKitURL` and `tokenURL` can use
`{host}` for the hostname of the served page, or use independent hosts and
ports. The frontend serves these settings at `/connection-config.json`. Enter
omitted endpoints in the connection form.

The sample launcher prepares the development root CA and signed server leaf
before starting the frontend and LiveKit. Both use the same cache under
`~/.local/share/xr-ai/`. DeviceIOHub also uses this cache when configured to
serve a page directly with development TLS.

- `root-ca.crt` and `root-ca.key` are the stable trust anchor. The `/cert`
  endpoint serves the public certificate. The private key stays in the cache.
- `web-server.crt` and `web-server.key` are the CA-signed server leaf and its
  private key. At stock startup, the frontend presents the leaf to clients, and
  the bundled LiveKit service uses it on loopback. With an explicit hub YAML
  using development TLS, the hub presents the leaf directly.

To use your own frontend certificate, set `cert_file` and `key_file` in the
frontend YAML and turn off `development_tls`. The frontend offers `/cert` when
it uses development TLS or has a `ca_file`. If you serve the page from
DeviceIOHub, set its certificate paths in the hub YAML.

The generated leaf covers `localhost`, the hostname, and automatically
discovered local IPv4 addresses. When clients dial an address that discovery
misses, such as the public IP of a NAT'd cloud VM or a DNS name, list the
address in the frontend YAML. The launcher prepares an updated leaf on the next
sample start:

```yaml
extra_sans:
  - 203.0.113.7
  - frontend.example.com
```

For a direct DeviceIOHub web server, the equivalent hub key is
`web_server_extra_sans`.

Changing these addresses never rotates `root-ca.crt`, so clients do not need to
reinstall the root after a Brev public-IP change.

The launcher checks the development certificates on every stock sample start.
The frontend and LiveKit load the leaf at startup. Relaunch the sample when the
leaf needs to cover a new address, and restart a separately running LiveKit
service that uses the previous leaf. DeviceIOHub checks daily and can reload the
leaf for new connections when it serves the web page directly.

If `root-ca.crt` or `root-ca.key` is missing, unreadable, mismatched, or within
30 days of expiration, certificate preparation replaces the root and leaf and
logs a warning. Previously enrolled clients reject the new chain. Reinstall the
new `root-ca.crt` on every client using the platform-specific steps below. The
web frontend serves the current root at `/cert` after the replacement.

The web frontend provides the 8080 browser defaults. For a custom hub YAML
without the frontend, set `web_client_livekit_url`, `web_client_token_url`, and
`web_client_cloudxr_port` (for WebXR) to the actual public endpoints if the hub
serves your page. The Android and Apple sample apps also default to 8080. Enter
your deployment's LiveKit and token URLs in those clients when the addresses
differ.

For an HTTP page on `localhost`, set `development_tls: false` in the frontend
YAML and point its routes and client defaults to your reachable signaling and
token endpoints. The launcher supplies no certificate to LiveKit in this setup.
If the LiveKit YAML also has no certificate, set
`lk_token_url: http://127.0.0.1:7883/token` in the hub YAML passed with
`--hub-config`. For remote clients, choose one of these setups.

- Paste a pre-issued JWT and enter the reachable LiveKit signaling URL.
- Set `cert_file` and `key_file` in `livekit_server.yaml` and start LiveKit
  independently to serve HTTPS tokens and WSS on 7883.
- Use an external client token issuer and a reachable LiveKit endpoint.

With a separate LiveKit service, set `tokenURL` and `liveKitURL` under
`client_defaults` in the frontend YAML. Use `web_client_token_url` and
`web_client_livekit_url` for a hub-served page. If you change `https_port`, use
that port in the browser defaults and client settings. Browser camera and
microphone access requires HTTPS or `localhost`.

To **trust the development root CA** so you stop seeing the warning:

- **Desktop browsers**: download the public CA from `https://<host>:8080/cert`
  and install it in the trust store used by the browser. The same CA covers the
  frontend and the bundled LiveKit service. When the page uses development
  certificates and LiveKit has a separate HTTPS origin, Web and WebXR show
  **accept the LiveKit cert**, which opens that origin in a new tab.
- **Android**: tap **Install hub certificate** in the app's Connection section
  (visible before the first connection). The app fetches the public root CA from
  the configured **Hub URL** and opens the system install dialog. After
  confirming, connect normally — the LiveKit SDK validates against the system +
  user CA store automatically.

- **iOS, iPadOS, and visionOS**: tap **Install hub certificate** in the app's
  Connection section. This opens Safari at the configured **Hub URL** with
  `/cert` appended. In Safari, open **Show Details → visit this website** at the
  certificate warning. Download and allow the configuration profile. Install it
  under **Settings → General → VPN & Device Management**, then enable full trust
  in **Settings → General → About → Certificate Trust Settings**.

```{warning}
On iOS, this step is **mandatory**: the LiveKit Swift SDK's `URLSession`
does not expose a server-trust auth-challenge hook, and ATS does not
bypass certificate-chain validation regardless of `NSAllowsArbitraryLoads`.
Until the certificate is trusted at the OS level, the wss handshake fails.
```

(linux-native-certificate-trust)=
### Linux native certificate trust

The native C++ client validates the hub through the Linux system CA bundle.
Before connecting, ensure the address passed to `--host` appears in the server
leaf's subject alternative names. If the native client uses another IP address
or DNS name, add it to `extra_sans` in the frontend YAML and restart the sample.
For a native XR Render profile, use `yaml/native_frontend.yaml` under the XR
Render sample directory.

Copy the resulting `~/.local/share/xr-ai/root-ca.crt` from the hub
host to the native client host. On Ubuntu or Debian, install that copy and
refresh the bundle:

```bash
sudo install -m 0644 /path/to/root-ca.crt \
  /usr/local/share/ca-certificates/xr-ai-hub.crt
sudo update-ca-certificates
```

Restart the native client after updating the bundle. Later SAN changes rotate
only the server leaf and do not require another trust installation.

For production deployments on any platform, replace the auto-generated
certificate with one from a public CA by setting `cert_file` and `key_file` in
`device_io_hub.yaml`.
