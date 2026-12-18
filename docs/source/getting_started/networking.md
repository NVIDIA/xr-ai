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
| 7883 | TCP | Standalone LiveKit HTTPS and WSS (loopback in stock samples) |
| 7884 | TCP | Loopback-only token issuer used by DeviceIOHub |
| 8080 | TCP | Stock sample page, development CA, LiveKit tokens and WSS, and WebXR signaling |
| 8092 | TCP | Optional live agent-event viewer (plain HTTP — bound to 127.0.0.1 by default; do not expose to an untrusted network) |
| 18080 | TCP | Loopback hub HTTPS in stock samples |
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
sudo ufw allow 8080/tcp     # Sample HTTPS, tokens, and signaling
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

Restrict sample HTTPS access to trusted development clients because the
bundled service issues client tokens without client authentication.

The bundled issuer on loopback TCP 7884 trusts any local process to request a
hub token. On shared hosts, use a separate issuer that authenticates the hub.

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

LiveKit advertises an ICE address that clients can reach on ports 7881 and 7882.
Both signaling and media go to LiveKit. On a cloud VM with only a private
address, enable STUN-based public-IP discovery on the LiveKit server. For the
bundled service, set this in `livekit_server.yaml`:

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

NAT also affects the TLS certificate: clients dial the VM's public IP, which
must be listed in the certificate's SAN via `web_server_extra_sans`. Refer to
[TLS for the web client](#tls-for-the-web-client) below.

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

The sample passes this file through `Process(config=...)` to DeviceIOHub's
existing `--config` option. It replaces the sample hub YAML; it is not an
overlay. Omit the option to use the sample default. A relative CLI filename
resolves against the launch directory. Relative asset and certificate paths
inside the selected YAML resolve against that file's directory. No tracked
sample files are modified, and no separate validation rules or certificate
restrictions apply to deployment-owned configuration.

When selecting a deployment hub configuration for XR Render, supply its browser
assets through that configuration. The launcher skips its sample-default web
vendor preparation and automatic browser-page suppression in this mode.

The hub dials `lk_internal_url`, which defaults to `ws://127.0.0.1:7880`. Its
token issuer and the public client issuer can have separate URLs.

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
that server. Keep access to the hub's token issuer restricted to trusted
services. The bundled issuer listens on `127.0.0.1:7884`. Any local process can
request a token for the hub identity and room. Use HTTPS for remote issuers.

DeviceIOHub sends a POST to `lk_token_url` with JSON fields
`participant_identity` and `room_name` and reads `participant_token` from the
response. If the response includes `room_name`, it must match the requested
room. DeviceIOHub verifies remote HTTPS issuers with the system trust store.
Install your deployment CA there if the OS does not already trust it.

Web and mobile clients fetch a room-scoped token from their configured public
issuer. It accepts GET with an `identity` query parameter and returns a JSON
object containing `token` or a plain JWT. A client can also use a pre-issued
JWT. Configure LiveKit's advertised WebRTC ports and ICE so the hub and its
clients can reach the LiveKit host.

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
signaling on a single HTTPS origin on TCP 8080. XR Render also uses that
origin for WebXR signaling. LiveKit and CloudXR media use their own ports.
DeviceIOHub serves the page through the sample listener. The native C++
client's plaintext port 7880 is reserved for trusted direct debugging.

To change the stock public listener, set `web_server_host` and
`web_server_port` in the sample's hub YAML. Update the `{host}` URL templates
and WebXR port to match the listener.

Set `web_client_token_url` and `web_client_livekit_url` to provide independent
browser defaults. Each can use `{host}` to reuse the hostname of the served
page. Deployments can supply full paths and separate hostnames or ports. The
browser loads these values from `connection-config.json`. Enter any omitted
endpoint in the connection form.

With a stock hub configuration, the sample launcher prepares the development
root CA and its signed server leaf before starting either service. Otherwise,
DeviceIOHub prepares the files at startup if it needs them. Both use the same
cache under `~/.local/share/xr-ai/`.

- `root-ca.crt` and `root-ca.key` are the stable trust anchor. The `/cert`
  endpoint serves the public certificate. The private key stays in the cache.
- `web-server.crt` and `web-server.key` are the CA-signed server leaf and its
  private key. With stock startup, the sample HTTPS listener presents the leaf
  to clients. The hub and bundled LiveKit service use it on loopback. With an
  explicit hub YAML using development TLS, the hub presents the leaf directly.

To use your own certificate, set `cert_file` and `key_file` in
`device_io_hub.yaml`. The hub serves the page with your certificate.
`/cert` returns 404 because DeviceIOHub does not own that certificate's root.

The generated leaf covers `localhost`, the hostname, and automatically
discovered local IPv4 addresses. When clients dial an address that discovery
misses, or one that is not local (the public IP of a NAT'd cloud VM such as Brev,
a forwarding proxy's address, or a DNS name), list it in `device_io_hub.yaml` and
the leaf is regenerated to include it on the next hub start:

```yaml
web_server_extra_sans:
  - 203.0.113.7
  - hub.example.com
```

Changing these addresses never rotates `root-ca.crt`, so clients do not need to
reinstall the root after a Brev public-IP change.

DeviceIOHub checks the generated certificates daily. It renews the server leaf
30 days before expiration and reloads it for new HTTPS connections without
restarting the hub. The LiveKit HTTPS listener loads the leaf on startup.
The sample HTTPS listener loads the leaf at startup. Relaunch the sample
after the leaf is reissued, including when it changes to cover a new address.
Restart a separately running LiveKit service that uses the reissued leaf.

If `root-ca.crt` or `root-ca.key` is missing, unreadable, mismatched, or within
30 days of expiration, DeviceIOHub replaces the root and server leaf and logs a
warning. Previously enrolled clients reject the new chain. Reinstall the new
`root-ca.crt` on every client using the platform-specific steps below; `/cert`
serves the current root after the replacement.

The stock 8080 browser defaults require the stock launch with development
TLS. When TLS is disabled, you supply a certificate, or you use
`--hub-config`, set `web_client_livekit_url`, `web_client_token_url`, and
`web_client_cloudxr_port` (for WebXR) to the actual public endpoints. The
Android and Apple sample apps also default to 8080. Enter your deployment's
LiveKit and token URLs in those clients when the addresses differ.

For an HTTP page on `localhost`, set `web_server_tls: false`. The stock
launcher then supplies no certificate to LiveKit. The loopback issuer on
7884 issues hub tokens only, so choose one of these client setups.

- Paste a pre-issued JWT and enter the reachable LiveKit signaling URL.
- Set `cert_file` and `key_file` in `livekit_server.yaml` and start LiveKit
  independently to serve HTTPS tokens and WSS on 7883.
- Use an external client token issuer and a reachable LiveKit endpoint.

With a separate service, configure `web_client_token_url` and
`web_client_livekit_url` for the public endpoints. If you change `https_port`,
use that port in the configured browser defaults and client settings. Browser
camera and microphone access requires HTTPS or `localhost`.

To **trust the development root CA** so you stop seeing the warning:

- **Desktop browsers**: download the public CA from `https://<host>:8080/cert`
  and install it in the trust store used by the browser. The same CA covers the
  hub and the bundled LiveKit service. When the page uses development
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
or DNS name, configure `web_server_extra_sans` and restart the hub to regenerate
only the leaf and leaf key.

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
