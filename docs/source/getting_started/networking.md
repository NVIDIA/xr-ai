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

DeviceIOHub, CloudXR, and optional application viewers use the following
ports. Open only the externally reachable ports required by the deployment.

| Port | Protocol | Purpose |
|------|----------|---------|
| 7880 | TCP | Plaintext LiveKit signaling (local upstream for the LiveKit ingress) |
| 7881 | TCP | LiveKit WebRTC TCP fallback (DTLS/SRTP — already encrypted) |
| 7882 | UDP | LiveKit WebRTC UDP media (DTLS/SRTP — already encrypted) |
| 7883 | TCP | LiveKit HTTPS token issuer and WSS signaling |
| 8080 | TCP | Static Web or WebXR frontend (HTTPS) |
| 8092 | TCP | Optional live agent-event viewer (plain HTTP — bound to 127.0.0.1 by default; do not expose to an untrusted network) |
| 48322 | TCP | CloudXR WSS proxy (WebRTC profiles; unused by native Apple clients) |

(onnx-runtime-telemetry)=
## ONNX Runtime telemetry

The voice pipeline uses ONNX Runtime through `xr-ai-vad` for Silero VAD.
ONNX Runtime 1.31 enables native 1DS telemetry by default in the inspected
official Python 3.12 wheels for Linux x86_64 and aarch64 and macOS arm64.
This includes an outbound HTTPS uploader to Microsoft's telemetry service and
a persistent local device identifier, whose hashed value is sent with telemetry.
Other platforms and custom builds require separate verification.

If outbound ONNX Runtime telemetry is unwanted, set `ORT_DISABLE_TELEMETRY=1`
in the launch environment **before starting the process**. For example, from
the repository root:

```bash
export ORT_DISABLE_TELEMETRY=1
cd agent-samples/simple-vlm-example
uv run --locked python main.py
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
sudo ufw allow 7883/tcp     # LiveKit HTTPS and WSS
sudo ufw allow 8080/tcp     # HTTPS frontend
sudo ufw allow 48322/tcp    # CloudXR (xr-render-demo)
sudo ufw reload
```

These rules intentionally omit port 7880. The generated LiveKit configuration
does not set `bind_addresses`, and the container uses host networking, so the
plaintext listener can accept connections on the host's network interfaces.
Merely omitting an allow rule protects it only when the host firewall and any
cloud security group reject other inbound traffic. Browsers and mobile clients
use the LiveKit service at `wss://<host>:7883`.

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

WebRTC media goes directly to LiveKit. LiveKit needs to advertise an ICE address that clients can reach on ports 7881 and
7882. On a cloud VM whose network interface has only a private address, enable
STUN-based public-IP discovery in the sample's `livekit_server.yaml`:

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
must be listed in the certificate's SAN via `extra_sans`. Refer to
[TLS for the web client](#tls-for-the-web-client) below.

## Service configuration

The samples start their bundled LiveKit service and serve the browser page when
the sample profile uses one. The optional `--hub-config PATH` selects the
DeviceIOHub YAML. LiveKit and the frontend continue to use their own sample
configurations.

For example, after starting Simple VLM’s model services:

```bash
cd agent-samples/simple-vlm-example
uv run --locked python main.py --hub-config /srv/xr-ai/hub.yaml
```

The selected file replaces the sample hub YAML. A relative CLI filename
resolves against the launch directory.

For an independently deployed LiveKit server, run DeviceIOHub as a standalone
service. See {ref}`run-deviceiohub` for the token and signaling settings.

## RHEL, Fedora, or CentOS (`firewall-cmd`)

```bash
sudo firewall-cmd --permanent --add-port=7881/tcp
sudo firewall-cmd --permanent --add-port=7882/udp
sudo firewall-cmd --permanent --add-port=7883/tcp
sudo firewall-cmd --permanent --add-port=8080/tcp
sudo firewall-cmd --permanent --add-port=48322/tcp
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

The stock frontend serves HTTPS on port 8080. Clients fetch tokens and connect
over WSS directly to LiveKit on port 7883. Both use a shared development CA and
server leaf under `~/.local/share/xr-ai/`. Download only the public root from
`/cert` and install it once on each client. This lets browsers trust both
origins when they fetch tokens and connect to WSS.

Set `cert_file` and `key_file` in each listener's YAML and disable
`development_tls` to use an operator-managed certificate. For development
names or addresses absent from the local interfaces, set `extra_sans` in
LiveKit YAML and restart the sample. This can renew the shared leaf while
retaining the development root.

(linux-native-certificate-trust)=
### Linux native certificate trust

The native C++ client validates the hub through the Linux system CA bundle.
Before connecting, ensure the address passed to `--host` appears in the server
leaf's subject alternative names. If the native client uses another IP address
or DNS name, configure `extra_sans` and restart the sample to regenerate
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
certificate with one from a public CA by setting `cert_file` and `key_file`
in the LiveKit and frontend configurations.
