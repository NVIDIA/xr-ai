<!--
  SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
  SPDX-License-Identifier: Apache-2.0
-->

# Requirements

## Overview

Hardware and software prerequisites for the hub, model services, and sample
clients. Requirements differ depending on which sample you run and whether
inference is local or hosted.

## Hardware

The bundled GPU profiles target two 48 GB NVIDIA Ada GPUs, a single NVIDIA RTX PRO
6000 Blackwell workstation GPU, or an NVIDIA DGX Spark with 128 GB of unified
memory. The bundled DGX Spark profile requires 128 GB and does not support
64 GB configurations. Each listed topology has enough GPU-visible memory to
run the full model stack locally. These profiles are turnkey presets, not a hardware allowlist: you can run on other compatible NVIDIA GPUs by
tuning the per-server GPU-memory split. Refer to [Running on other
GPUs](#running-on-other-gpus) below.

If you prefer not to run models on local hardware, point the worker configuration
at cloud NIM or model endpoints. This removes the local model-service allocation,
but the DeviceIOHub host still needs an NVIDIA GPU and driver that expose NVENC and
NVDEC.

| Sample | Local GPU-visible memory needed |
|---|---|
| Local model stacks | Depends on the sample and its selected models |
| simple-vlm-example (requires model services) | Uses the model-services allocation |
| conversation-example (requires model services) | Uses the model-services allocation |
| lab-instrument-monitoring (requires model services) | Uses the model-services allocation |
| tea-making-sample (requires model services) | Uses the model-services allocation |
| xr-render-demo (requires model services) | Model allocation plus ~2 GB for CloudXR and the hub |
| procedure-capture-guide (requires model services) | Uses the model-services allocation |
| Hub only | No model allocation; NVENC and NVDEC are still required |

## Software

| Requirement | Version | Notes |
|---|---|---|
| OS | Linux | Ubuntu 22.04 or 24.04 recommended; WSL2 is not officially supported (refer to [Windows (WSL2)](#windows-wsl2) below) |
| Python | 3.11 through 3.14 | the non-GPU test suite covers this range; CloudXR runtime, OpenXR service, and Magpie TTS stop at 3.13, and each project's `requires-python` declaration is authoritative |
| [uv](https://docs.astral.sh/uv/) | latest | required for source samples and checkout service commands |
| NVIDIA driver | 580+ | CUDA 13.x minor-version compatibility floor, including 13.5; PTX and newer CUDA features can require a newer driver (refer to the qualification note below); also required for DeviceIOHub hardware codecs |
| Docker | 24+ | required by the checked-in model-server profiles, which use vLLM containers from NGC and Docker Hub |
| NVIDIA Container Toolkit | latest | required, with the `nvidia` runtime registered in Docker; refer to {ref}`docker-host-setup` |
| Node.js | 20.19.0+ with npm | required for xr-render-demo's default WebRTC profile: the orchestrator builds the web vendor bundle on first run |

NVIDIA documents driver 580 as the [CUDA 13.x minor-version compatibility
floor](https://docs.nvidia.com/deploy/cuda-compatibility/minor-version-compatibility.html),
with limits for PTX compilation and newer CUDA features. This floor does not
establish that the NGC 26.11 release works on driver 580 for every model or
GPU. Qualify the CUDA 13.5 image on the deployment driver; upgrade the driver
if its PTX or feature requirements exceed minor-version compatibility.

For local development, `uv` prepares the sample
and each selected service in separate environments. Install required
system libraries and runtimes for your hardware. To install `uv`:

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
```

(docker-access-and-nvidia-runtime-including-dgx-spark)=
(docker-host-setup)=
### Docker access and NVIDIA runtime

Complete these checks on the model-server host before launching a stack. They
also apply to DGX Spark: having Docker and the NVIDIA Container Toolkit installed
does not guarantee that your login can access Docker or that its `nvidia` runtime
is registered.

#### Docker access

Run this command without `sudo`, in the same login session that will launch
the sample's model-server command:

```bash
docker ps
```

The command must succeed; an empty container list is valid. If it reports
permission denied for `/var/run/docker.sock`, add your user to the Docker group:

```bash
sudo usermod -aG docker "$USER"
```

Log out completely and log back in, or disconnect and reconnect your SSH
session, then retry `docker ps` without `sudo`. If the session still has not
picked up the new group membership, reboot the host. Opening another terminal
in the same desktop session does not refresh its group membership.

For an immediate alternative after adding your user to the group, run
`newgrp docker` to start a shell with the updated group. Run `docker ps` and
launch the sample's model-server command from that shell; existing terminals and applications
keep their previous group membership.

The `docker` group grants root-level privileges; refer to
[Docker's Linux post-installation instructions](https://docs.docker.com/engine/install/linux-postinstall/)
for group creation if needed and access details.

#### NVIDIA runtime

Check Docker's registered runtimes without `sudo`:

```bash
docker info --format '{{json .Runtimes}}'
```

The command must succeed. If it lists `nvidia`, continue to the GPU smoke test
below without reconfiguring or restarting Docker. If `nvidia` is absent, check
that the toolkit is installed:

```bash
nvidia-ctk --version
```

If the toolkit command is missing, follow the Ubuntu installation steps in the
[NVIDIA Container Toolkit installation guide](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html).
Installing the toolkit and registering its runtime in Docker are separate steps.

When `nvidia` is absent, register it and restart Docker. Schedule this restart
when other container workloads can be interrupted:

```bash
sudo nvidia-ctk runtime configure --runtime=docker
sudo systemctl restart docker
docker info --format '{{json .Runtimes}}'
```

The final command must succeed without `sudo` and list an `nvidia` runtime.
The model-server wrappers explicitly request that runtime; installing the
toolkit alone is insufficient.

Verify GPU access from a container, also without `sudo`:

```bash
docker run --rm --runtime=nvidia -e NVIDIA_VISIBLE_DEVICES=all \
  nvidia/cuda:13.0.3-base-ubuntu24.04 nvidia-smi
```

The output must list the host GPU. After these checks pass, follow the
{doc}`model-server quickstart <quickstart>`. For cleanup errors or an unknown
runtime, refer to {doc}`/guides/troubleshooting`.

## GPU-profile prerequisites

On DGX Spark, run `sudo apt install python3-dev` before `uv sync --locked`.

All bundled GPU profiles inherit the vLLM services’ Docker default. The
container includes nvcc and FlashInfer. If you set `vllm_backend: pip` for a
service, refer to {doc}`/guides/troubleshooting` for the host CUDA toolchain
prerequisite.

If `uv sync --locked` or the VLM fails on first run, refer to the troubleshooting guide.

## Windows (WSL2)

WSL2 is not an officially supported or tested platform. The notes below come
from a single field report (Windows 11, RTX PRO 6000 Blackwell, Ubuntu WSL2
distribution with in-distro Docker Engine) and may not generalize to other
setups:

- **the shared model stack and simple-vlm-example ran end-to-end** in that
  configuration. Docker Desktop's WSL integration did not work for this
  stack: `--network host` attaches containers to the Docker Desktop VM's
  network namespace, not the distribution's, so LiveKit signaling succeeds
  but WebRTC media never flows (clients drop after ~18 s).
- **xr-render-demo cannot run under WSL2.** The WSL2 GPU stack is compute-only
  (CUDA, NVENC, NVML) with no Vulkan ICD, so Vulkan falls back to the llvmpipe
  software rasterizer and the `VK_KHR_external_semaphore_fd` and
  `VK_KHR_external_fence_fd` device extensions CloudXR Runtime requires are
  unavailable. This sample needs bare-metal Linux.
- **NAT networking (the WSL default) limits the stack to a browser on the
  same Windows machine.** The WSL `eth0` address is on a host-internal
  virtual subnet that other devices on the LAN cannot reach, and Windows'
  NAT port forwarding (`netsh portproxy`) is TCP-only, so external clients
  (headset, phone) have no WebRTC media path into a NAT-mode WSL VM.
  Reaching them would require mirrored networking (untested with this stack,
  and subject to the port-8000 collision below).
- **For that same-machine browser under NAT, localhost forwarding is TCP
  only**: signaling works via `localhost` but WebRTC media silently fails.
  Open the web client at the WSL distribution's `eth0` address instead (note
  it can change across reboots). Microphone capture needs a secure context.
  Prefer the hub's default HTTPS web server (`https://<eth0-ip>:8080`): an HTTPS
  origin is a secure context once you trust the hub's development root CA
  (download it from `https://<eth0-ip>:8080/cert`, or copy
  `~/.local/share/xr-ai/root-ca.crt` out of the WSL filesystem via
  `\\wsl$\`, then install it into the Windows certificate store) or click through
  the browser warning. On a plain-HTTP path (the legacy token server, or
  `web_server_tls: false`), the report's verified workaround is
  whitelisting the exact origin in
  `chrome://flags/#unsafely-treat-insecure-origin-as-secure`; the HTTPS route
  was not exercised in the report.
- **Mirrored networking collides with the token server**: Windows' IP Helper
  service occupies port 8000. Refer to the `token_server_port` note in
  `services/device-io-hub/device_io_hub.yaml`.

## Running on other GPUs

A GPU profile selects placement and memory settings for a hardware configuration.
Each sample keeps `model-servers/yaml/<profile>.yaml` with one section per installed
service command. Each model service supplies the defaults for any settings
omitted from its section. The key settings are

- `cuda_visible_devices` — which physical GPU each server runs on (for example,
  a profile for two GPUs can place some servers on GPU `0` and others on GPU `1`).
- `gpu_memory_utilization` — the fraction used to size the KV cache automatically
  when `kv_cache_memory_bytes` is absent. When explicit cache bytes are present,
  vLLM still uses the fraction for its initial free-memory admission check, but
  it does not size or cap the cache with that fraction.
- `kv_cache_memory_bytes` — an optional fixed KV-cache allocation. The bundled
  profiles set it for Cosmos and Nemotron Omni to make resident cache capacity
  deterministic. This intentionally bounds capacity; it is not a cap on the
  model server's total GPU memory use.

To run on a GPU that is not one of the presets, copy the closest profile
YAML file in the sample source, give it a new name and adjust its settings.
The launcher reads the profile from the sample directory at startup.

1. Set `cuda_visible_devices` in each server entry to your GPU index, or spread
   the servers across the GPUs you have.
2. For a server without explicit cache bytes, tune `gpu_memory_utilization` so
   the automatically sized allocations fit alongside the colocated services.
   For a server with explicit cache bytes, tune `kv_cache_memory_bytes` to the
   required resident token capacity and keep `gpu_memory_utilization` as an
   admission threshold appropriate for the target GPU.
3. Check vLLM's startup log for the resulting GPU KV-cache token capacity and
   maximum concurrency. `max_num_seqs` is a scheduling limit, not a guarantee
   that every admitted sequence can simultaneously occupy `max_model_len`
   tokens; requests beyond resident capacity can queue, preempt, or recompute.
4. If you change `max_model_len`, recalculate the fixed cache so at least one
   maximum-length request fits, increase it for the desired resident
   concurrency, and cold-start the full profile on the target hardware. On
   lower-memory GPUs, running fewer models concurrently may also be necessary.

Then select the reviewed profile explicitly. For example, from
the repository root:

```bash
cd agent-samples/simple-vlm-example/model-servers
uv run --locked python main.py \
  --gpu-profile <profile-name>
```

Automatic detection intentionally accepts only bundled profiles whose hardware
requirements are known to match. `--gpu-profile` bypasses that selection for a
profile you have explicitly copied and tuned; it does not validate that the model
servers fit the selected devices.

```{note}
The model weights are independent of the GPU. Any compatible NVIDIA GPU with
enough memory for the models you load can run the stack; the profiles only encode
where each server lands and how much memory it claims.
```

## Network

Open the firewall ports listed in the networking guide before connecting from
another machine.

```{warning}
UDP 7882 is a silent-failure path: signaling succeeds but media frames are
dropped if it is closed.
```
