# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""
Shared pytest fixtures for xr-ai multi-client / multi-agent tests.

The IPC suite (hub + connectors + processor endpoints) does **not** require
LiveKit, Docker, or NVENC — it talks to ZMQ over ``ipc://`` sockets only.
This keeps the bulk of the multi-client / multi-agent coverage runnable on
a developer laptop in seconds.

Fixtures
--------
``hub_addrs``           — fresh ``(pull, pub)`` ZMQ addresses for each test.
``hub``                 — a running :class:`HubEndpoint`.
``make_connector``      — factory yielding fresh :class:`ConnectorEndpoint`s
                          tied to ``hub_addrs`` (each represents one client
                          with a ring buffer created during registration).
``make_processor``      — factory yielding fresh :class:`ProcessorEndpoint`s
                          (each represents one agent / consumer).
``settle``              — small ``await asyncio.sleep`` that lets ZMQ
                          PUB/SUB plumbing flush a pending message.
"""
from __future__ import annotations

import asyncio
import tempfile
import uuid
from typing import AsyncIterator, Callable

import pytest

from _helpers_docker_cleanup import (
    scoped_gpu_test_containers,
)
from xr_ai_vllm._docker import TEST_SESSION_ENV
from xr_ai_hub          import ProcessorEndpoint
from device_io_hub.ipc     import ConnectorEndpoint, HubEndpoint


def pytest_configure(config):
    config.addinivalue_line(
        "markers",
        "gpu: requires local GPU / Docker / NVENC; skipped in CI",
    )


# ── between-test container cleanup ──────────────────────────────────────────

# A nested pytest invocation must not inherit its parent's ownership.
_TEST_SESSION_ID = uuid.uuid4().hex


@pytest.hookimpl(trylast=True)
def pytest_collection_modifyitems(config, items):
    if (
        config.getoption("numprocesses", default=0)
        or hasattr(config, "workerinput")
    ) and any(item.get_closest_marker("gpu") is not None for item in items):
        raise pytest.UsageError("GPU tests require serial execution; do not use pytest -n")


@pytest.fixture(autouse=True)
def _scoped_container_cleanup_for_gpu_tests(request, monkeypatch):
    """For `gpu` tests: remove only containers *this session* launched, before
    and after each test, so a flaky test's leftover container can't OOM the
    next one on a persistent GPU runner.

    Test-level `finally` blocks already call `stop_persistent_servers`. This
    fixture also handles test and fixture failures, but cannot run after SIGKILL.
    A later session leaves those leaked containers alone and skips until an
    operator removes them. All GPU tests skip for foreign running or stopped
    model containers, even GPU tests that do not launch a server. No-op for
    non-GPU tests.
    """
    if request.node.get_closest_marker("gpu") is None:
        yield
        return
    monkeypatch.setenv(TEST_SESSION_ENV, _TEST_SESSION_ID)
    with scoped_gpu_test_containers(_TEST_SESSION_ID):
        yield


# ── address fixtures ────────────────────────────────────────────────────────


@pytest.fixture
def hub_addrs(tmp_path) -> tuple[str, str]:
    """Return a unique (pull, pub) pair so tests never collide on sockets."""
    uid  = uuid.uuid4().hex[:8]
    pull = f"ipc://{tmp_path}/hub_in_{uid}"
    pub  = f"ipc://{tmp_path}/hub_pub_{uid}"
    return pull, pub


# ── hub fixture ─────────────────────────────────────────────────────────────


@pytest.fixture
async def hub(hub_addrs) -> AsyncIterator[HubEndpoint]:
    pull, pub = hub_addrs
    ep = HubEndpoint(pull_addr=pull, pub_addr=pub)
    task = asyncio.create_task(ep.run(), name="hub")
    try:
        await asyncio.sleep(0.05)  # let bind() complete
        yield ep
    finally:
        ep.stop()
        # Run loop checks `_running` only after the next recv(); send a sentinel
        # via PULL by closing the socket — easier to just cancel the task here.
        task.cancel()
        try:
            await task
        except (asyncio.CancelledError, Exception):
            pass
        ep.close()


# ── connector / processor factories ─────────────────────────────────────────


@pytest.fixture
async def make_connector(hub_addrs):
    """Factory creating client-side ``ConnectorEndpoint``s wired to the hub.

    Each call yields a fresh connector with a unique shared-memory name;
    its ring buffer is created when registration begins.
    The fixture cleans up every connector it produced when the test exits.
    """
    pull, pub = hub_addrs
    created: list[ConnectorEndpoint] = []

    def _make(connector_id: str | None = None) -> ConnectorEndpoint:
        cid  = connector_id or f"conn_{uuid.uuid4().hex[:8]}"
        # Use a short shm name to stay under POSIX limits.
        shm  = f"xr_test_{uuid.uuid4().hex[:10]}"
        ep   = ConnectorEndpoint(
            push_addr=pull,
            sub_addr=pub,
            connector_id=cid,
            shm_name=shm,
            num_slots=4,
            max_frame_bytes=64 * 1024,
        )
        created.append(ep)
        return ep

    yield _make

    for ep in created:
        ep.stop()
        try:
            ep.close()
        except Exception:
            pass


@pytest.fixture
async def make_processor(hub_addrs):
    """Factory creating consumer-side :class:`ProcessorEndpoint`s.

    Each instance gets its own background ``run()`` task; tearing the
    fixture down stops and closes every processor it produced.

    All keyword arguments are forwarded straight to ``ProcessorEndpoint``
    (e.g. ``filter=Subscribe.AUDIO`` or ``auto_subscribe=False``).
    """
    pull, pub = hub_addrs
    created: list[tuple[ProcessorEndpoint, asyncio.Task]] = []

    def _make(**kwargs) -> ProcessorEndpoint:
        ep = ProcessorEndpoint(sub_addr=pub, push_addr=pull, **kwargs)
        task = asyncio.create_task(ep.run(), name=f"proc_{uuid.uuid4().hex[:6]}")
        created.append((ep, task))
        return ep

    yield _make

    for ep, task in created:
        ep.stop()
        task.cancel()
        try:
            await task
        except (asyncio.CancelledError, Exception):
            pass
        ep.close()


# ── helpers ─────────────────────────────────────────────────────────────────


@pytest.fixture
def settle() -> Callable[[], "asyncio.Future[None]"]:
    """Coroutine that waits long enough for a PUB/SUB hop to drain."""
    async def _settle() -> None:
        # ZMQ PUB/SUB inproc/ipc is fast but not synchronous; ~50 ms is the
        # smallest interval that's been reliably non-flaky in CI for the
        # other ZMQ-based suites in this repo.
        await asyncio.sleep(0.05)
    return _settle


@pytest.fixture
def _streaming_models(monkeypatch):
    """Drive the live adapter with generated features and stubbed NeMo models."""
    import sys
    from types import ModuleType, SimpleNamespace

    import torch

    activity = []
    asr_calls = []
    masks = []
    cache_allocations = []
    encodes = []
    text = [""]

    class Adapter:
        def __init__(self, cfg, asr, diar):
            self.instance_manager = SimpleNamespace()
            self.diar = diar.sortformer_modules

        def _forward_diarization_streaming_step(self, features, lengths, drop):
            state = self.instance_manager.diar_states.streaming_state
            state.max_attention_frames = max(
                state.max_attention_frames, state.spkcache_frames + state.fifo_frames + self.diar.chunk_len,
            )
            state.fifo_frames += self.diar.chunk_len
            if state.fifo_frames > self.diar.fifo_len:
                popped = min(
                    max(self.diar.spkcache_update_period, state.fifo_frames - self.diar.fifo_len), state.fifo_frames,
                )
                state.fifo_frames -= popped
                state.spkcache_frames = min(self.diar.spkcache_len, state.spkcache_frames + popped)
            predictions = torch.zeros(1, 2, 8)
            predictions[:, :, activity] = 1
            previous = self.instance_manager.diar_states.diar_pred_out_stream
            return state, torch.cat((previous, predictions), dim=1)

        def forward_pre_encoded(self, features, lengths, drop):
            assert drop == 2
            encodes.append(drop)
            return torch.zeros(1, 2, 128), torch.tensor([2])

    class Buffer:
        def __init__(self, **kwargs):
            pass

        def preprocess_audio(self, audio, device):
            return torch.zeros(1, 128, 16, device=device), torch.tensor([16], device=device)

    def initial_cache(*, batch_size):
        cache_allocations.append(batch_size)
        return torch.zeros(1, 1, 2), torch.zeros(1, 1, 2), torch.tensor([0])

    from dataclasses import dataclass, field

    @dataclass
    class Hypothesis:
        score: float = 0.0
        y_sequence: object = field(default_factory=list)
        dec_state: object = None
        last_token: object = None
        biasing_cfg: object = None
        text: str = ""

    def decode(**kwargs):
        asr_calls.append(kwargs)
        previous = kwargs["previous_hypotheses"]
        state = dict(previous[0].dec_state) if previous else {"text": "", "active": False}
        # Utterance-final padding is zero audio: it carries no new words.
        active = bool(masks[-1][0].any()) and not kwargs["keep_all_outputs"]
        if active and not state["active"]:
            state["text"] = ""
        current = text[0] if active else state["text"]
        prefix = state["text"]
        emitted = current[len(prefix) :] if current.startswith(prefix) else current
        state.update(text=current, active=active)
        hyp = Hypothesis(y_sequence=torch.tensor([ord(c) for c in emitted]), dec_state=state, text=current)
        return (None, [hyp], *initial_cache(batch_size=1), [hyp])

    for name, symbol, value in [
        ("nemo.collections.asr.parts.utils.multispk_transcribe_utils", "SpeakerTaggedASR", Adapter),
        ("nemo.collections.asr.parts.utils.streaming_utils", "CacheAwareStreamingAudioBuffer", Buffer),
        ("nemo.collections.asr.parts.utils.rnnt_utils", "Hypothesis", Hypothesis),
    ]:
        module = ModuleType(name)
        setattr(module, symbol, value)
        monkeypatch.setitem(sys.modules, name, module)

    models = SimpleNamespace(
        cfg={},
        device=torch.device("cpu"),
        precision="float32",
        cache_samples=0,
        hop_samples=2560,
        nframes=2,
        history_hops=35,
        final_padding_hops=2,
        asr=SimpleNamespace(
            encoder=SimpleNamespace(
                get_initial_cache_state=initial_cache,
                streaming_cfg=SimpleNamespace(valid_out_len=2, drop_extra_pre_encoded=2),
            ),
            set_speaker_targets=lambda target, others: masks.append((target.clone(), others.clone())),
            conformer_stream_step=decode,
            tokenizer=SimpleNamespace(ids_to_text=lambda ids: "".join(chr(i) for i in ids)),
        ),
        diar=SimpleNamespace(
            sortformer_modules=SimpleNamespace(
                spkcache_len=264,
                fifo_len=264,
                chunk_len=2,
                spkcache_update_period=222,
                init_streaming_state=lambda **kwargs: SimpleNamespace(
                    spkcache_frames=0, fifo_frames=0, max_attention_frames=0,
                ),
            )
        ),
        encodes=encodes,
    )
    return models, activity, asr_calls, masks, cache_allocations, text
