// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

/**
 * @fileoverview Shared StreamKit app core — logic common to all web clients.
 *
 * Exports parameterised versions of every action and render helper so that
 * each client app (web/App/app.js, web-xr/App/app.js, …) can import what it
 * needs and extend only what it needs to change.  No module-level state lives
 * here — callers own their `model` object and pass it in.
 *
 * All web clients (web/App/app.js, web-xr/App/app.js, …) import from this
 * module and extend only what they need to change.
 *
 * @module App/core
 */

import {
  StreamSession,
  ConnectionState,
  StreamError,
  AudioConfig,
  MicrophoneMode,
  CameraConfig,
  SessionConfig,
  BackendConfiguration,
  LiveKitConfig,
} from '/StreamKit/index.js';

// ─────────────────────────────────────────────────────────────────────────────
// Pure helpers
// ─────────────────────────────────────────────────────────────────────────────

/** @param {string} id @returns {HTMLElement} */
export const $ = (id) => document.getElementById(id);

/** @param {string} s @returns {string} */
export function escapeHtml(s) {
  return s
    .replace(/&/g, '&amp;')
    .replace(/</g, '&lt;')
    .replace(/>/g, '&gt;')
    .replace(/"/g, '&quot;');
}

/** @returns {boolean} */
export function isQuestBrowser() {
  return /OculusBrowser/.test(navigator.userAgent || '');
}

const CAMERA_MODE_KEY = 'streamkit.cameraMode';
const CAMERA_MODES = new Set(['off', 'on-demand', 'live']);

function loadCameraMode() {
  try {
    const saved = window.localStorage?.getItem(CAMERA_MODE_KEY);
    return CAMERA_MODES.has(saved) ? saved : 'off';
  } catch {
    return 'off';
  }
}

function saveCameraMode(mode) {
  try {
    window.localStorage?.setItem(CAMERA_MODE_KEY, mode);
  } catch { /* Storage can be unavailable in private or embedded contexts. */ }
}

function fallBackToCameraOff(model) {
  if (model.cameraMode !== 'live'
      || model.connectionState !== ConnectionState.CONNECTED) return;
  model.cameraMode = 'off';
  saveCameraMode('off');
  if (model.session) model.session.onImageCaptureRequested = null;
}

// ─────────────────────────────────────────────────────────────────────────────
// Camera enumeration
// ─────────────────────────────────────────────────────────────────────────────

// Chromium appends the USB vendor:product id to camera labels, e.g.
// "MacBook Pro Camera (0000:0001)". It's a disambiguator, not part of the
// name — strip the trailing hex identifier so the picker reads cleanly.
function stripCameraId(label) {
  return (label || '').replace(/\s*\([0-9a-fA-F]{4}:[0-9a-fA-F]{4}\)\s*$/, '').trim();
}

/**
 * Queries available video input devices and updates `model.cameras`.
 *
 * @param {object} model
 * @param {() => void} render
 * @returns {Promise<void>}
 */
export async function enumerateCameras(model, render) {
  if (!navigator.mediaDevices?.enumerateDevices) return;
  try {
    let devices = await navigator.mediaDevices.enumerateDevices();
    let cameras = devices.filter(d => d.kind === 'videoinput');

    if (cameras.length > 0 && !cameras.some(d => d.deviceId)) {
      try {
        const stream = await navigator.mediaDevices.getUserMedia({ video: true, audio: false });
        stream.getTracks().forEach(t => t.stop());
        devices  = await navigator.mediaDevices.enumerateDevices();
        cameras  = devices.filter(d => d.kind === 'videoinput');
      } catch { /* permission denied — proceed with anonymous devices */ }
    }

    // Accessing a non-passthrough camera on Quest breaks the mediaDevices stack
    // until headset reboot, so this filters the camera picker to passthrough only.
    if (isQuestBrowser()) {
      cameras = cameras.filter(d => !/\bfront\b/i.test(d.label));
    }

    const list = cameras.map((d, i) => ({
      deviceId: d.deviceId,
      label:    stripCameraId(d.label) || `Camera ${i + 1}`,
    }));

    model.cameras = list;
    if (list.length > 0 && !list.some(c => c.deviceId === model.selectedCameraId)) {
      model.selectedCameraId = list[0].deviceId;
    }
    render();
  } catch { /* enumerateDevices not available */ }
}

// ─────────────────────────────────────────────────────────────────────────────
// Base model factory
// ─────────────────────────────────────────────────────────────────────────────

/**
 * Returns the base model fields shared by all clients.
 * Callers spread this and add their own extensions.
 *
 * @returns {object}
 */
export function createBaseModel() {
  return {
    liveKitURL:      '',
    tokenServerURL:  '',
    defaultTokenURL: '',
    token:           '',
    identity:        'web-client',
    audioMode:       MicrophoneMode.VOICE_PROCESSING,
    /** @type {import('/StreamKit/index.js').StreamSession|null} */
    session:          null,
    connectionState:  ConnectionState.DISCONNECTED,
    isAudioActive:    false,
    isCameraActive:   false,
    /** @type {'off'|'on-demand'|'live'} */
    cameraMode:        loadCameraMode(),
    /** @type {Promise<void>|null} Serializes camera start/stop mode transitions. */
    cameraModeTransition: null,
    /** @type {((request: {signal: AbortSignal}) => Promise<object>)|null} */
    imageCaptureHandler: null,
    /** @type {Array<{deviceId: string, label: string}>} */
    cameras:           [],
    /** @type {string|null} */
    selectedCameraId:  null,
    /** @type {string|null} */
    agentStatus:       null,
    /** @type {import('/StreamKit/index.js').NetworkMetrics|null} */
    networkMetrics:    null,
    /** @type {Array<{id: string, text: string, timestamp: Date}>} */
    receivedMessages:  [],
    /** @type {string|null} */
    lastError:         null,
    /** @type {'idle'|'starting'|'capturing'|'captured'|'failed'} */
    captureState:      'idle',
    /** @type {string|null} */
    capturedImageURL:  null,
    /** @type {Date|null} */
    capturedAt:        null,
    captureSequence:   0,
  };
}

function renderNetworkMetrics(model) {
  const quality = $('network-quality');
  if (!quality) return;

  const isConnected = model.connectionState === ConnectionState.CONNECTED;
  const metrics = model.networkMetrics;
  quality.textContent = isConnected && metrics
    ? metrics.quality[0].toUpperCase() + metrics.quality.slice(1)
    : '—';
  $('network-rtt').textContent = isConnected && metrics?.roundTripTimeMs != null
    ? `${Math.round(metrics.roundTripTimeMs)} ms`
    : '—';
  $('network-jitter').textContent = isConnected && metrics?.receiveJitterMs != null
    ? `${Math.round(metrics.receiveJitterMs)} ms`
    : '—';
}

// ─────────────────────────────────────────────────────────────────────────────
// Base render
// ─────────────────────────────────────────────────────────────────────────────

/**
 * Renders all base DOM elements from `model`.  Clients with extra panels call
 * this first, then render their own additions.
 *
 * @param {object} model
 */
export function renderBase(model) {
  const state = model.connectionState;
  const isDisconnected  = state === ConnectionState.DISCONNECTED;
  const isConnected     = state === ConnectionState.CONNECTED;
  const isTransitioning = state === ConnectionState.CONNECTING
                       || state === ConnectionState.RECONNECTING;

  // ── State badge ────────────────────────────────────────────────────────────
  const dot   = $('state-dot');
  const label = $('state-label');

  dot.className = 'state-dot';
  switch (state) {
    case ConnectionState.DISCONNECTED:
      dot.classList.add('disconnected');
      label.textContent = 'Disconnected';
      break;
    case ConnectionState.CONNECTING:
      dot.classList.add('connecting');
      label.textContent = 'Connecting…';
      break;
    case ConnectionState.CONNECTED:
      dot.classList.add('connected');
      label.textContent = 'Connected';
      break;
    case ConnectionState.RECONNECTING:
      dot.classList.add('reconnecting');
      label.textContent = 'Reconnecting…';
      break;
  }

  // ── Config inputs ──────────────────────────────────────────────────────────
  const configDisabled = !isDisconnected;
  for (const id of ['livekit-url-input', 'token-input', 'token-url-input', 'identity-input']) {
    const el = $(id);
    el.disabled = configDisabled;
    el.closest('.field-row')?.classList.toggle('dimmed', configDisabled);
  }

  // ── Connect button ─────────────────────────────────────────────────────────
  const connectBtn = $('connect-btn');
  if (isDisconnected) {
    connectBtn.textContent = 'Connect';
    connectBtn.className   = 'btn btn-primary';
    connectBtn.disabled    = false;
  } else if (isTransitioning) {
    connectBtn.textContent = state === ConnectionState.CONNECTING ? 'Connecting…' : 'Reconnecting…';
    connectBtn.className   = 'btn btn-secondary';
    connectBtn.disabled    = true;
  } else {
    connectBtn.textContent = 'Disconnect';
    connectBtn.className   = 'btn btn-destructive';
    connectBtn.disabled    = false;
  }

  // ── Audio ──────────────────────────────────────────────────────────────────
  const audioBtn        = $('audio-btn');
  const audioStatus     = $('audio-status');
  const audioModeSelect = $('audio-mode-select');

  audioBtn.disabled        = !isConnected;
  audioModeSelect.disabled = model.isAudioActive;
  if (model.isAudioActive) {
    audioBtn.textContent    = 'Stop Microphone';
    audioBtn.className      = 'btn btn-destructive';
    audioStatus.textContent = 'Live';
    audioStatus.className   = 'status-text status-active';
  } else {
    audioBtn.textContent    = 'Start Microphone';
    audioBtn.className      = 'btn btn-secondary';
    audioStatus.textContent = isConnected ? 'Idle' : 'Not connected';
    audioStatus.className   = 'status-text status-idle';
  }

  // ── Camera ─────────────────────────────────────────────────────────────────
  const cameraModeSelect = $('camera-mode-select');
  const cameraStatus = $('camera-status');

  cameraModeSelect.value = model.cameraMode;
  if (model.isCameraActive) {
    cameraStatus.textContent = 'Streaming';
    cameraStatus.className   = 'status-text status-active';
  } else if (model.cameraMode === 'on-demand') {
    cameraStatus.textContent = isConnected ? 'On demand' : 'Not connected';
    cameraStatus.className   = isConnected
      ? 'status-text status-active'
      : 'status-text status-idle';
  } else if (model.cameraMode === 'live') {
    cameraStatus.textContent = isConnected ? 'Starting…' : 'Not connected';
    cameraStatus.className   = 'status-text status-idle';
  } else {
    cameraStatus.textContent = 'Off';
    cameraStatus.className   = 'status-text status-idle';
  }

  const captureIndicator = $('capture-indicator');
  if (captureIndicator) {
    const captureStatus = $('capture-status');
    const captureThumbnail = $('capture-thumbnail');
    const labels = {
      idle: '',
      starting: 'Starting camera…',
      capturing: 'Capturing frame…',
      captured: model.capturedAt
        ? `Captured ${model.capturedAt.toLocaleTimeString()}`
        : 'Frame captured',
      failed: 'Capture failed',
    };
    captureIndicator.classList.toggle('active', model.captureState !== 'idle');
    captureIndicator.dataset.state = model.captureState;
    captureStatus.textContent = labels[model.captureState] ?? '';
    if (model.capturedImageURL) {
      captureThumbnail.src = model.capturedImageURL;
      captureThumbnail.hidden = false;
    } else {
      captureThumbnail.removeAttribute('src');
      captureThumbnail.hidden = true;
    }
  }

  // ── Camera selector ────────────────────────────────────────────────────────
  const selectRow = $('camera-select-row');
  const camSelect = $('camera-select');

  if (model.cameras.length >= 1) {
    selectRow.style.display = '';
    const currentIds = [...camSelect.options].map(o => o.value).join(',');
    const newIds     = model.cameras.map(c => c.deviceId).join(',');
    if (currentIds !== newIds) {
      camSelect.innerHTML = model.cameras
        .map(c => `<option value="${escapeHtml(c.deviceId)}">${escapeHtml(c.label)}</option>`)
        .join('');
    }
    camSelect.value    = model.selectedCameraId ?? '';
    camSelect.disabled = model.isCameraActive;
  } else {
    selectRow.style.display = 'none';
  }

  // ── Agent status (optional — some clients replace this with their own UI) ──
  const agentDot   = $('agent-status-dot');
  const agentLabel = $('agent-status-label');

  if (agentDot && agentLabel) {
    if (!isConnected) {
      agentDot.className     = 'state-dot disconnected';
      agentLabel.textContent = '—';
    } else if (model.agentStatus === 'loading') {
      agentDot.className     = 'state-dot connecting';
      agentLabel.textContent = 'Starting…';
    } else if (model.agentStatus === 'processing') {
      agentDot.className     = 'state-dot connecting';
      agentLabel.textContent = 'Processing…';
    } else if (model.agentStatus === 'ready' || model.agentStatus === 'idle') {
      agentDot.className     = 'state-dot connected';
      agentLabel.textContent = model.agentStatus === 'ready' ? 'Ready' : 'Idle';
    } else {
      agentDot.className     = 'state-dot disconnected';
      agentLabel.textContent = 'Unknown';
    }
  }

  // ── Network telemetry ──────────────────────────────────────────────────────
  renderNetworkMetrics(model);

  // ── Data channel ───────────────────────────────────────────────────────────
  $('send-btn').disabled = !isConnected || $('message-input').value.trim() === '';

  // ── Received messages ──────────────────────────────────────────────────────
  const list = $('messages');
  if (model.receivedMessages.length === 0) {
    list.innerHTML = '<li class="empty-hint">No messages received yet.</li>';
  } else {
    list.innerHTML = model.receivedMessages
      .map(({ id, text, timestamp }) => {
        const timeStr = timestamp.toLocaleTimeString([], { hour: '2-digit', minute: '2-digit', second: '2-digit' });
        return `<li class="message-item" data-id="${id}">
          <span class="message-text">${escapeHtml(text)}</span>
          <span class="message-time">${escapeHtml(timeStr)}</span>
        </li>`;
      })
      .join('');
  }
}

// ─────────────────────────────────────────────────────────────────────────────
// Actions
// ─────────────────────────────────────────────────────────────────────────────

/**
 * Load any public endpoints provided by the web host.
 * @param {object} model The connection form model.
 */
export async function loadConnectionDefaults(model) {
  const page = window.location;
  const signal = AbortSignal.timeout(3000);
  let response;
  try {
    response = await fetch(new URL('connection-config.json', page.href), { signal });
  } catch {
    return;
  }
  if (response.status === 404) return;
  if (!response.ok) throw new Error('Could not load connection-config.json.');
  if (!response.headers.get('content-type')?.includes('application/json')) return;

  let config;
  try {
    config = await response.json();
  } catch {
    if (signal.aborted) return;
    throw new Error('connection-config.json must contain valid JSON.');
  }
  if (!config || typeof config !== 'object' || Array.isArray(config)
      || ['liveKitURL', 'tokenURL'].some(key => key in config
        && (typeof config[key] !== 'string' || !config[key].trim()))) {
    throw new Error('connection-config.json must contain URLs for any configured endpoint.');
  }

  const host = new URL(page.href).hostname;
  model.developmentCA = config.developmentCA === true;
  if (config.liveKitURL !== undefined) model.liveKitURL = config.liveKitURL.replace('{host}', () => host);
  if (config.tokenURL !== undefined) {
    model.tokenServerURL = config.tokenURL.replace('{host}', () => host);
    model.defaultTokenURL = model.tokenServerURL;
  }
  return config;
}

export function isSharedCloudXROrigin(page, host, port) {
  return page.protocol === 'https:'
    && host.toLowerCase() === page.hostname.toLowerCase()
    && port === Number(page.port || 443);
}

export function cloudXRConnectionOptions(page, configuredPort, hostInput, portInput, sameOriginOnly = false) {
  const host = hostInput.trim() || page.hostname || 'localhost';
  const pagePort = Number(page.port || 443);
  const validPort = (value) => Number.isInteger(value) && value >= 1 && value <= 65535;
  const defaultPort = validPort(configuredPort) ? configuredPort : 48322;
  const typedPort = Number(portInput);
  const port = validPort(typedPort) ? typedPort : defaultPort;
  const certificate = isSharedCloudXROrigin(page, host, port) ? 'shared'
    : sameOriginOnly && port === pagePort ? 'page-host' : 'separate';
  return { host, port, certificate };
}

/**
 * Connects to the LiveKit room.
 *
 * @param {object} model
 * @param {{
 *   render: () => void,
 *   showError: (msg: string) => void,
 *   enumerateCameras: () => Promise<void>,
 *   startCamera: () => Promise<void>,
 *   stopCamera: () => Promise<void>,
 *   onStateChange?: (state: string) => void,
 *   onDataReceived?: (topic: string, data: Uint8Array) => boolean,
 * }} opts
 *   `stopCamera` is the caller wrapper used to synchronize local UI state
 *   when a live publication ends during disconnect or reconnect.
 */
export async function connect(model, {
  render, showError, enumerateCameras: _ec,
  startCamera: _startCamera, stopCamera: _stopCamera,
  onStateChange, onDataReceived,
}) {
  if (model.connectionState !== ConnectionState.DISCONNECTED) return;
  if (!model.liveKitURL.trim()) {
    showError('Enter a LiveKit URL.');
    return;
  }
  const token = model.token.trim();
  const tokenURL = model.tokenServerURL.trim() || model.defaultTokenURL;
  if (!token && !tokenURL) {
    showError('Enter a Token URL or paste a JWT.');
    return;
  }
  model.connectionState = ConnectionState.CONNECTING;
  model.lastError        = null;
  model.receivedMessages = [];
  render();

  const lkConfig = new LiveKitConfig({
    liveKitURL: model.liveKitURL.trim(),
    token:      token || null,
    tokenURL:   token ? null : tokenURL,
  });

  let newSession;
  try {
    newSession = await StreamSession.create(BackendConfiguration.liveKit(lkConfig));
  } catch (err) {
    showError(err instanceof StreamError ? err.message : String(err));
    model.connectionState = ConnectionState.DISCONNECTED;
    render();
    return;
  }

  newSession.onConnectionStateChanged = (state) => {
    const wasCameraActive = model.isCameraActive;
    model.connectionState = state;
    if (state === ConnectionState.CONNECTED) {
      // Enumerate cameras on connect so the selector is populated before the
      // user starts the camera for the first time.
      _ec?.();
      if (model.cameraMode === 'live') _startCamera?.();
    } else if (state === ConnectionState.DISCONNECTED) {
      if (wasCameraActive) _stopCamera?.();
      model.isAudioActive  = false;
      model.isCameraActive = false;
      model.agentStatus    = null;
      model.networkMetrics = null;
    } else if (state === ConnectionState.RECONNECTING) {
      // Stop the camera when the connection drops so the server and client
      // both start from a known-off state after reconnect.
      if (model.isCameraActive) _stopCamera?.();
    }
    onStateChange?.(state);
    render();
  };

  newSession.onAgentStatus = (status) => {
    model.agentStatus = status;
    render();
  };

  newSession.onNetworkMetrics = (metrics) => {
    model.networkMetrics = metrics;
    renderNetworkMetrics(model);
  };

  model.imageCaptureHandler = async ({ signal }) => {
    if (model.cameraMode !== 'on-demand') {
      throw new Error('On-demand image capture is not enabled.');
    }
    const sequence = ++model.captureSequence;
    model.captureState = model.isCameraActive ? 'capturing' : 'starting';
    render();
    try {
      let image;
      if (model.isCameraActive) {
        image = await captureCameraTrack(newSession.cameraTrack, signal);
      } else {
        const constraints = model.selectedCameraId
          ? { deviceId: { exact: model.selectedCameraId }, resizeMode: 'none' }
          : { facingMode: 'user', resizeMode: 'none' };
        const media = await navigator.mediaDevices.getUserMedia({
          audio: false,
          video: constraints,
        });
        try {
          const track = media.getVideoTracks()[0];
          await enableContinuousExposure(track);
          image = await captureCameraTrack(track, signal, { settleExposure: true });
        } finally {
          media.getTracks().forEach(track => track.stop());
        }
      }
      if (sequence === model.captureSequence) {
        if (model.capturedImageURL) URL.revokeObjectURL(model.capturedImageURL);
        model.capturedImageURL = URL.createObjectURL(new Blob([image.data], { type: image.mimeType }));
        model.capturedAt = new Date();
        model.captureState = 'captured';
        render();
      }
      return image;
    } catch (error) {
      if (sequence === model.captureSequence) {
        model.captureState = 'failed';
        render();
      }
      throw error;
    }
  };
  newSession.onImageCaptureRequested = model.cameraMode === 'on-demand'
    ? model.imageCaptureHandler
    : null;

  newSession.onDataReceived = (topic, data) => {
    // Let the caller intercept topics first (returns true to suppress list append).
    if (onDataReceived?.(topic, data)) return;

    // Always-on streaming: clientControl signals from the agent are
    // silently dropped and never surfaced in the message list.
    if (topic === 'clientControl') {
      return;
    }

    const text = (() => {
      try { return new TextDecoder().decode(data); }
      catch { return `[${data.byteLength ?? data.length} bytes binary]`; }
    })();
    model.receivedMessages.unshift({
      id:        crypto.randomUUID(),
      text:      topic ? `[${topic}] ${text}` : text,
      timestamp: new Date(),
    });
    render();
  };

  model.session = newSession;

  const sessionConfig = new SessionConfig({
    audio:    new AudioConfig({ mode: MicrophoneMode.DISABLED }),
    camera:   CameraConfig.disabled,
    identity: model.identity,
  });

  try {
    await newSession.connect(sessionConfig);
  } catch (err) {
    let message = err instanceof StreamError ? err.message : String(err);
    if (err instanceof StreamError && err.code === 'tokenFetchFailed' && err.cause instanceof TypeError) {
      const issuer = new URL(lkConfig.tokenURL, window.location.href);
      if (issuer.protocol === 'https:' && issuer.origin !== window.location.origin) {
        message += ' Check that the token endpoint is reachable, allows this page through CORS, and uses a trusted certificate.';
        if (model.developmentCA) {
          const certificate = new URL('cert', window.location.href);
          message += ' Install the development CA from ' + certificate + '.';
        }
      }
    }
    showError(message);
    await newSession.disconnect().catch(() => {});
    model.session         = null;
    model.connectionState = ConnectionState.DISCONNECTED;
  }

  render();
}

async function enableContinuousExposure(track) {
  if (!track?.getCapabilities || !track.applyConstraints) return;
  try {
    const capabilities = track.getCapabilities();
    if (capabilities.exposureMode?.includes('continuous')) {
      await track.applyConstraints({ advanced: [{ exposureMode: 'continuous' }] });
    }
  } catch { /* Exposure controls are optional and browser/device-specific. */ }
}

async function waitForExposure(video, signal) {
  const warmupMs = 600;
  if (signal.aborted) throw new DOMException('Capture cancelled', 'AbortError');
  if (!video.requestVideoFrameCallback) {
    await new Promise((resolve, reject) => {
      const done = () => {
        signal.removeEventListener('abort', abort);
        resolve();
      };
      const abort = () => {
        clearTimeout(timer);
        reject(new DOMException('Capture cancelled', 'AbortError'));
      };
      const timer = setTimeout(done, warmupMs);
      signal.addEventListener('abort', abort, { once: true });
    });
    return;
  }

  await new Promise((resolve, reject) => {
    const deadline = performance.now() + warmupMs;
    let callbackId;
    const abort = () => {
      if (callbackId != null) video.cancelVideoFrameCallback(callbackId);
      reject(new DOMException('Capture cancelled', 'AbortError'));
    };
    const nextFrame = now => {
      if (now >= deadline) {
        signal.removeEventListener('abort', abort);
        resolve();
      } else {
        callbackId = video.requestVideoFrameCallback(nextFrame);
      }
    };
    signal.addEventListener('abort', abort, { once: true });
    callbackId = video.requestVideoFrameCallback(nextFrame);
  });
}

async function captureCameraTrack(track, signal, { settleExposure = false } = {}) {
  if (!track) throw new Error('Camera did not provide a video track');
  if (signal.aborted) throw new DOMException('Capture cancelled', 'AbortError');
  const video = document.createElement('video');
  video.muted = true;
  video.playsInline = true;
  video.srcObject = new MediaStream([track]);
  try {
    await video.play();
    if (!video.videoWidth || !video.videoHeight) {
      await new Promise((resolve, reject) => {
        const cleanup = () => {
          signal.removeEventListener('abort', abort);
          video.removeEventListener('loadedmetadata', loaded);
        };
        const loaded = () => {
          cleanup();
          resolve();
        };
        const abort = () => {
          cleanup();
          reject(new DOMException('Capture cancelled', 'AbortError'));
        };
        signal.addEventListener('abort', abort, { once: true });
        video.addEventListener('loadedmetadata', loaded, { once: true });
        if (signal.aborted) abort();
      });
    }
    if (settleExposure) await waitForExposure(video, signal);
    const canvas = document.createElement('canvas');
    canvas.width = video.videoWidth;
    canvas.height = video.videoHeight;
    canvas.getContext('2d').drawImage(video, 0, 0);
    const blob = await new Promise((resolve, reject) => {
      canvas.toBlob(
        value => value ? resolve(value) : reject(new Error('JPEG encoding failed')),
        'image/jpeg',
        0.9,
      );
    });
    return {
      data: new Uint8Array(await blob.arrayBuffer()),
      mimeType: 'image/jpeg',
      name: 'camera.jpg',
    };
  } finally {
    video.srcObject = null;
  }
}

/** @param {object} model @param {() => void} render */
export async function disconnect(model, render) {
  await model.session?.disconnect();
  model.captureSequence += 1;
  if (model.capturedImageURL) URL.revokeObjectURL(model.capturedImageURL);
  model.capturedImageURL = null;
  model.capturedAt       = null;
  model.captureState     = 'idle';
  model.session          = null;
  model.connectionState  = ConnectionState.DISCONNECTED;
  model.isAudioActive    = false;
  model.isCameraActive   = false;
  model.networkMetrics   = null;
  model.imageCaptureHandler = null;
  render();
}

/**
 * @param {object} model
 * @param {() => void} render
 * @param {(msg: string) => void} showError
 */
export async function startAudio(model, render, showError) {
  if (!navigator.mediaDevices) {
    showError(window.isSecureContext
      ? 'mediaDevices API unavailable in this browser'
      : 'Mic/camera require a secure context (https:// or localhost).');
    return;
  }
  try {
    await model.session?.startAudio(new AudioConfig({ mode: model.audioMode }));
    model.isAudioActive = true;
  } catch (err) {
    showError(err instanceof StreamError ? err.message : String(err));
  }
  render();
}

/** @param {object} model @param {() => void} render @param {(msg: string) => void} showError */
export async function stopAudio(model, render, showError) {
  try {
    await model.session?.stopAudio();
  } catch (err) {
    showError(err instanceof StreamError ? err.message : String(err));
  }
  model.isAudioActive = false;
  render();
}

/**
 * @param {object} model
 * @param {{ render: () => void, showError: (msg: string) => void, enumerateCameras: () => Promise<void> }} opts
 */
export async function startCamera(model, { render, showError, enumerateCameras: _ec }) {
  if (!navigator.mediaDevices) {
    showError(window.isSecureContext
      ? 'mediaDevices API unavailable in this browser'
      : 'Mic/camera require a secure context (https:// or localhost).');
    fallBackToCameraOff(model);
    render();
    return;
  }
  await _ec?.();
  const cameraConfig = model.selectedCameraId
    ? new CameraConfig({ deviceId: model.selectedCameraId })
    : CameraConfig.default;
  try {
    await model.session?.startCamera(cameraConfig);
    if (model.cameraMode !== 'live' || model.connectionState !== ConnectionState.CONNECTED) {
      await model.session?.stopCamera();
      model.isCameraActive = false;
      render();
      return;
    }
    model.isCameraActive = true;
  } catch (err) {
    showError(err instanceof StreamError ? err.message : String(err));
    fallBackToCameraOff(model);
  }
  render();
}

/** @param {object} model @param {() => void} render @param {(msg: string) => void} showError */
export async function stopCamera(model, render, showError) {
  try {
    await model.session?.stopCamera();
  } catch (err) {
    showError(err instanceof StreamError ? err.message : String(err));
  }
  model.isCameraActive = false;
  render();
}

/**
 * Applies and persists the user's camera authorization choice.
 *
 * @param {object} model
 * @param {'off'|'on-demand'|'live'} mode
 * @param {{ render: () => void, startCamera: () => Promise<void>, stopCamera: () => Promise<void> }} opts
 */
export async function setCameraMode(model, mode, { render, startCamera, stopCamera }) {
  if (!CAMERA_MODES.has(mode)) return;
  model.cameraMode = mode;
  saveCameraMode(mode);
  if (model.session) {
    model.session.onImageCaptureRequested = mode === 'on-demand'
      ? model.imageCaptureHandler
      : null;
  }

  const previous = model.cameraModeTransition ?? Promise.resolve();
  const transition = previous.catch(() => {}).then(async () => {
    // Superseded selections have no work to do. If a previous transition was
    // already awaiting shutdown, the latest selection runs next.
    if (model.cameraMode !== mode) return;
    if (mode === 'live' && model.connectionState === ConnectionState.CONNECTED) {
      await startCamera();
    } else if (model.isCameraActive) {
      await stopCamera();
    }
  });
  model.cameraModeTransition = transition;
  try {
    await transition;
  } finally {
    if (model.cameraModeTransition === transition) model.cameraModeTransition = null;
  }
  render();
}

/** @param {object} model @param {string} text @param {(msg: string) => void} showError */
export async function sendCustom(model, text, showError) {
  if (!text.trim()) return;
  try {
    await model.session?.send(text);
  } catch (err) {
    showError(err instanceof StreamError ? err.message : String(err));
  }
}

// ─────────────────────────────────────────────────────────────────────────────
// Base event wiring
// ─────────────────────────────────────────────────────────────────────────────

function liveKitCertificateURL({ liveKitURL, developmentCA }) {
  if (!developmentCA) return '';
  try {
    const signaling = new URL(liveKitURL.trim());
    if (!['wss:', 'https:'].includes(signaling.protocol)) return '';
    signaling.protocol = 'https:';
    return signaling.origin === window.location.origin ? '' : signaling.origin + '/';
  } catch {
    return '';
  }
}

/**
 * Wires a development certificate hint and rechecks it on window focus.
 *
 * @param {string} prefix Prefix of the certificate hint and link element IDs
 * @param {string} name Service name shown in the link
 * @returns {{ setURL: (url: string) => boolean, check: () => Promise<void> }|null}
 */
export function wireCertificateLink(prefix, name) {
  const hint = $(prefix + '-cert-hint');
  const link = $(prefix + '-cert-link');
  if (!hint || !link) return null;

  let href;
  let pendingCheck = null;

  function setAccepted(accepted) {
    hint.classList.toggle('cert-accepted', accepted);
    link.textContent = accepted ? '✓ ' + name + ' cert accepted' : 'accept the ' + name + ' cert';
  }

  async function check() {
    if (!href) return;
    pendingCheck?.abort();
    const controller = new AbortController();
    pendingCheck = controller;
    const accepted = await fetch(href, {
      mode: 'no-cors',
      credentials: 'omit',
      cache: 'no-store',
      signal: controller.signal,
    }).then(() => true, () => false);
    if (controller.signal.aborted) return;
    pendingCheck = null;
    setAccepted(accepted);
  }

  function setURL(next) {
    if (next === href) return false;
    pendingCheck?.abort();
    pendingCheck = null;
    href = next;
    hint.hidden = !href;
    if (href) link.href = href;
    else link.removeAttribute('href');
    setAccepted(false);
    return true;
  }

  window.addEventListener('focus', check);
  return { setURL, check };
}

/**
 * Wires all base DOM events.  Callers invoke this, then wire their own extras.
 *
 * @param {object} model
 * @param {{
 *   connect:     () => void,
 *   disconnect:  () => void,
 *   startAudio:  () => void,
 *   stopAudio:   () => void,
 *   setCameraMode: (mode: 'off'|'on-demand'|'live') => void,
 *   sendCustom:  (text: string) => void,
 * }} actions
 */
export function wireBaseEvents(model, actions) {
  const { connect, disconnect, startAudio, stopAudio, setCameraMode, sendCustom } = actions;
  const liveKitInput = $('livekit-url-input');
  const certificateLink = wireCertificateLink('livekit', 'LiveKit');

  let certificateURLChanged = false;
  function checkEditedCertificate() {
    if (!certificateURLChanged) return;
    certificateURLChanged = false;
    return certificateLink.check();
  }

  liveKitInput.addEventListener('input', (e) => {
    model.liveKitURL = e.target.value;
    if (certificateLink?.setURL(liveKitCertificateURL(model))) certificateURLChanged = true;
  });
  liveKitInput.addEventListener('change', checkEditedCertificate);
  liveKitInput.addEventListener('blur', checkEditedCertificate);
  $('token-input').addEventListener('input', (e) => { model.token = e.target.value; });
  $('token-url-input').addEventListener('input', (e) => { model.tokenServerURL = e.target.value; });
  $('identity-input').addEventListener('input', (e) => { model.identity = e.target.value; });

  liveKitInput.value = model.liveKitURL;
  certificateLink?.setURL(liveKitCertificateURL(model));
  certificateLink?.check();
  $('token-url-input').value = model.tokenServerURL;
  $('identity-input').value = model.identity;

  const audioModeOptions = [
    { value: MicrophoneMode.SOFTWARE_PROCESSING, label: 'Software (AEC on)' },
    { value: MicrophoneMode.VOICE_PROCESSING,    label: 'Voice Processing' },
    { value: MicrophoneMode.RAW,                 label: 'Raw (no DSP)' },
  ];
  const audioModeSelect = $('audio-mode-select');
  audioModeSelect.innerHTML = audioModeOptions
    .map(o => `<option value="${o.value}">${o.label}</option>`)
    .join('');
  audioModeSelect.value = model.audioMode;
  audioModeSelect.addEventListener('change', (e) => { model.audioMode = e.target.value; });

  const cameraModeSelect = $('camera-mode-select');
  cameraModeSelect.value = model.cameraMode;
  cameraModeSelect.addEventListener('change', (e) => { setCameraMode(e.target.value); });

  $('connect-btn').addEventListener('click', () => {
    if (model.connectionState === ConnectionState.DISCONNECTED) connect(); else disconnect();
  });

  $('audio-btn').addEventListener('click', () => {
    if (model.isAudioActive) stopAudio(); else startAudio();
  });

  $('camera-select').addEventListener('change', (e) => {
    model.selectedCameraId = e.target.value || null;
  });

  const msgInput = $('message-input');
  msgInput.addEventListener('input', () => {
    $('send-btn').disabled = !model.session || msgInput.value.trim() === '';
  });
  msgInput.addEventListener('keydown', (e) => {
    if (e.key === 'Enter' && !e.shiftKey) {
      e.preventDefault();
      sendCustom(msgInput.value);
      msgInput.value = '';
    }
  });
  $('send-btn').addEventListener('click', () => {
    sendCustom(msgInput.value);
    msgInput.value = '';
  });
}
