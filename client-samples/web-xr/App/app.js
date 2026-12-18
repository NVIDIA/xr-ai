// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

/**
 * @fileoverview XR render demo application — extends the base StreamKit sample
 * with CloudXR streaming via the XR Stream panel.
 *
 * All base logic (camera enumeration, LiveKit connect/disconnect, audio,
 * camera, data channel) lives in /App/core.js (symlinked from web/App/core.js).
 * This file adds only the XR-specific model fields, render additions, and
 * CloudXR event wiring.
 *
 * @module App/app
 */

import { CloudXRStream } from '/App/cloudxr.js';
import {
  $,
  createBaseModel, loadConnectionDefaults, cloudXRConnectionOptions, renderBase,
  enumerateCameras  as _enumerateCameras,
  connect           as _connect,
  disconnect        as _disconnect,
  startAudio        as _startAudio,
  stopAudio         as _stopAudio,
  startCamera       as _startCamera,
  stopCamera        as _stopCamera,
  setCameraMode     as _setCameraMode,
  sendCustom        as _sendCustom,
  wireBaseEvents,
} from '/App/core.js';

// ─────────────────────────────────────────────────────────────────────────────
// Model state — base fields + XR extensions
// ─────────────────────────────────────────────────────────────────────────────

const model = {
  ...createBaseModel(),
  // CloudXR state
  xrHost:  window.location.hostname || 'localhost',
  xrPort:  '',
  xrConfiguredPort: null,
  xrSameOriginOnly: false,
  /** @type {'idle'|'connecting'|'streaming'|'stopping'|'error'} */
  xrState: 'idle',
  /** @type {string|null} */
  xrError: null,
};

// Singleton CloudXR wrapper — created in wireEvents().
/** @type {CloudXRStream|null} */
let xrStream = null;

// ─────────────────────────────────────────────────────────────────────────────
// Error toast
// ─────────────────────────────────────────────────────────────────────────────

let _toastTimer = null;

function _hideToast() {
  const toast = $('error-toast');
  toast.classList.remove('visible');
  toast.textContent = '';
  model.lastError = null;
}

function showError(message) {
  model.lastError = message;
  const toast = $('error-toast');
  toast.textContent = message;
  toast.classList.add('visible');
  clearTimeout(_toastTimer);
  _toastTimer = setTimeout(_hideToast, 4000);
}

// ─────────────────────────────────────────────────────────────────────────────
// Bound actions (close over local model / render / showError)
// ─────────────────────────────────────────────────────────────────────────────

function enumerateCameras() { return _enumerateCameras(model, render); }
function stopCamera()       { return _stopCamera(model, render, showError); }
function startCamera()      { return _startCamera(model, { render, showError, enumerateCameras }); }
function startAudio()       { return _startAudio(model, render, showError); }
function stopAudio()        { return _stopAudio(model, render, showError); }
function setCameraMode(mode) {
  return _setCameraMode(model, mode, { render, startCamera, stopCamera });
}
function disconnect()       { return _disconnect(model, render); }
function sendCustom(text)   { return _sendCustom(model, text, showError); }

function connect() {
  return _connect(model, {
    render,
    showError,
    enumerateCameras,
    startCamera,
    stopCamera,
    onDataReceived: _onDataReceived,
  });
}

/**
 * Intercepts XR-specific data topics before they hit the message list.
 * Returns true if the topic was consumed (suppresses list append).
 *
 * @param {string} topic
 * @param {Uint8Array} _data
 * @returns {boolean}
 */
function _onDataReceived(topic, _data) {
  // render.ready: agent confirms the XR scene is ready.
  if (topic === 'render.ready') {
    return true;  // informational — don't clutter the message list
  }
  // render.failed: the agent's renderer did not start; payload is the reason.
  if (topic === 'render.failed') {
    const detail = new TextDecoder().decode(_data);
    model.xrError = `Agent renderer failed to start${detail ? `: ${detail}` : ''}`;
    // Tear down the still-active CloudXR session before offering retry;
    // startXR() refuses while a session is running.
    stopXR().finally(() => {
      model.xrState = 'error';
      render();
    });
    return true;
  }
  return false;
}

// ─────────────────────────────────────────────────────────────────────────────
// Render — base + XR Stream panel
// ─────────────────────────────────────────────────────────────────────────────

function render() {
  renderBase(model);

  // ── XR Stream panel ────────────────────────────────────────────────────────
  const xrDot       = $('xr-state-dot');
  const xrLabel     = $('xr-state-label');
  const xrLaunchBtn = $('xr-launch-btn');
  const xrHostInput = $('xr-host-input');
  const xrPortInput = $('xr-port-input');

  xrDot.className = 'state-dot';
  switch (model.xrState) {
    case 'idle':
      xrDot.classList.add('disconnected');
      xrLabel.textContent = 'Idle';
      break;
    case 'connecting':
      xrDot.classList.add('connecting');
      xrLabel.textContent = 'Connecting…';
      break;
    case 'streaming':
      xrDot.classList.add('connected');
      xrLabel.textContent = 'Streaming';
      break;
    case 'stopping':
      xrDot.classList.add('reconnecting');
      xrLabel.textContent = 'Stopping…';
      break;
    case 'error':
      xrDot.classList.add('disconnected');
      xrLabel.textContent = 'Error';
      break;
  }

  const xrBusy   = model.xrState === 'connecting' || model.xrState === 'stopping';
  const xrActive = model.xrState === 'streaming';
  const xrInputsDisabled = xrActive || xrBusy;
  xrHostInput.disabled = xrInputsDisabled;
  xrPortInput.disabled = xrInputsDisabled;
  xrHostInput.closest('.field-row')?.classList.toggle('dimmed', xrInputsDisabled);
  xrPortInput.closest('.field-row')?.classList.toggle('dimmed', xrInputsDisabled);

  const xrCertLink = $('xr-cert-link');
  if (xrCertLink) {
    const { host, port, certificate } = cloudXRConnectionOptions(
      window.location, model.xrConfiguredPort, model.xrHost, model.xrPort, model.xrSameOriginOnly,
    );
    const url = `https://${host}:${port}/`;
    $('xr-cert-hint').hidden = certificate !== 'separate';
    $('xr-host-hint').hidden = certificate !== 'page-host';
    if (certificate !== 'separate') {
      _certVerifyAbort?.abort();
      xrCertLink.removeAttribute('href');
    } else if (xrCertLink.href !== url) {
      xrCertLink.href = url;
      _setCertAccepted(false);
      verifyCert(url);
    }
  }

  if (xrActive) {
    xrLaunchBtn.textContent = 'Connected';
    xrLaunchBtn.className   = 'btn btn-secondary btn-full';
    xrLaunchBtn.disabled    = true;
  } else if (xrBusy) {
    xrLaunchBtn.textContent = model.xrState === 'connecting' ? 'Connecting…' : 'Stopping…';
    xrLaunchBtn.className   = 'btn btn-secondary btn-full';
    xrLaunchBtn.disabled    = true;
  } else if (!model.isAudioActive) {
    xrLaunchBtn.textContent = 'Launch XR (start mic first)';
    xrLaunchBtn.className   = 'btn btn-secondary btn-full';
    xrLaunchBtn.disabled    = true;
  } else {
    xrLaunchBtn.textContent = 'Launch XR';
    xrLaunchBtn.className   = 'btn btn-primary btn-full';
    xrLaunchBtn.disabled    = false;
  }
}

// ─────────────────────────────────────────────────────────────────────────────
// CloudXR cert verification
// ─────────────────────────────────────────────────────────────────────────────

let _certAcceptedUrl = null;
let _certVerifyAbort = null;

function _setCertAccepted(accepted) {
  const hint = $('xr-cert-hint');
  const link = $('xr-cert-link');
  if (!hint || !link) return;
  if (accepted) {
    hint.classList.add('cert-accepted');
    link.textContent = '✓ CloudXR cert accepted';
  } else {
    hint.classList.remove('cert-accepted');
    link.textContent = 'accept the CloudXR cert';
  }
}

async function verifyCert(url) {
  if (_certVerifyAbort) _certVerifyAbort.abort();
  _certVerifyAbort = new AbortController();
  try {
    await fetch(url, { mode: 'no-cors', signal: _certVerifyAbort.signal });
    _certAcceptedUrl = url;
    _setCertAccepted(true);
  } catch (err) {
    if (err?.name === 'AbortError') return;
    if (_certAcceptedUrl === url) _certAcceptedUrl = null;
    _setCertAccepted(false);
  }
}

// ─────────────────────────────────────────────────────────────────────────────
// XR actions
// ─────────────────────────────────────────────────────────────────────────────

async function startXR() {
  if (!xrStream) return;
  model.xrError = null;
  const { host, port, certificate } = cloudXRConnectionOptions(
    window.location, model.xrConfiguredPort, model.xrHost, model.xrPort, model.xrSameOriginOnly,
  );
  if (certificate === 'page-host') {
    showError($('xr-host-hint').textContent.trim());
    return;
  }
  try {
    await xrStream.startXR(host, port);
  } catch (err) {
    model.xrError = String(err?.message ?? err);
    model.xrState = 'error';
    render();
  }
}

async function stopXR() {
  if (!xrStream) return;
  try {
    await xrStream.stopXR();
  } catch (err) { console.warn('stopXR failed (will surface via CloudXR onStateChange):', err); }
}

// ─────────────────────────────────────────────────────────────────────────────
// Event wiring
// ─────────────────────────────────────────────────────────────────────────────

function wireEvents() {
  // Re-verify CloudXR cert when the user returns from accepting it in a new tab.
  window.addEventListener('focus', () => {
    const link = $('xr-cert-link');
    if (link?.href) verifyCert(link.href);
  });

  wireBaseEvents(model, {
    connect, disconnect, startAudio, stopAudio,
    startCamera, stopCamera, setCameraMode, sendCustom,
  });

  // ── XR Stream ──────────────────────────────────────────────────────────────
  const xrHostInput = $('xr-host-input');
  const xrPortInput = $('xr-port-input');
  xrHostInput.value = model.xrHost;
  xrPortInput.value = model.xrPort;
  xrPortInput.placeholder = String(model.xrPort);

  xrHostInput.addEventListener('input', (e) => { model.xrHost = e.target.value; render(); });
  xrPortInput.addEventListener('input', (e) => { model.xrPort = e.target.value; render(); });

  xrStream = new CloudXRStream({
    canvasId: 'xr-canvas',
    onStateChange: (state, detail) => {
      model.xrState = state;
      if (state === 'error') model.xrError = detail ?? null;
      if (state === 'idle')  model.xrError = null;

      // Notify the agent that an XR client is now connected to CloudXR.
      // The render worker gates its LOVR launch on this signal.
      if (state === 'streaming') {
        model.session?.send(new Uint8Array(0), { topic: 'xr.session.started' })
          .catch(() => {});
      }

      render();
    },
  });

  $('xr-launch-btn').addEventListener('click', () => {
    if (model.xrState === 'streaming') stopXR();
    else if (model.xrState === 'idle' || model.xrState === 'error') startXR();
  });
}

// ─────────────────────────────────────────────────────────────────────────────
// Bootstrap
// ─────────────────────────────────────────────────────────────────────────────

try {
  const config = await loadConnectionDefaults(model);
  model.xrConfiguredPort = config?.cloudXRPort ?? null;
  model.xrSameOriginOnly = config?.cloudXRSameOrigin === true;
} catch (error) {
  showError(error instanceof Error ? error.message : String(error));
}
model.xrPort = cloudXRConnectionOptions(window.location, model.xrConfiguredPort, model.xrHost, '').port;

if (document.readyState === 'loading') {
  document.addEventListener('DOMContentLoaded', () => { wireEvents(); render(); });
} else {
  wireEvents();
  render();
}
