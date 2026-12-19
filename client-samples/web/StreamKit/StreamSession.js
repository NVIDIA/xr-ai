// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

/**
 * @fileoverview Primary public API for StreamKit sessions.
 *
 * `StreamSession` is the single entry-point for application code. It delegates
 * all network operations to a {@link StreamingBackend} implementation, keeping
 * the call-site free of transport-specific details.
 *
 * Mirror of the Swift `StreamSession` class. Because `BackendConfiguration
 * .makeBackend()` is async (dynamic import), construction is split into a
 * synchronous constructor (accepts a pre-created backend) and a static async
 * factory `StreamSession.create(backendConfig)` that resolves the backend and
 * then constructs the session — matching the Swift initialiser flow without
 * requiring an async constructor (which JavaScript does not support).
 *
 * @module StreamKit/StreamSession
 *
 * @example
 * import { StreamSession } from './StreamKit/StreamSession.js';
 * import { BackendConfiguration, LiveKitConfig } from './StreamKit/Config/BackendConfiguration.js';
 * import { SessionConfig } from './StreamKit/Config/SessionConfig.js';
 *
 * const session = await StreamSession.create(
 *   BackendConfiguration.liveKit(new LiveKitConfig({ liveKitURL: 'wss://192.168.1.100:8080', token: myJwt }))
 * );
 *
 * session.onConnectionStateChanged = (state) => console.log('state:', state);
 * session.onDataReceived = (data) => console.log('data:', data);
 *
 * await session.connect(SessionConfig.default);
 */

import { INTERNAL_SEND_BYTE_STREAM } from './Backends/LiveKit/ByteStreamTransport.js';

import { ConnectionState } from './ConnectionState.js';
import { StreamError } from './StreamError.js';

// ─────────────────────────────────────────────────────────────────────────────

export class StreamSession {
  // ── Private fields ──────────────────────────────────────────────────────────

  /** @type {import('./Backends/StreamingBackend.js').StreamingBackend} */
  #backend;

  /** @type {string} Current connection state; one of {@link ConnectionState}. */
  #connectionState = ConnectionState.DISCONNECTED;

  // ── Public event hooks ──────────────────────────────────────────────────────

  /**
   * Called whenever the connection lifecycle state changes.
   *
   * The argument is one of the {@link ConnectionState} constant values.
   *
   * @type {((state: string) => void) | null}
   */
  onConnectionStateChanged = null;

  /**
   * Called whenever data is received from the remote end.
   * `topic` identifies the logical channel; `data` is the raw payload.
   *
   * @type {((topic: string, data: Uint8Array) => void) | null}
   */
  onDataReceived = null;

  /**
   * Called when an agent publishes a status update.
   * Common values: `"idle"`, `"processing"`.
   *
   * @type {((status: string) => void) | null}
   */
  onAgentStatus = null;

  /**
   * Called about once per second with LiveKit-native network telemetry.
   *
   * @type {((metrics: import('./NetworkMetrics.js').NetworkMetrics) => void) | null}
   */
  onNetworkMetrics = null;

  /**
   * Opt-in image capture capability invoked by a remote agent.
   * Return `{ data, mimeType, name? }`, where data is encoded JPEG, PNG, or WebP.
   *
   * @type {((request: {requestId: string, timeoutMs: number, signal: AbortSignal}) =>
   *   Promise<{data: ArrayBuffer|Uint8Array, mimeType: string, name?: string}>) | null}
   */
  onImageCaptureRequested = null;

  /** @type {Map<string, AbortController>} */
  #captureRequests = new Map();

  // ── Constructor ─────────────────────────────────────────────────────────────

  /**
   * Create a `StreamSession` wrapping an already-instantiated backend.
   *
   * Prefer the {@link StreamSession.create} static factory when starting from
   * a `BackendConfiguration`, as it handles the async dynamic import for you.
   *
   * @param {import('./Backends/StreamingBackend.js').StreamingBackend} backend
   *   A concrete backend instance implementing the `StreamingBackend` interface.
   */
  constructor(backend) {
    this.#backend = backend;
    this.#wireCallbacks();
  }

  // ── Static factory ──────────────────────────────────────────────────────────

  /**
   * Async factory — resolves the backend from a `BackendConfiguration` and
   * returns a fully wired `StreamSession`.
   *
   * This is the recommended way to create a session when you have a
   * `BackendConfiguration` rather than a pre-constructed backend instance.
   *
   * @param {import('./Config/BackendConfiguration.js').BackendConfiguration} backendConfig
   * @returns {Promise<StreamSession>}
   *
   * @example
   * const session = await StreamSession.create(
   *   BackendConfiguration.liveKit(new LiveKitConfig({ liveKitURL: 'wss://192.168.1.100:8080', token: jwt }))
   * );
   */
  static async create(backendConfig) {
    const backend = await backendConfig.makeBackend();
    return new StreamSession(backend);
  }

  // ── Public getters ──────────────────────────────────────────────────────────

  /**
   * The current connection lifecycle state.
   *
   * One of the {@link ConnectionState} enum values. Starts as
   * `ConnectionState.DISCONNECTED` and is updated automatically as the
   * underlying backend fires state-change events.
   *
   * @returns {string}
   */
  get connectionState() {
    return this.#connectionState;
  }

  /**
   * The browser track currently published as the local camera source.
   *
   * @returns {MediaStreamTrack | null}
   */
  get cameraTrack() {
    return this.#backend.cameraTrack ?? null;
  }

  // ── Public API ──────────────────────────────────────────────────────────────

  /**
   * Establishes a session using the provided configuration.
   *
   * Delegates to the backend's `connect()` method. The backend fires
   * `onConnectionStateChanged` as the handshake progresses; this session
   * forwards those events to the caller's own `onConnectionStateChanged`
   * callback.
   *
   * @param {import('./Config/SessionConfig.js').SessionConfig} config
   * @returns {Promise<void>}
   * @throws {import('./StreamError.js').StreamError}
   */
  async connect(config) {
    await this.#backend.connect(config);
  }

  /**
   * Cleanly disconnects from the session and releases all resources.
   *
   * Safe to call at any time, including before `connect()`.
   *
   * @returns {Promise<void>}
   */
  async disconnect() {
    this.#cancelImageCaptures();
    await this.#backend.disconnect();
  }

  /**
   * Begins capturing the local camera and streaming it to remote participants.
   *
   * @returns {Promise<void>}
   * @throws {import('./StreamError.js').StreamError} `cameraRequiresConnection`
   *   if called while not connected.
   */
  async startAudio(config) {
    await this.#backend.startAudio(config);
  }

  async stopAudio() {
    await this.#backend.stopAudio();
  }

  /**
   * Captures the local camera and publishes it.
   *
   * @param {import('./Config/CameraConfig.js').CameraConfig} [cameraConfig]
   *   Optional override. When `cameraConfig.deviceId` is set the exact device
   *   is selected; otherwise falls back to the `facingMode` from session config.
   * @returns {Promise<void>}
   */
  async startCamera(cameraConfig) {
    await this.#backend.startCamera(cameraConfig);
  }

  /**
   * Stops camera capture and removes the published video track.
   *
   * Resolves silently if the camera was never started.
   *
   * @returns {Promise<void>}
   */
  async stopCamera() {
    await this.#backend.stopCamera();
  }

  /**
   * Sends binary (or string) data to remote participants.
   *
   * Forwarded directly to the backend's `send()`. Keep individual messages
   * under the transport MTU (15 KB for LiveKit's WebRTC data channel).
   *
   * @param {string | ArrayBuffer | Uint8Array} data
   * @param {object}  [options]
   * @param {boolean} [options.reliable=true]
   *   `true` for ordered, guaranteed delivery.
   *   `false` for low-latency best-effort delivery.
   * @returns {Promise<void>}
   * @throws {import('./StreamError.js').StreamError} `notConnected` if not connected.
   */
  async send(data, options) {
    await this.#backend.send(data, options);
  }

  /**
   * Sends a complete in-memory payload as a StreamKit file transfer.
   *
   * @param {ArrayBuffer | Uint8Array} data
   * @param {object} options
   * @param {string} options.topic
   * @param {string} options.name
   * @param {string} [options.mimeType='application/octet-stream']
   * @param {Record<string, string>} [options.attributes]
   * @returns {Promise<{id: string, topic: string, name: string, mimeType: string, size: number}>}
   */
  async sendBytes(data, options) {
    if (typeof this.#backend.sendBytes !== 'function') {
      throw StreamError.fileTransferUnsupported();
    }
    return this.#backend.sendBytes(data, options);
  }

  /**
   * Streams a browser File as a StreamKit file transfer.
   *
   * @param {File} file
   * @param {object} options
   * @param {string} options.topic
   * @param {string} [options.name]
   * @param {string} [options.mimeType]
   * @param {Record<string, string>} [options.attributes]
   * @returns {Promise<{id: string, topic: string, name: string, mimeType: string, size: number}>}
   */
  async sendFile(file, options) {
    if (typeof this.#backend.sendFile !== 'function') {
      throw StreamError.fileTransferUnsupported();
    }
    return this.#backend.sendFile(file, options);
  }

  // ── Private helpers ─────────────────────────────────────────────────────────

  /**
   * Subscribes to the backend's event hooks and forwards them to this
   * session's own public callbacks. Must be called once, immediately after
   * the backend is set.
   */
  #wireCallbacks() {
    this.#backend.onConnectionStateChanged = (state) => {
      this.#connectionState = state;
      if (state === ConnectionState.DISCONNECTED) this.#cancelImageCaptures();
      this.onConnectionStateChanged?.(state);
    };

    this.#backend.onDataReceived = (topic, data) => {
      if (topic === 'camera.capture.request') {
        this.#handleCaptureRequest(data);
        return;
      }
      if (topic === 'camera.capture.cancel') {
        this.#handleCaptureCancel(data);
        return;
      }
      this.onDataReceived?.(topic, data);
    };

    this.#backend.onAgentStatus = (status) => {
      this.onAgentStatus?.(status);
    };

    this.#backend.onNetworkMetrics = (metrics) => {
      this.onNetworkMetrics?.(metrics);
    };
  }

  async #handleCaptureRequest(data) {
    let request;
    try {
      request = JSON.parse(new TextDecoder().decode(data));
    } catch {
      return;
    }
    const requestId = request?.request_id;
    if (request?.version !== 1 || typeof requestId !== 'string' || !requestId) return;
    const handler = this.onImageCaptureRequested;
    if (!handler || typeof this.#backend[INTERNAL_SEND_BYTE_STREAM] !== 'function') {
      await this.#rejectCaptureRequest(requestId);
      return;
    }

    this.#captureRequests.get(requestId)?.abort();
    const controller = new AbortController();
    this.#captureRequests.set(requestId, controller);
    try {
      const image = await handler({
        requestId,
        timeoutMs: Number(request.timeout_ms) || 0,
        signal: controller.signal,
      });
      if (controller.signal.aborted) return;
      if (!image || !['image/jpeg', 'image/png', 'image/webp'].includes(image.mimeType)) {
        throw new TypeError('image capture must return encoded JPEG, PNG, or WebP data');
      }
      await this.#sendCaptureResponse(image.data, {
        requestId,
        mimeType: image.mimeType,
        name: image.name,
      });
    } catch (error) {
      if (!controller.signal.aborted) {
        console.warn('StreamSession image capture failed', error);
        await this.#rejectCaptureRequest(requestId);
      }
    } finally {
      if (this.#captureRequests.get(requestId) === controller) {
        this.#captureRequests.delete(requestId);
      }
    }
  }

  async #rejectCaptureRequest(requestId) {
    if (typeof this.#backend[INTERNAL_SEND_BYTE_STREAM] !== 'function') return;
    const response = new TextEncoder().encode('{"version":1,"status":"rejected"}');
    try {
      await this.#sendCaptureResponse(response, {
        requestId,
        mimeType: 'application/vnd.xr-ai.capture-rejection+json',
        name: 'capture-rejection.json',
      });
    } catch (error) {
      console.warn('StreamSession image capture rejection failed', error);
    }
  }

  async #sendCaptureResponse(data, { requestId, mimeType, name = 'capture' }) {
    const sendByteStream = this.#backend[INTERNAL_SEND_BYTE_STREAM];
    if (typeof sendByteStream !== 'function') {
      throw new TypeError('This backend does not support byte streams');
    }
    return sendByteStream.call(this.#backend, data, {
      topic: 'camera.capture.response',
      attributes: { request_id: requestId },
      mimeType,
      name,
    });
  }

  #handleCaptureCancel(data) {
    try {
      const request = JSON.parse(new TextDecoder().decode(data));
      this.#captureRequests.get(request?.request_id)?.abort();
      this.#captureRequests.delete(request?.request_id);
    } catch { /* malformed cancellation */ }
  }

  #cancelImageCaptures() {
    for (const controller of this.#captureRequests.values()) controller.abort();
    this.#captureRequests.clear();
  }
}
