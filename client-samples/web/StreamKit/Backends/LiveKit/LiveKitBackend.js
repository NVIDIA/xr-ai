// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

/**
 * @fileoverview LiveKit WebRTC backend for StreamKit.
 *
 * Implements the {@link StreamingBackend} interface using the LiveKit JS SDK v2.
 * The SDK is resolved via an import map in the host page's `index.html`; no
 * build step is required.
 *
 * Mirror of the Swift `LiveKitBackend` class. Three deliberate platform
 * adaptations apply — see `.claudelearnings/decisions/web-streamkit-api-design.md`.
 *
 * @module StreamKit/Backends/LiveKit/LiveKitBackend
 */

import {
  Room,
  RoomEvent,
  Track,
  createLocalAudioTrack,
} from 'livekit-client';

import { ConnectionState } from '../../ConnectionState.js';
import { NetworkMetrics, NetworkQuality } from '../../NetworkMetrics.js';
import { StreamError } from '../../StreamError.js';
import { MicrophoneMode } from '../../Config/AudioConfig.js';
import { CameraEncodingConfig } from '../../Config/CameraConfig.js';
import { cameraPublishOptions } from './CameraOptions.js';
import {
  ByteStreamConnectionChanged,
  INTERNAL_SEND_BYTE_STREAM,
  LiveKitByteStreamWriter,
} from './ByteStreamTransport.js';

// ─────────────────────────────────────────────────────────────────────────────

/**
 * Maps a LiveKit `ConnectionState` string to the StreamKit {@link ConnectionState}
 * enum value.
 *
 * LiveKit v2 fires `RoomEvent.ConnectionStateChanged` with one of the literal
 * strings `'connected'`, `'connecting'`, `'disconnected'`, or `'reconnecting'`.
 * Those happen to match our own enum values one-for-one, but we map explicitly
 * here rather than relying on that coincidence, so a future SDK bump won't
 * silently produce wrong states.
 *
 * @param {string} lkState - Raw LiveKit ConnectionState string.
 * @returns {string} A {@link ConnectionState} value.
 */
function mapState(lkState) {
  switch (lkState) {
    case 'connected':     return ConnectionState.CONNECTED;
    case 'connecting':    return ConnectionState.CONNECTING;
    case 'reconnecting':  return ConnectionState.RECONNECTING;
    case 'disconnected':
    default:              return ConnectionState.DISCONNECTED;
  }
}

function mapQuality(lkQuality) {
  switch (String(lkQuality ?? '').toLowerCase()) {
    case 'excellent': return NetworkQuality.EXCELLENT;
    case 'good':      return NetworkQuality.GOOD;
    case 'poor':      return NetworkQuality.POOR;
    case 'lost':      return NetworkQuality.LOST;
    default:          return NetworkQuality.UNKNOWN;
  }
}

const FILE_STREAM_TOPIC = '_streamkit.file';
const FILE_TOPIC_ATTRIBUTE = '_streamkit.topic';
const FILE_RESERVED_PREFIX = '_streamkit.';
const FILE_MAX_FIELD_BYTES = 255;
const FILE_MAX_ATTRIBUTE_KEY_BYTES = 128;
const FILE_MAX_ATTRIBUTE_VALUE_BYTES = 1024;
const FILE_MAX_ATTRIBUTES = 32;
const FILE_MAX_ATTRIBUTES_BYTES = 8 * 1024;
const UTF8_ENCODER = new TextEncoder();

function validateFileField(value, name, maxBytes, { required = true } = {}) {
  if (typeof value !== 'string' || (required && value.length === 0)) {
    throw new TypeError(`${name} must be a ${required ? 'nonempty ' : ''}string`);
  }
  if (value.includes('\0')) throw new TypeError(`${name} cannot contain NUL`);
  if (UTF8_ENCODER.encode(value).byteLength > maxBytes) {
    throw new TypeError(`${name} exceeds ${maxBytes} UTF-8 bytes`);
  }
  return value;
}

function targetedByteStreamOptions(options, hubIdentity) {
  const targeted = { ...options };
  if (hubIdentity) targeted.destinationIdentities = [hubIdentity];
  return targeted;
}

function fileStreamOptions(options, size, defaultName, defaultMimeType, hubIdentity) {
  if (!options || typeof options !== 'object') {
    throw new TypeError('file options are required');
  }
  const topic = validateFileField(options.topic, 'file topic', FILE_MAX_FIELD_BYTES);
  if (topic.startsWith(FILE_RESERVED_PREFIX)) {
    throw new TypeError(`file topic cannot begin with '${FILE_RESERVED_PREFIX}'`);
  }
  const name = validateFileField(
    options.name ?? defaultName,
    'file name',
    FILE_MAX_FIELD_BYTES,
  );
  const mimeType = validateFileField(
    options.mimeType || defaultMimeType || 'application/octet-stream',
    'file MIME type',
    FILE_MAX_FIELD_BYTES,
  );
  const applicationAttributes = Object.entries(options.attributes ?? {});
  if (applicationAttributes.length > FILE_MAX_ATTRIBUTES) {
    throw new TypeError('file attributes exceed 32 application entries');
  }
  let attributeBytes = 0;
  for (const [key, value] of applicationAttributes) {
    validateFileField(key, 'file attribute key', FILE_MAX_ATTRIBUTE_KEY_BYTES);
    validateFileField(
      value,
      `file attribute '${key}'`,
      FILE_MAX_ATTRIBUTE_VALUE_BYTES,
      { required: false },
    );
    if (key.startsWith(FILE_RESERVED_PREFIX)) {
      throw new TypeError(`file attribute '${key}' is reserved`);
    }
    attributeBytes += UTF8_ENCODER.encode(key).byteLength;
    attributeBytes += UTF8_ENCODER.encode(value).byteLength;
  }
  if (attributeBytes > FILE_MAX_ATTRIBUTES_BYTES) {
    throw new TypeError('file attributes exceed 8192 UTF-8 bytes');
  }
  const attributes = Object.fromEntries(applicationAttributes);
  attributes[FILE_TOPIC_ATTRIBUTE] = topic;
  const liveKitOptions = targetedByteStreamOptions({
    topic: FILE_STREAM_TOPIC,
    name,
    mimeType,
    attributes,
    totalSize: size,
  }, hubIdentity);
  return { topic, name, mimeType, liveKitOptions };
}

// ─────────────────────────────────────────────────────────────────────────────

function isBlockedOnSecurePage(url) {
  const host = url.hostname;
  const loopback = host === '[::1]' || /^(?:.+\.)?localhost\.?$/.test(host)
    || /^127(?:\.\d+){3}$/.test(host);
  return globalThis.location?.protocol === 'https:' && !loopback;
}

/**
 * Implements {@link StreamingBackend} over LiveKit WebRTC.
 *
 * @implements {import('../StreamingBackend.js').StreamingBackend}
 *
 * @example
 * // Consumers should not construct this directly — use BackendConfiguration:
 * import { BackendConfiguration, LiveKitConfig } from '../../Config/BackendConfiguration.js';
 *
 * const session = await StreamSession.create(
 *   BackendConfiguration.liveKit(new LiveKitConfig({ liveKitURL: 'wss://192.168.1.100:7883', token: jwt }))
 * );
 */
export class LiveKitBackend {
  // ── Private fields ──────────────────────────────────────────────────────────

  /** @type {import('../../Config/BackendConfiguration.js').LiveKitConfig} */
  #config;

  /** @type {Room | null} */
  #room = null;

  /** @type {import('livekit-client').LocalVideoTrack | null} */
  #videoTrack = null;

  /** @type {import('livekit-client').LocalAudioTrack | null} */
  #audioTrack = null;

  /** @type {import('../../Config/SessionConfig.js').SessionConfig | null} */
  #sessionConfig = null;

  /** @type {Map<string, HTMLAudioElement>} sid → element, for cleanup on teardown */
  #audioElements = new Map();

  /** @type {number | null} */
  #networkMetricsTimer = null;

  #networkMetricsPollActive = false;

  #connectionGeneration = 0;

  #byteStreamWriter;

  // ── Public event hooks ──────────────────────────────────────────────────────

  /**
   * Called whenever the connection lifecycle state changes.
   * `StreamSession` assigns this before calling `connect()`.
   *
   * @type {((state: string) => void) | null}
   */
  onConnectionStateChanged = null;

  /**
   * Called whenever binary data is received from remote participants.
   * `StreamSession` assigns this before calling `connect()`.
   *
   * @type {((topic: string, data: Uint8Array) => void) | null}
   */
  onDataReceived = null;

  /**
   * Called when an agent publishes a status update on the internal SDK channel.
   * `StreamSession` assigns this before calling `connect()`.
   *
   * @type {((status: string) => void) | null}
   */
  onAgentStatus = null;

  /** @type {((metrics: NetworkMetrics) => void) | null} */
  onNetworkMetrics = null;

  /** @type {string} Reserved LiveKit topic for internal SDK status messages. */
  static #STATUS_TOPIC = '_agent.status';

  // ── Constructor ─────────────────────────────────────────────────────────────

  /**
   * @param {import('../../Config/BackendConfiguration.js').LiveKitConfig} config
   */
  constructor(config) {
    this.#config = config;
    this.#byteStreamWriter = new LiveKitByteStreamWriter(
      () => {
        const room = this.#room;
        return room?.state === 'connected'
          ? { room, generation: this.#connectionGeneration }
          : null;
      },
      connection => this.#room === connection.room
        && connection.room.state === 'connected'
        && this.#connectionGeneration === connection.generation,
    );
  }

  /**
   * The browser camera track currently published to LiveKit.
   *
   * @returns {MediaStreamTrack | null}
   */
  get cameraTrack() {
    return this.#videoTrack?.mediaStreamTrack ?? null;
  }

  // ── Public API ──────────────────────────────────────────────────────────────

  /**
   * Establishes a LiveKit room connection.
   *
   * Tears down any existing session first, validates the host, builds the
   * WebSocket URL, creates a `Room`, acquires a JWT (from `config.token` or
   * the token endpoint), wires up the room, then connects. Audio is published
   * automatically unless the session config disables the microphone.
   *
   * @param {import('../../Config/SessionConfig.js').SessionConfig} sessionConfig
   * @returns {Promise<void>}
   * @throws {StreamError} If the signaling URL or token is invalid, or the token fetch fails.
   */
  async connect(sessionConfig) {
    // Tear down any existing session cleanly before starting a new one.
    await this.#tearDown();

    this.#sessionConfig = sessionConfig;

    const wsURL = this.#signalingURL();
    if (wsURL.startsWith('ws:') && isBlockedOnSecurePage(new URL(wsURL))) {
      throw StreamError.insecureLiveKitURL();
    }

    // Prime playback while handling the user's Connect click, before token and
    // network awaits can outlive the browser's activation window. Tracks that
    // subscribe later still make their own play attempt below.
    const room = new Room();
    this.#room = room;
    this.#resumeRemoteAudio(room);

    // ── Resolve JWT ───────────────────────────────────────────────────────────
    let token;
    if (this.#config.token) {
      token = this.#config.token;
    } else if (this.#config.tokenURL) {
      token = await this.#fetchToken(this.#config.tokenURL, sessionConfig.identity);
    } else {
      throw StreamError.missingToken();
    }

    // ── Wire Room events ──────────────────────────────────────────────────────
    room.on(RoomEvent.ConnectionStateChanged, (lkState) => {
      if (this.#room === room && lkState !== 'connected') {
        this.#connectionGeneration += 1;
      }
      if (lkState === 'disconnected' && this.#room === room) {
        this.#stopNetworkMetricsReporting();
      }
      this.onConnectionStateChanged?.(mapState(lkState));
    });

    room.on(RoomEvent.DataReceived, (payload, participant, _kind, topic) => {
      // Intercept internal SDK messages; never forward them to the application.
      if (topic === LiveKitBackend.#STATUS_TOPIC) {
        try {
          const { status } = JSON.parse(new TextDecoder().decode(payload));
          if (status) this.onAgentStatus?.(status);
        } catch { /* malformed — ignore */ }
        return;
      }
      // Isolation: only surface data from the hub/agent, never from peer
      // participants. Each client talks to the hub only. When `hubIdentity`
      // is null we keep the legacy behaviour (accept from anyone).
      if (this.#config.hubIdentity && participant?.identity !== this.#config.hubIdentity) {
        return;
      }
      this.onDataReceived?.(topic ?? '', payload);
    });

    // Audio isolation: when `hubIdentity` is set we connect with
    // autoSubscribe disabled and subscribe only to the hub participant's
    // tracks (below), so a client never receives — or plays — another
    // participant's microphone. The hub's per-pid return-audio track is the
    // only thing each client subscribes to.
    if (this.#config.hubIdentity) {
      room.on(RoomEvent.TrackPublished, (publication, participant) => {
        if (participant?.identity === this.#config.hubIdentity) {
          publication.setSubscribed(true);
        }
      });
    }

    room.on(RoomEvent.TrackSubscribed, (track) => {
      if (track.kind === Track.Kind.Audio) {
        const el = track.attach();
        el.id = `remote-audio-${track.sid}`;
        el.style.display = 'none';
        document.body.appendChild(el);
        this.#audioElements.set(track.sid, el);
        el.play().catch(() => {
          // Later microphone and send gestures retry through Room.startAudio().
        });
      }
    });

    room.on(RoomEvent.TrackUnsubscribed, (track) => {
      if (track.kind === Track.Kind.Audio) {
        for (const el of track.detach()) el.remove();
        this.#audioElements.delete(track.sid);
      }
    });

    // ── Connect ───────────────────────────────────────────────────────────────
    // autoSubscribe off when isolating to the hub — we subscribe to the hub's
    // tracks explicitly (above + below). With no hubIdentity, keep LiveKit's
    // default auto-subscribe.
    await room.connect(wsURL, token, { autoSubscribe: !this.#config.hubIdentity });

    // Subscribe to any hub tracks already published before we connected
    // (TrackPublished only fires for tracks published after subscribe).
    if (this.#config.hubIdentity) {
      for (const participant of room.remoteParticipants.values()) {
        if (participant.identity !== this.#config.hubIdentity) continue;
        for (const publication of participant.trackPublications.values()) {
          publication.setSubscribed(true);
        }
      }
    }
    this.#startNetworkMetricsReporting();
  }

  /**
   * Starts microphone capture and publishes it to the room.
   *
   * @param {import('../../Config/AudioConfig.js').AudioConfig} [audioConfig]
   * @returns {Promise<void>}
   * @throws {StreamError} `notConnected` if called while not connected.
   */
  async startAudio(audioConfig) {
    if (!this.#room || this.#room.state !== 'connected') {
      throw StreamError.notConnected();
    }

    this.#resumeRemoteAudio(this.#room);

    await this.stopAudio();
    await this.#publishAudio(audioConfig ?? this.#sessionConfig?.audio);
  }

  /**
   * Unpublishes and stops the local audio track.
   *
   * Resolves silently if audio was never started.
   *
   * @returns {Promise<void>}
   */
  async stopAudio() {
    const track = this.#audioTrack;
    if (!track) return;
    this.#audioTrack = null;

    try {
      if (this.#room && this.#room.state === 'connected') {
        await this.#room.localParticipant.unpublishTrack(track);
      }
    } finally {
      track.stop();
    }
  }

  /**
   * Disconnects from the room and releases all resources.
   *
   * Safe to call at any time, including before `connect()`.
   *
   * @returns {Promise<void>}
   */
  async disconnect() {
    await this.#tearDown();
  }

  /**
   * Captures the local camera and publishes it to the room.
   *
   * An optional `cameraConfig` overrides the config supplied at connect time.
   * When `cameraConfig.deviceId` is set it takes precedence over `facingMode`,
   * selecting the exact device returned by `enumerateDevices()`.
   *
   * @param {import('../../Config/CameraConfig.js').CameraConfig} [cameraConfig]
   * @returns {Promise<void>}
   * @throws {StreamError} `cameraRequiresConnection` if not connected.
   */
  async startCamera(cameraConfig) {
    if (!this.#room || this.#room.state !== 'connected') {
      throw StreamError.cameraRequiresConnection();
    }

    const config     = cameraConfig ?? this.#sessionConfig?.camera;
    const encoding = config?.encoding == null ? null : new CameraEncodingConfig(config.encoding);
    const deviceId   = config?.deviceId ?? null;
    const facingMode = config?.facing   ?? 'user';

    // Validate the new policy before stopping a working camera.
    await this.stopCamera();

    const constraints = deviceId
      ? { deviceId: { exact: deviceId }, resizeMode: 'none' }
      : { facingMode, resizeMode: 'none' };

    // LiveKit's convenience capture adds a 16:9 h720 constraint, which can make
    // mobile browsers crop the sensor before the frame reaches WebRTC.
    const mediaStream = await navigator.mediaDevices.getUserMedia({
      audio: false,
      video: constraints,
    });
    const mediaTrack = mediaStream.getVideoTracks()[0];
    if (!mediaTrack) {
      throw new Error('Camera capture returned no video track');
    }

    try {
      const publication = await this.#room.localParticipant.publishTrack(mediaTrack, {
        source: Track.Source.Camera,
        ...cameraPublishOptions(encoding, mediaTrack.getSettings(), this.#room.options.publishDefaults),
      });
      const track = publication.videoTrack;
      if (!track) throw new Error('LiveKit did not publish the camera track');
      this.#videoTrack = track;
      console.info('LiveKitBackend: published camera settings', mediaTrack.getSettings());
    } catch (error) {
      mediaTrack.stop();
      throw error;
    }
  }

  /**
   * Unpublishes and stops the local video track.
   *
   * Resolves silently if the camera was never started.
   *
   * @returns {Promise<void>}
   */
  async stopCamera() {
    const track = this.#videoTrack;
    if (!track) return;
    this.#videoTrack = null;

    try {
      if (this.#room && this.#room.state === 'connected') {
        await this.#room.localParticipant.unpublishTrack(track);
      }
    } finally {
      track.stop();
    }
  }

  /**
   * Sends binary data to remote participants via the LiveKit data channel.
   *
   * Accepts a `string`, `ArrayBuffer`, or `Uint8Array`. Strings are encoded
   * to UTF-8. Keep individual messages under 15 KB (LiveKit's WebRTC MTU)
   * to avoid fragmentation.
   *
   * @param {string | ArrayBuffer | Uint8Array} data
   * @param {object}  [opts]
   * @param {boolean} [opts.reliable=true]
   * @param {string}  [opts.topic]    LiveKit topic — surfaces as `DataMessage.topic`
   *                                  on the agent side. Used by processors that
   *                                  multiplex multiple semantics over the data
   *                                  channel (e.g. `xr.session.started`).
   * @returns {Promise<void>}
   * @throws {StreamError} `notConnected` if not connected.
   */
  async send(data, { reliable = true, topic } = {}) {
    // Snapshot the room so a concurrent #tearDown() nulling this.#room across
    // the await below can't turn the publishData() deref into a null crash.
    const room = this.#room;
    if (!room || room.state !== 'connected') {
      throw StreamError.notConnected();
    }

    this.#resumeRemoteAudio(room);

    let bytes;
    if (typeof data === 'string') {
      bytes = new TextEncoder().encode(data);
    } else if (data instanceof Uint8Array) {
      bytes = data;
    } else {
      // ArrayBuffer or any other BufferSource.
      bytes = new Uint8Array(data);
    }

    // LiveKit's publishData ignores `topic: undefined` cleanly, so we don't
    // need to branch — but we explicitly forbid the reserved internal topic
    // so app code can't impersonate the SDK status channel.
    if (topic === LiveKitBackend.#STATUS_TOPIC) {
      throw new Error(`topic '${topic}' is reserved for internal SDK use`);
    }

    // Address outbound data to the hub participant only. Clients only ever
    // talk to the hub/agent, so targeting it keeps a message from being
    // broadcast to — and surfaced by — other participants sharing the room.
    // When `hubIdentity` is null the data broadcasts to the whole room.
    const opts = { reliable, topic };
    if (this.#config.hubIdentity) {
      opts.destinationIdentities = [this.#config.hubIdentity];
    }
    await room.localParticipant.publishData(bytes, opts);
  }

  async [INTERNAL_SEND_BYTE_STREAM](data, request) {
    const room = this.#room;
    if (!room || room.state !== 'connected') {
      throw StreamError.notConnected();
    }
    const bytes = data instanceof Uint8Array ? data : new Uint8Array(data);
    const options = targetedByteStreamOptions({
      topic: request.topic,
      attributes: request.attributes,
      mimeType: request.mimeType,
      name: request.name,
      totalSize: bytes.byteLength,
    }, this.#config.hubIdentity);
    return this.#byteStreamWriter.sendBytes(bytes, options);
  }

  async sendBytes(data, options) {
    const bytes = data instanceof Uint8Array ? data : new Uint8Array(data);
    const transfer = fileStreamOptions(
      options,
      bytes.byteLength,
      undefined,
      'application/octet-stream',
      this.#config.hubIdentity,
    );
    const room = this.#room;
    if (!room || room.state !== 'connected') throw StreamError.notConnected();
    let id;
    try {
      id = await this.#byteStreamWriter.sendBytes(bytes, transfer.liveKitOptions);
    } catch (error) {
      if (error instanceof ByteStreamConnectionChanged) {
        throw StreamError.fileTransferIncomplete();
      }
      throw error;
    }
    return {
      id,
      topic: transfer.topic,
      name: transfer.name,
      mimeType: transfer.mimeType,
      size: bytes.byteLength,
    };
  }

  async sendFile(file, options) {
    if (!(file instanceof File)) throw new TypeError('file must be a File');
    const transfer = fileStreamOptions(
      options,
      file.size,
      file.name,
      file.type,
      this.#config.hubIdentity,
    );
    const room = this.#room;
    if (!room || room.state !== 'connected') throw StreamError.notConnected();
    let id;
    try {
      id = await this.#byteStreamWriter.sendFile(file, transfer.liveKitOptions);
    } catch (error) {
      if (error instanceof ByteStreamConnectionChanged) {
        throw StreamError.fileTransferIncomplete();
      }
      throw error;
    }
    return {
      id,
      topic: transfer.topic,
      name: transfer.name,
      mimeType: transfer.mimeType,
      size: file.size,
    };
  }

  // ── Private helpers ─────────────────────────────────────────────────────────

  /**
   * Best-effort retry for browser-blocked remote audio playback.
   *
   * @param {Room} room
   */
  #resumeRemoteAudio(room) {
    room.startAudio().catch((error) => {
      console.warn('Remote audio playback remains blocked.', error);
    });
  }

  /**
   * Disconnects the room, stops all tracks, and nulls out all state.
   *
   * @returns {Promise<void>}
   */
  async #tearDown() {
    this.#connectionGeneration += 1;
    this.#stopNetworkMetricsReporting();
    const room = this.#room;
    this.#room = null;
    try {
      if (room) {
        // Remove all listeners before disconnecting to prevent stale callbacks.
        room.removeAllListeners();
        await room.disconnect();
      }
    } catch (err) {
      console.warn('LiveKitBackend: room.disconnect() failed', err);
    } finally {
      for (const el of this.#audioElements.values()) el.remove();
      this.#audioElements.clear();

      if (this.#videoTrack) {
        this.#videoTrack.stop();
        this.#videoTrack = null;
      }

      if (this.#audioTrack) {
        this.#audioTrack.stop();
        this.#audioTrack = null;
      }

      this.#sessionConfig = null;
    }
  }

  #startNetworkMetricsReporting() {
    this.#stopNetworkMetricsReporting();
    const publish = () => { this.#publishNetworkMetrics().catch(() => {}); };
    publish();
    this.#networkMetricsTimer = setInterval(publish, 1000);
  }

  #stopNetworkMetricsReporting() {
    if (this.#networkMetricsTimer !== null) {
      clearInterval(this.#networkMetricsTimer);
      this.#networkMetricsTimer = null;
    }
  }

  async #publishNetworkMetrics() {
    if (this.#networkMetricsPollActive) return;
    const room = this.#room;
    if (!room || room.state !== 'connected') return;

    this.#networkMetricsPollActive = true;
    try {
      const publications = [
        ...room.localParticipant.trackPublications.values(),
        ...[...room.remoteParticipants.values()]
          .flatMap(participant => [...participant.trackPublications.values()]),
      ];
      const tracks = publications.map(publication => publication.track).filter(Boolean);
      const reports = (await Promise.allSettled(
        tracks.map(track => track.getRTCStatsReport()),
      )).flatMap(result => result.status === 'fulfilled' && result.value
        ? [result.value]
        : []);

      let roundTripTimeMs = null;
      let receiveJitterMs = null;
      const stats = reports.flatMap(report => [...report.values()]);
      const selectedPairIds = new Set(stats
        .filter(stat => stat.type === 'transport')
        .map(stat => stat.selectedCandidatePairId)
        .filter(Boolean));
      const candidatePairs = stats.filter(stat => stat.type === 'candidate-pair');
      const selectedPairs = candidatePairs.filter(stat => selectedPairIds.has(stat.id));
      const activePairs = selectedPairs.length > 0
        ? selectedPairs
        : candidatePairs.filter(stat => stat.nominated === true || stat.selected === true);
      const roundTripTimes = activePairs
        .map(stat => stat.currentRoundTripTime)
        .filter(value => Number.isFinite(value) && value >= 0);
      if (roundTripTimes.length > 0) {
        roundTripTimeMs = Math.max(...roundTripTimes) * 1000;
      }
      for (const stat of stats) {
        if (stat.type === 'inbound-rtp' && Number.isFinite(stat.jitter)
            && stat.jitter >= 0) {
          receiveJitterMs = Math.max(receiveJitterMs ?? 0, stat.jitter * 1000);
        }
      }

      if (this.#room !== room || room.state !== 'connected') return;
      this.onNetworkMetrics?.(new NetworkMetrics({
        quality: mapQuality(room.localParticipant.connectionQuality),
        roundTripTimeMs,
        receiveJitterMs,
      }));
    } finally {
      this.#networkMetricsPollActive = false;
    }
  }

  /**
   * Creates and publishes a local audio track based on the session's
   * `AudioConfig`. Called automatically from `connect()`.
   *
   * @param {import('../../Config/SessionConfig.js').SessionConfig} sessionConfig
   * @returns {Promise<void>}
   */
  async #publishAudio(audioConfig) {
    const { mode } = audioConfig ?? {};

    // Derive WebRTC constraint booleans from MicrophoneMode.
    // VOICE_PROCESSING: enable the full browser voice-isolation pipeline.
    // SOFTWARE_PROCESSING: standard WebRTC DSP — use echoCancellation setting.
    // RAW: disable all DSP so the server can handle processing.
    const isVoice    = mode === MicrophoneMode.VOICE_PROCESSING;
    const isSoftware = mode === MicrophoneMode.SOFTWARE_PROCESSING;

    const track = await createLocalAudioTrack({
      echoCancellation: isVoice || isSoftware,
      noiseSuppression: isVoice || isSoftware,
      autoGainControl:  isVoice || isSoftware,
    });

    this.#audioTrack = track;

    await this.#room.localParticipant.publishTrack(track, {
      source: Track.Source.Microphone,
    });
  }

  #signalingURL() {
    const { host, port, secure, liveKitURL } = this.#config;
    if (liveKitURL != null) {
      try {
        if (!/^wss?:\/\//i.test(liveKitURL)) throw new Error('Missing WebSocket scheme');
        const url = new URL(liveKitURL);
        if (!['ws:', 'wss:'].includes(url.protocol) || !url.hostname || url.port === '0'
            || url.username || url.password || url.href.includes('?') || url.href.includes('#')) {
          throw new Error('Invalid signaling URL');
        }
        return url.href;
      } catch {
        throw StreamError.invalidLiveKitURL();
      }
    }

    if (typeof host !== 'string' || !host.trim()) throw StreamError.invalidHost(host);
    try {
      const hostname = new URL('ws://' + host).hostname;
      if (!hostname) throw new Error('Empty hostname');
      const scheme = secure ? 'wss' : 'ws';
      return scheme + '://' + hostname + ':' + port;
    } catch {
      throw StreamError.invalidHost(host);
    }
  }

  /**
   * Fetches a LiveKit JWT from a token endpoint.
   *
   * The endpoint is called as:
   * `GET <tokenURL>?identity=<identity>`
   *
   * The server must return either a plain JWT string or a JSON object with a
   * `"token"` key:  `{ "token": "eyJ…" }`.
   *
   * @param {string} tokenURL  - Base URL of the token endpoint.
   * @param {string} identity  - Participant identity to embed in the token.
   * @returns {Promise<string>} Resolved JWT string.
   * @throws {StreamError} `tokenFetchFailed` on any network or parse error.
   */
  async #fetchToken(tokenURL, identity) {
    let url;
    try {
      url = new URL(tokenURL, globalThis.location?.href);
    } catch {
      throw StreamError.invalidTokenURL();
    }
    if (!['http:', 'https:'].includes(url.protocol) || url.username || url.password
        || url.href.includes('#') || url.port === '0') {
      throw StreamError.invalidTokenURL();
    }

    if (url.protocol === 'http:' && isBlockedOnSecurePage(url)) {
      throw StreamError.insecureTokenURL();
    }
    url.searchParams.set('identity', identity);
    let response;
    try {
      response = await fetch(url.href);
    } catch (err) {
      throw StreamError.tokenFetchFailed(url, err);
    }
    if (!response.ok) throw StreamError.tokenFetchFailed(url);

    const text = await response.text();

    // Try JSON first: { "token": "eyJ…" }
    try {
      const json = JSON.parse(text);
      if (json && typeof json.token === 'string' && json.token.length > 0) {
        return json.token;
      }
    } catch {
      // Not JSON — fall through to plain-string check.
    }

    // Plain JWT string.
    const trimmed = text.trim();
    if (trimmed.length > 0) {
      return trimmed;
    }

    throw StreamError.tokenFetchFailed(url);
  }
}
