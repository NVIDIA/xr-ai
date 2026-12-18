// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

/**
 * @fileoverview Backend selection and LiveKit connection parameters.
 *
 * Mirror of the Swift `BackendConfiguration` enum and `LiveKitConfig` struct.
 * `BackendConfiguration` is a discriminated class with a static factory for
 * each built-in backend. `makeBackend()` dynamically imports the concrete
 * implementation to keep the core library tree-shakeable.
 *
 * @module StreamKit/Config/BackendConfiguration
 */

// ─────────────────────────────────────────────────────────────────────────────
// LiveKitConfig
// ─────────────────────────────────────────────────────────────────────────────

/**
 * Connection parameters for the LiveKit backend.
 *
 * Exactly one of {@link LiveKitConfig#token} or {@link LiveKitConfig#tokenURL}
 * must be provided before calling `StreamSession.connect()`.
 *
 * @example
 * // Static token (pre-signed JWT)
 * const cfg = new LiveKitConfig({ liveKitURL: 'wss://192.168.1.100:8080', token: myJwt });
 *
 * // Token endpoint (the SDK appends ?identity=… automatically)
 * const cfg = new LiveKitConfig({ liveKitURL: 'wss://192.168.1.100:8080', tokenURL: 'https://…/token' });
 */
export class LiveKitConfig {
  /**
   * IP address or hostname of the LiveKit server (e.g. `"192.168.1.100"`).
   * Do not include a scheme or port — those are handled by {@link LiveKitConfig#port}
   * and {@link LiveKitConfig#secure}.
   *
   * @type {string}
   */
  host;

  /** @type {string|null} Full ws:// or wss:// URL, including any deployment path. */
  liveKitURL;

  /**
   * WebSocket port. Defaults to 8080 with TLS and 7880 without TLS.
   *
   * @type {number}
   */
  port;

  /**
   * Use `wss://` by default. Set `false` for a plaintext development endpoint.
   *
   * @type {boolean}
   */
  secure;

  /**
   * A pre-signed LiveKit JWT token.
   * The token must encode the room name and participant identity.
   *
   * @type {string|null}
   */
  token;

  /**
   * URL string of a token-generation endpoint.
   *
   * The SDK appends `?identity=<identity>` as a query parameter. The endpoint
   * selects the room and encodes it in the returned token.
   * The endpoint must return either a plain JWT string or `{ "token": "eyJ…" }`.
   *
   * @type {string|null}
   */
  tokenURL;

  /**
   * Identity of the server-side hub participant that the agent publishes
   * through (the LiveKit connector — `xr-hub-connector` by default, see
   * `services/device-io-hub/.../transport/livekit/config.py`). Outbound data is
   * addressed only to this identity so it is never delivered to peer
   * participants in the same room. Set to `null` to broadcast to the whole
   * room (the pre-isolation behaviour).
   *
   * @type {string|null}
   */
  hubIdentity;

  /**
   * @param {object}      opts
   * @param {string}      [opts.host]
   * @param {string|null} [opts.liveKitURL=null]
   * @param {number}      [opts.port]
   * @param {boolean}     [opts.secure=true]
   * @param {string|null} [opts.token=null]
   * @param {string|null} [opts.tokenURL=null]
   * @param {string|null} [opts.hubIdentity='xr-hub-connector']
   */
  constructor({ host, secure = true, port = secure ? 8080 : 7880, token = null, tokenURL = null,
                hubIdentity = 'xr-hub-connector', liveKitURL = null }) {
    this.host = host;
    this.liveKitURL = liveKitURL;
    this.port = port;
    this.secure = secure;
    this.token = token;
    this.tokenURL = tokenURL;
    this.hubIdentity = hubIdentity;
  }
}

// ─────────────────────────────────────────────────────────────────────────────
// BackendConfiguration
// ─────────────────────────────────────────────────────────────────────────────

/** @typedef {'liveKit'} BackendKind */

/**
 * Selects the networking backend used by `StreamSession`.
 *
 * Pass an instance to `new StreamSession(backendConfig)` to use a built-in
 * backend. To supply a completely custom implementation, pass your own object
 * that satisfies the {@link StreamingBackend} interface directly.
 *
 * ```js
 * // Built-in LiveKit backend
 * const session = new StreamSession(
 *   BackendConfiguration.liveKit(new LiveKitConfig({ liveKitURL: 'wss://192.168.1.100:8080', token: jwt }))
 * );
 *
 * // Custom backend (e.g. your own streaming SDK)
 * const session = new StreamSession(new MyCustomBackend());
 * ```
 */
export class BackendConfiguration {
  /** @type {BackendKind} */
  #kind;

  /** @type {LiveKitConfig} */
  #config;

  /**
   * @param {BackendKind}   kind
   * @param {LiveKitConfig} config
   */
  constructor(kind, config) {
    this.#kind = kind;
    this.#config = config;
  }

  // -------------------------------------------------------------------------
  // Static factories
  // -------------------------------------------------------------------------

  /**
   * The LiveKit WebRTC backend.
   *
   * @param {LiveKitConfig} config
   * @returns {BackendConfiguration}
   */
  static liveKit(config) {
    return new BackendConfiguration('liveKit', config);
  }

  // -------------------------------------------------------------------------
  // Factory
  // -------------------------------------------------------------------------

  /**
   * Instantiates the concrete {@link StreamingBackend} for this configuration.
   *
   * Uses a dynamic import so the `LiveKitBackend` module (and the LiveKit JS
   * SDK it bundles) is only fetched when actually needed — mirroring the
   * Swift `makeBackend()` method on `BackendConfiguration`.
   *
   * @returns {Promise<import('../Backends/StreamingBackend.js').StreamingBackend>}
   */
  async makeBackend() {
    switch (this.#kind) {
      case 'liveKit': {
        const { LiveKitBackend } = await import('../Backends/LiveKit/LiveKitBackend.js');
        return new LiveKitBackend(this.#config);
      }
      default:
        throw new Error(`Unknown backend kind: ${this.#kind}`);
    }
  }
}
