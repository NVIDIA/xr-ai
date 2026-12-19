// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

/**
 * @fileoverview Errors thrown by {@link StreamSession} and its backends.
 *
 * Mirror of the Swift `StreamError` enum. Each named case maps to a static
 * factory method that returns a `StreamError` instance with a user-friendly
 * `message` property matching the Swift `errorDescription`.
 *
 * @module StreamKit/StreamError
 */

/**
 * Discriminated error type for StreamKit operations.
 *
 * Do not construct directly — use the static factory methods so that
 * `instanceof StreamError` and the `code` field work correctly.
 *
 * @example
 * import { StreamError } from './StreamKit/StreamError.js';
 *
 * try {
 *   await session.connect(config);
 * } catch (err) {
 *   if (err instanceof StreamError) {
 *     console.error(err.code, err.message);
 *   }
 * }
 */
export class StreamError extends Error {
  /**
   * @param {string} code     - Machine-readable case name (e.g. `'invalidHost'`).
   * @param {string} message  - User-facing description.
   * @param {unknown} [cause] - Optional underlying error.
   */
  constructor(code, message, cause) {
    super(message);
    this.name = 'StreamError';
    /** @type {string} Machine-readable error code matching the Swift case name. */
    this.code = code;
    if (cause !== undefined) this.cause = cause;
  }

  // -------------------------------------------------------------------------
  // Static factories — one per Swift named case
  // -------------------------------------------------------------------------

  /**
   * Host string could not be turned into a valid URL.
   *
   * @param {string} host - The invalid host string.
   * @returns {StreamError}
   */
  static invalidHost(host) {
    return new StreamError('invalidHost', `'${host}' is not a valid hostname.`);
  }

  /** The signaling URL has an invalid scheme, authority, or port. */
  static invalidLiveKitURL() {
    return new StreamError('invalidLiveKitURL', 'Enter a full ws:// or wss:// LiveKit URL.');
  }

  /** The token URL is unsuitable for fetching credentials. */
  static invalidTokenURL() {
    return new StreamError('invalidTokenURL', 'Enter a valid HTTP or HTTPS token URL.');
  }

  /** An HTTPS browser page cannot use plaintext remote signaling. */
  static insecureLiveKitURL() {
    return new StreamError('insecureLiveKitURL', 'Use a wss:// LiveKit URL on an HTTPS page.');
  }

  /** An HTTPS browser page cannot fetch credentials over remote HTTP. */
  static insecureTokenURL() {
    return new StreamError('insecureTokenURL', 'Use an HTTPS Token URL on an HTTPS page.');
  }

  /**
   * An operation that requires an active connection was called while disconnected.
   *
   * @returns {StreamError}
   */
  static notConnected() {
    return new StreamError('notConnected', 'Not connected. Call connect() first.');
  }

  /**
   * Neither a `token` nor a `tokenURL` was provided to the LiveKit backend.
   *
   * @returns {StreamError}
   */
  static missingToken() {
    return new StreamError('missingToken', 'Provide a token or tokenURL in LiveKitConfig.');
  }

  /**
   * Token-server request failed or returned an unparseable body.
   *
   * @param {URL} url - The token endpoint that failed.
   * @param {Error} [cause] - Browser request failure.
   * @returns {StreamError}
   */
  static tokenFetchFailed(url, cause) {
    return new StreamError('tokenFetchFailed', 'Failed to fetch token from ' + url.origin + url.pathname + '.', cause);
  }

  /**
   * `startCamera()` was called while not connected.
   *
   * @returns {StreamError}
   */
  static cameraRequiresConnection() {
    return new StreamError('cameraRequiresConnection', 'Connect before starting the camera.');
  }

  /**
   * The selected custom backend does not implement file transfer.
   *
   * @returns {StreamError}
   */
  static fileTransferUnsupported() {
    return new StreamError(
      'fileTransferUnsupported',
      'The selected streaming backend does not support file transfer.',
    );
  }

  /**
   * The local transport could not verify successful stream completion.
   *
   * @returns {StreamError}
   */
  static fileTransferIncomplete() {
    return new StreamError(
      'fileTransferIncomplete',
      'The file stream did not close successfully on the active connection.',
    );
  }
}
