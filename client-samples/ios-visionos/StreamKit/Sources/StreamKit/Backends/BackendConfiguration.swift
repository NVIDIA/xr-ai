// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

/*
 * StreamKit — BackendConfiguration
 *
 * Enum-based backend selection. Add a new case here when a new transport is integrated.
 * Alternatively, bypass this entirely with StreamSession(backend: myCustomBackend).
 */

import Foundation

// MARK: - BackendConfiguration

/// Selects the networking backend used by ``StreamSession``.
///
/// Pass this to ``StreamSession/init(_:)`` to use a built-in backend.
/// To supply a completely custom implementation, use ``StreamSession/init(backend:)``
/// with your own ``StreamingBackend`` conformance instead.
///
/// ```swift
/// // Built-in LiveKit backend
/// let liveKitURL = URL(string: "wss://192.168.1.100:7883")!
/// let session = StreamSession(.liveKit(LiveKitConfig(token: jwt, liveKitURL: liveKitURL)))
///
/// // Custom backend (e.g. your own streaming SDK)
/// let session = StreamSession(backend: MyCustomBackend())
/// ```
public enum BackendConfiguration: Sendable {

    /// The LiveKit WebRTC backend.
    case liveKit(LiveKitConfig)
}

// MARK: - Factory

extension BackendConfiguration {
    /// Instantiates the concrete ``StreamingBackend`` for this configuration.
    public func makeBackend() -> any StreamingBackend {
        switch self {
        case .liveKit(let config):
            return LiveKitBackend(config: config)
        }
    }
}

// MARK: - LiveKitConfig

/// Connection parameters for the LiveKit backend.
///
/// Exactly one of ``token`` or ``tokenURL`` must be provided.
public struct LiveKitConfig: Sendable {

    /// DNS hostname without underscores or IP address, used when `liveKitURL` is omitted.
    public var host: String

    /// LiveKit WSS port for `host`, defaulting to the bundled service's 7883.
    public var port: Int

    /// Full LiveKit WSS URL, including any deployment path. WSS is required even on loopback.
    /// Use a hostname without underscores or an IP address.
    public var liveKitURL: URL?

    /// A pre-signed LiveKit JWT token.
    /// The token must encode the room name and participant identity.
    public var token: String?

    /// URL of a token-generation endpoint.
    ///
    /// The SDK appends `?identity=<identity>` as a query parameter. The endpoint
    /// selects the room and encodes it in the returned token.
    /// The endpoint must return either a plain JWT string or `{ "token": "eyJ…" }`.
    /// Token requests use HTTPS, including on loopback.
    public var tokenURL: URL?

    /// Identity of the server-side hub participant the agent publishes through
    /// (the LiveKit connector — `xr-hub-connector` by default, see
    /// `services/device-io-hub/.../transport/livekit/config.py`). Outbound data is
    /// addressed only to this identity so it is never delivered to peer
    /// participants in the same room. Set to `nil` to broadcast to the whole
    /// room (the pre-isolation behaviour).
    public var hubIdentity: String?

    public init(
        host: String = "",
        port: Int = 7883,
        token: String? = nil,
        tokenURL: URL? = nil,
        hubIdentity: String? = "xr-hub-connector",
        liveKitURL: URL? = nil
    ) {
        self.host = host
        self.port = port
        self.liveKitURL = liveKitURL
        self.token = token
        self.tokenURL = tokenURL
        self.hubIdentity = hubIdentity
    }
}
