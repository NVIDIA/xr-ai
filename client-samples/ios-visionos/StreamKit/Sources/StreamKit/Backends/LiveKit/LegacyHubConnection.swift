// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import Foundation

/// Migration of the Apple sample's saved hub address to separate endpoints.
@_spi(Sample)
public enum LegacyHubConnection {
    public enum Notice: Equatable {
        case enterEndpoints
    }

    public static func hubURL(host: String?, port: String?) -> URL? {
        let port = Int(port?.trimmingCharacters(in: .whitespacesAndNewlines) ?? "") ?? 8080
        guard let host, !host.isEmpty, host.rangeOfCharacter(from: .whitespacesAndNewlines) == nil,
              (1...65535).contains(port) else { return nil }
        let address = host.contains(":") && !host.hasPrefix("[") ? "[\(host)]" : host
        guard let url = URL(string: "https://\(address):\(port)"), url.port == port,
              url.user == nil, url.password == nil, url.path.isEmpty, url.query == nil, url.fragment == nil,
              let hostname = url.host, !hostname.contains("_") else { return nil }
        return url
    }

    public static func endpoints(
        hubURL: URL?, savedSignaling: String?, savedIssuer: String?
    ) -> (signaling: String?, issuer: String?) {
        (
            savedSignaling ?? signalingURL(for: hubURL)?.absoluteString,
            savedIssuer ?? hubURL?.appendingPathComponent("token").absoluteString
        )
    }

    private static func signalingURL(for hubURL: URL?) -> URL? {
        guard let hubURL, var components = URLComponents(url: hubURL, resolvingAgainstBaseURL: false) else {
            return nil
        }
        components.scheme = "wss"
        return components.url
    }

    public static func notice(
        legacyHubURL: URL?, completed: Bool, signaling: String, issuer: String, hasJWT: Bool
    ) -> Notice? {
        guard legacyHubURL != nil, !completed else { return nil }
        if signaling.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty
            || (!hasJWT && issuer.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty) {
            return .enterEndpoints
        }
        return nil
    }
}
