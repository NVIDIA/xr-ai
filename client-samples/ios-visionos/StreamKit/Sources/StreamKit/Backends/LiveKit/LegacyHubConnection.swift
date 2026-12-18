// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import Foundation

/// Migration of the Apple sample's saved hub address to separate endpoints.
@_spi(Sample)
public enum LegacyHubConnection {
    public enum Notice: Equatable {
        case enterEndpoints
        case replaceIssuer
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

    public static func isRetiredIssuer(_ value: String, legacyHubURL: URL) -> Bool {
        guard let issuer = URL(string: value.trimmingCharacters(in: .whitespacesAndNewlines)),
              issuer.scheme == "https", ["/token", "/token/"].contains(issuer.path) else { return false }
        return issuer.host?.lowercased() == legacyHubURL.host?.lowercased()
            && (issuer.port ?? 443) == (legacyHubURL.port ?? 443)
    }

    public static func notice(
        legacyHubURL: URL?, completed: Bool, signaling: String, issuer: String, hasJWT: Bool
    ) -> Notice? {
        guard let legacyHubURL, !completed else { return nil }
        if !hasJWT && isRetiredIssuer(issuer, legacyHubURL: legacyHubURL) { return .replaceIssuer }
        if signaling.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty
            || (!hasJWT && issuer.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty) {
            return .enterEndpoints
        }
        return nil
    }
}
