// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import Foundation
@_spi(Sample) import StreamKit
import Testing

struct LegacyHubConnectionTests {
    @Test func preservesLegacyHubForCertificateAndCloudXR() throws {
        let hub = try #require(LegacyHubConnection.hubURL(host: "2001:db8::1", port: nil))
        #expect(hub.absoluteString == "https://[2001:db8::1]:8080")
        #expect(hub.appendingPathComponent("cert").absoluteString == "https://[2001:db8::1]:8080/cert")
        #expect(hub.host?.trimmingCharacters(in: CharacterSet(charactersIn: "[]")) == "2001:db8::1")
        #expect(LegacyHubConnection.hubURL(host: "2001:db8::1", port: "") == hub)
        #expect(LegacyHubConnection.hubURL(host: "2001:db8::1", port: "not-a-port") == hub)
        #expect(LegacyHubConnection.hubURL(host: "2001:db8::1", port: " 8081 ")?.port == 8081)
        #expect(LegacyHubConnection.hubURL(host: "bad host", port: nil) == nil)
        #expect(LegacyHubConnection.hubURL(host: "hub", port: "65536") == nil)
    }

    @Test func flagsMissingAndRetiredEndpointsUntilMigrationCompletes() throws {
        let hub = try #require(LegacyHubConnection.hubURL(host: "Hub", port: "8080"))
        let liveKit = "wss://livekit.example:7883"
        let retired = "https://hub:8080/token"
        #expect(LegacyHubConnection.notice(
            legacyHubURL: hub, completed: false, signaling: "", issuer: "", hasJWT: false
        ) == .enterEndpoints)
        #expect(LegacyHubConnection.notice(
            legacyHubURL: hub, completed: false, signaling: liveKit, issuer: retired, hasJWT: false
        ) == .replaceIssuer)
        #expect(LegacyHubConnection.notice(
            legacyHubURL: hub, completed: false, signaling: liveKit, issuer: retired, hasJWT: true
        ) == nil)
        #expect(LegacyHubConnection.notice(
            legacyHubURL: hub, completed: true, signaling: liveKit, issuer: "", hasJWT: false
        ) == nil)
        #expect(LegacyHubConnection.isRetiredIssuer("https://hub:8080/token/", legacyHubURL: hub))
        #expect(!LegacyHubConnection.isRetiredIssuer("https://hub:7883/token", legacyHubURL: hub))
        #expect(!LegacyHubConnection.isRetiredIssuer("https://hub:8080/team/token", legacyHubURL: hub))
    }
}
