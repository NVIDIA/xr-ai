// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

/*
 * StreamKit — LiveKitBackend
 *
 * Implements StreamingBackend using the LiveKit WebRTC SDK.
 * This file is the only place in StreamKit that imports LiveKit directly.
 */

import AVFoundation
import CoreGraphics
import CoreMedia
import Foundation
import LiveKit

// MARK: - LiveKitBackend

/// ``StreamingBackend`` implementation that uses LiveKit WebRTC for transport.
///
/// Not intended to be used directly — create it via
/// `StreamSession(.liveKit(LiveKitConfig(…)))`.
public final class LiveKitBackend: NSObject, StreamingBackend, FrameInjectable, @unchecked Sendable {

    /// Internal SDK boundary; production uses the live operations unchanged.
    struct SDKOperations: Sendable {
        var connect: @MainActor @Sendable (Room, String, String, ConnectOptions, RoomOptions) async throws -> Void = {
            try await $0.connect(url: $1, token: $2, connectOptions: $3, roomOptions: $4)
        }
        var disconnect: @MainActor @Sendable (Room) async -> Void = { await $0.disconnect() }
        var publish: @MainActor @Sendable (Room, LocalVideoTrack, VideoPublishOptions?) async throws -> LocalTrackPublication = {
            try await $0.localParticipant.publish(videoTrack: $1, options: $2)
        }
        var unpublish: @MainActor @Sendable (Room, LocalTrackPublication) async throws -> Void = {
            try await $0.localParticipant.unpublish(publication: $1)
        }
        var stop: @MainActor @Sendable (LocalVideoTrack) async throws -> Void = { try await $0.stop() }
        var start: @MainActor @Sendable (LocalVideoTrack) async throws -> Void = { try await $0.start() }
        var publicationHandoff: @MainActor @Sendable () async -> Void = {}
    }

    // MARK: StreamingBackend hooks

    public var onConnectionStateChanged: (@Sendable (ConnectionState) -> Void)?
    public var onDataReceived: (@Sendable (_ topic: String, _ data: Data) -> Void)?
    public var onAgentStatus: (@Sendable (String) -> Void)?
    public var onNetworkMetrics: (@Sendable (NetworkMetrics) -> Void)?

    // MARK: Private constants

    /// Reserved LiveKit topic for internal agent status messages.
    /// Matches the web client's `LiveKitBackend.#STATUS_TOPIC`.
    private static let agentStatusTopic = "_agent.status"
    private static let fileStreamTopic = "_streamkit.file"
    private static let fileTopicAttribute = "_streamkit.topic"
    private static let fileReservedPrefix = "_streamkit."
    private static let fileMaxFieldBytes = 255
    private static let fileMaxAttributeKeyBytes = 128
    private static let fileMaxAttributeValueBytes = 1_024
    private static let fileMaxAttributes = 32
    private static let fileMaxAttributesBytes = 8 * 1_024

    // MARK: Private state

    private let config: LiveKitConfig
    private let sdk: SDKOperations
    private var room: Room?
    private var sessionConfig: SessionConfig = .default
    private var networkMetricsTask: Task<Void, Never>?
    private var statisticsTracks: [ObjectIdentifier: Track] = [:]
    private var connectionGeneration: UInt64 = 0
    private let microphoneOperations = MicrophoneOperations()
    private let microphoneCleanup = MicrophoneCleanup()
    // Invalidates buffer-track factories suspended across a camera stop.
    private var cameraGeneration: UInt64 = 0

    /// Publication for the device camera track (iOS) or ARKit track (visionOS).
    /// Nil on simulator — all video goes through the buffer track path.
    private var cameraPublication: LocalTrackPublication?

    /// Buffer-capturer-backed track for frame injection.
    /// Created lazily on the first injectVideoFrame(_:) call (or by startCamera on simulator).
    private var bufferTrack: LocalVideoTrack?

    /// Publication for the buffer-capturer track. Published after the first injected frame.
    private var bufferPublication: LocalTrackPublication?
    private var cameraPublishDefaults = VideoPublishOptions()
    private var cameraPublishTask: (track: LocalVideoTrack, generation: UInt64, task: Task<LocalTrackPublication, any Error>)?
    private let cameraOperations = CameraOperations()
    private var cameraCaptureCleanup: [LocalVideoTrack] = []
    private var partialCameraStarts: [LocalVideoTrack] = []

    /// Currently active local camera track (device camera, ARKit, or simulator
    /// buffer capturer). Used by ``CameraPreviewView`` to render the outgoing
    /// stream locally. Nil while the camera is stopped.
    public internal(set) var localCameraTrack: LocalVideoTrack?

    #if targetEnvironment(simulator)
    /// Background task that feeds synthetic test frames into the buffer track.
    /// Runs while the simulated camera is "active".
    private var simulatorFrameTask: Task<Void, Never>?
    #endif

    // MARK: - Init

    init(config: LiveKitConfig, sdk: SDKOperations = SDKOperations()) {
        self.config = config
        self.sdk = sdk
    }

    // MARK: - Audio preparation

    /// Configures `AVAudioSession` for voice capture and pre-requests microphone
    /// permission. Idempotent. Call once at app launch before any
    /// `StreamSession.connect(...)`. Without this the first `startAudio()` on
    /// a fresh process races the system permission prompt against an
    /// `AVAudioSession` still at the default `.soloAmbient` category; the
    /// LiveKit SDK publishes a silent audio track and silently retries every 5 s.
    public static func prepareAudio() {
        #if !targetEnvironment(simulator) && (os(iOS) || os(visionOS))
        let session = AVAudioSession.sharedInstance()
        #if os(iOS)
        let options: AVAudioSession.CategoryOptions = [
            .allowBluetooth,
            .allowBluetoothA2DP,
            .defaultToSpeaker,
            .mixWithOthers,
        ]
        #else
        let options: AVAudioSession.CategoryOptions = [.mixWithOthers]
        #endif
        // Set the category only; LiveKit's AudioManager owns session activation,
        // so calling setActive(true) here would race its management. A rejected
        // category must be logged, not swallowed: otherwise the first publish
        // falls back to a silent track and retries every 5 s with no visible cause.
        do {
            try session.setCategory(.playAndRecord, mode: .voiceChat, options: options)
        } catch {
            mediaLog.error("prepareAudio: setCategory(.playAndRecord, .voiceChat) failed: \(error.localizedDescription, privacy: .public)")
        }
        AVAudioApplication.requestRecordPermission { _ in }
        #endif
    }

    // MARK: - StreamingBackend: connect / disconnect

    /// Establishes the WebRTC peer connection and data channel only.
    /// Audio and camera are not started — call ``startAudio(config:)`` and
    /// ``startCamera(config:)`` explicitly after connecting.
    @MainActor
    public func connect(config sessionConfig: SessionConfig) async throws {
        self.sessionConfig = sessionConfig

        try await tearDown(.reconnect)
        let generation = connectionGeneration

        // Signaling requires WSS, including on loopback.
        let url: String
        if let endpoint = config.liveKitURL {
            guard endpoint.scheme == "wss", let host = endpoint.host, !host.contains("_"),
                  endpoint.user == nil, endpoint.password == nil, endpoint.query == nil, endpoint.fragment == nil,
                  (1...65535).contains(endpoint.port ?? 443) else { throw StreamError.invalidLiveKitURL }
            url = endpoint.absoluteString
        } else {
            guard !config.host.isEmpty else { throw StreamError.invalidHost(config.host) }
            url = "wss://\(config.host):\(config.port)"
        }

        let token: String
        if let t = config.token, !t.isEmpty {
            token = t
        } else if let tokenURL = config.tokenURL {
            token = try await Self.fetchToken(from: tokenURL, identity: sessionConfig.identity)
        } else {
            throw StreamError.missingToken
        }
        guard connectionGeneration == generation else { throw StreamError.notConnected }

        #if targetEnvironment(simulator)
        // Disable Voice-Processing I/O (AUVoiceIO) before the room connects.
        // AUVoiceIO doesn't exist in the simulator and causes error 4010 when the
        // mic is started. We must call this *before* the audio engine starts, not
        // immediately before startMicrophone — the required engine restart needs
        // time to complete, and the connection handshake provides that gap.
        try? AudioManager.shared.setVoiceProcessingEnabled(false)
        #endif

        let room = Room()
        self.room = room
        room.delegates.add(delegate: self)

        let roomOptions = RoomOptions(stopLocalTrackOnUnpublish: true)
        cameraPublishDefaults = roomOptions.defaultVideoPublishOptions
        // Audio isolation: when hubIdentity is set, disable auto-subscribe and
        // subscribe only to the hub participant's tracks (post-connect below +
        // the didPublishTrack delegate), so a client never receives another
        // participant's microphone.
        let connectOptions = ConnectOptions(
            autoSubscribe: config.hubIdentity == nil,
            socketConnectTimeoutInterval: 5,   // fail fast if the host is unreachable
            primaryTransportConnectTimeout: 5  // fail fast if ICE/DTLS stalls
        )
        try await sdk.connect(room, url, token, connectOptions, roomOptions)
        guard self.room === room, connectionGeneration == generation else {
            await sdk.disconnect(room)
            throw StreamError.notConnected
        }

        // Subscribe to any hub tracks already published before we connected.
        if let hub = config.hubIdentity {
            let hubID = Participant.Identity(from: hub)
            for participant in room.remoteParticipants.values where participant.identity == hubID {
                for publication in participant.trackPublications.values {
                    if let remotePub = publication as? RemoteTrackPublication {
                        try? await remotePub.set(subscribed: true)
                    }
                }
            }
        }
        guard self.room === room, connectionGeneration == generation else { throw StreamError.notConnected }
        startNetworkMetricsReporting(for: room)
    }

    @MainActor
    public func disconnect() async throws {
        try await tearDown(.disconnect)
    }

    // MARK: - StreamingBackend: audio

    @MainActor
    public func startAudio(config: AudioConfig) async throws {
        guard let room, room.connectionState == .connected else {
            throw StreamError.notConnected
        }

        let generation = connectionGeneration
        try await microphoneOperations.start(config: config) { [self] in
            guard self.room === room, connectionGeneration == generation,
                  room.connectionState == .connected else { throw StreamError.notConnected }
            let captureOptions = AudioCaptureOptions(from: config)
            try AudioManager.shared.setEngineAvailability(.default)
            // Publishing waits for the first frame, so input must be prepared first.
            try await AudioManager.shared.setRecordingAlwaysPreparedMode(
                true, audioProcessingOptions: captureOptions.recordingProcessingOptions
            )
            try Task.checkCancellation()
            guard self.room === room, connectionGeneration == generation,
                  room.connectionState == .connected else { throw StreamError.notConnected }
            try await room.localParticipant.setMicrophone(
                enabled: true,
                captureOptions: captureOptions
            )
            try Task.checkCancellation()
            guard self.room === room, connectionGeneration == generation,
                  room.connectionState == .connected else { throw StreamError.notConnected }
        } cleanup: { [self] in
            try await stopMicrophone(in: room)
        }
    }

    @MainActor
    public func stopAudio() async throws {
        let room = room
        try await microphoneOperations.stop { [self] in
            try await stopMicrophone(in: room)
        }
    }

    @MainActor
    private func stopMicrophone(in room: Room?) async throws {
        let publications = room?.localParticipant.localAudioTracks.filter { $0.source == .microphone } ?? []
        try await microphoneCleanup.stop(publications: publications) { publication in
            // The retained closure owns the room as well as the publication, so
            // cleanup can retry after disconnect has cleared self.room.
            try await room?.localParticipant.unpublish(publication: publication)
        } release: { [self] in
            try await releaseRecordingEngine()
        }
    }

    // MARK: - StreamingBackend: camera

    private func videoPublishOptions(_ encoding: CameraEncodingConfig?) throws -> VideoPublishOptions? {
        try cameraPublishOptions(encoding, defaults: cameraPublishDefaults)
    }

    @MainActor
    private func publishCameraTrack(_ track: LocalVideoTrack, room: Room,
                                    encoding: CameraEncodingConfig?) async throws -> LocalTrackPublication {
        let generation = cameraGeneration
        if let pending = cameraPublishTask, pending.track === track {
            guard pending.generation == generation else { throw CancellationError() }
            let publication = try await pending.task.value
            try Task.checkCancellation()
            guard cameraGeneration == generation else { throw CancellationError() }
            return publication
        }
        let connection = connectionGeneration
        let task = Task {
            try await performCameraPublication(track, room: room, encoding: encoding,
                                               generation: generation, connection: connection)
        }
        cameraPublishTask = (track, generation, task)
        defer {
            if cameraPublishTask?.track === track,
               cameraPublishTask?.generation == generation { cameraPublishTask = nil }
        }
        let publication = try await withTaskCancellationHandler {
            try await task.value
        } onCancel: { task.cancel() }
        await sdk.publicationHandoff()
        guard cameraGeneration == generation else { throw CancellationError() }
        return publication
    }

    @MainActor
    private func performCameraPublication(_ track: LocalVideoTrack, room: Room,
                                          encoding: CameraEncodingConfig?,
                                          generation: UInt64, connection: UInt64) async throws -> LocalTrackPublication {
        var options = try videoPublishOptions(encoding)
        do {
            try Task.checkCancellation()
            // A failed rollback remains owned; a retry must release it before
            // replacing the retained cleanup obligation with another track.
            try await stopCameraCaptureCleanup()
            try Task.checkCancellation()
            retainCameraCapture(track)
            do { try await sdk.start(track) }
            catch {
                // LiveKit's capturer increments its start counter before a
                // device start can throw; Track.start has not committed its
                // started state, so Track.stop alone would be a no-op.
                partialCameraStarts.append(track)
                throw error
            }
            if let encoding, options?.simulcast == true, cameraPublishDefaults.simulcastLayers.isEmpty {
                // The SDK starts capture before computing its default layers.
                // Resolve the same real metadata, not capture hints or ratios.
                let dimensions = try await cameraDimensions(track.capturer)
                options = try cameraPublishOptions(encoding, defaults: cameraPublishDefaults, dimensions: dimensions)
            }
            try Task.checkCancellation()
            guard self.room === room, room.connectionState == .connected,
                  connectionGeneration == connection else { throw StreamError.notConnected }
            guard cameraGeneration == generation else { throw CancellationError() }
            let publication = try await sdk.publish(room, track, options)
            guard !Task.isCancelled, self.room === room, connectionGeneration == connection,
                  cameraGeneration == generation else {
                // Retain the exact artifact if its unpublish fails, so stop
                // can retry instead of treating a failed task as released.
                if track === bufferTrack { bufferPublication = publication }
                else { cameraPublication = publication }
                try await Task { try await sdk.unpublish(room, publication) }.value
                if bufferPublication === publication { bufferPublication = nil }
                if cameraPublication === publication { cameraPublication = nil }
                throw CancellationError()
            }
            // The producer commits cleanup ownership before exposing its result
            // to a caller that may already have been invalidated by stop.
            if track === bufferTrack { bufferPublication = publication }
            else { cameraPublication = publication }
            cameraCaptureCleanup.removeAll { $0 === track }
            return publication
        } catch {
            // This helper owns capture until a publication is handed back.
            // SDK stop is idempotent when publish already rolled capture back.
            try await stopCameraCaptureCleanup()
            throw error
        }
    }

    @MainActor
    public func startCamera(config: CameraConfig) async throws {
        guard let requestedRoom = room, requestedRoom.connectionState == .connected else {
            throw StreamError.notConnected
        }
        let connection = connectionGeneration
        try await cameraOperations.start { [self] in
            guard self.room === requestedRoom, connectionGeneration == connection else {
                throw StreamError.notConnected
            }
            try await performCameraStart(config: config)
        }
    }

    @MainActor
    private func performCameraStart(config: CameraConfig) async throws {
        guard let room, room.connectionState == .connected else {
            throw StreamError.notConnected
        }

        _ = try videoPublishOptions(config.encoding)

        // Stop any currently active camera before starting a new one.
        cameraGeneration &+= 1
        try await performCameraStop()
        try Task.checkCancellation()
        let publicationGeneration = cameraGeneration

        #if targetEnvironment(simulator)
        // No physical camera in any simulator (iOS or visionOS). Set up the buffer track, capture one synthetic
        // frame to resolve stream dimensions, publish synchronously, then start the frame loop.
        // Capturing before publish is a LiveKit requirement — publish times out otherwise.
        // The frame loop feeds frames directly to the capturer (not through injectVideoFrame)
        // so publish is only ever called once, here, not concurrently from the loop.
        let generation = cameraGeneration
        let connection = connectionGeneration
        let simTrack = await LocalVideoTrack.createBufferTrack(name: "meta-camera", source: .camera)
        try Task.checkCancellation()
        guard self.room === room, room.connectionState == .connected,
              connectionGeneration == connection else { throw StreamError.notConnected }
        guard cameraGeneration == generation else { throw CancellationError() }
        bufferTrack = simTrack
        // Seed one frame before publish so LiveKit can resolve stream dimensions.
        // Prefer the first GIF frame so the seed matches the loop content.
        let seedBuffer: CMSampleBuffer? = {
            let pts = CMClockGetTime(CMClockGetHostTimeClock())
            if let frames = Self.loadGIFFrames() {
                return Self.sampleBuffer(from: frames[0].image, pts: pts)
            }
            return Self.makeSyntheticSampleBuffer(frameIndex: 0)
        }()
        if let seed = seedBuffer, let capturer = simTrack.capturer as? BufferCapturer {
            capturer.capture(seed)
        }
        let publication = try await publishCameraTrack(simTrack, room: room, encoding: config.encoding)
        guard cameraGeneration == publicationGeneration else { throw CancellationError() }
        bufferPublication = publication
        localCameraTrack = simTrack
        simulatorFrameTask = Task { [weak self] in
            await self?.runSimulatorFrameLoop(startingAt: 1)
        }

        #elseif os(visionOS)
        // ARKit passthrough camera — device only, requires an open ImmersiveSpace and
        // the com.apple.developer.arkit.main-camera-access.allow enterprise entitlement.
        let track = makeVisionOSTrack()
        let publication = try await publishCameraTrack(track, room: room, encoding: config.encoding)
        guard cameraGeneration == publicationGeneration else { throw CancellationError() }
        cameraPublication = publication
        localCameraTrack = track

        #else
        // Physical iOS/iPadOS camera.
        let track = makeIOSTrack(config: config)
        let publication = try await publishCameraTrack(track, room: room, encoding: config.encoding)
        guard cameraGeneration == publicationGeneration else { throw CancellationError() }
        cameraPublication = publication
        localCameraTrack = track
        #endif
    }

    @MainActor
    public func stopCamera() async throws {
        cameraGeneration &+= 1
        try await cameraOperations.stop { [self] in try await performCameraStop() }
    }

    @MainActor
    private func performCameraStop() async throws {
        if let pending = cameraPublishTask {
            pending.task.cancel()
            // Drain owned capture/publication before releasing its track. If
            // the task completed just before stop, take its exact publication
            // into the usual retryable cleanup fields before the caller resumes.
            // ignored: the start caller observes failure; cleanup still drains its exact owned resources.
            if let publication = try? await pending.task.value {
                if pending.track === bufferTrack { bufferPublication = publication }
                else { cameraPublication = publication }
            }
        }
        #if targetEnvironment(simulator)
        // Stop the synthetic frame generator first so no more frames are injected.
        simulatorFrameTask?.cancel()
        simulatorFrameTask = nil
        #endif

        var failure: (any Error)?
        // Unpublish device / ARKit camera track.
        if let pub = cameraPublication {
            if let track = pub.track as? LocalVideoTrack { retainCameraCapture(track) }
            do {
                if let room { try await sdk.unpublish(room, pub) }
                if cameraPublication === pub { cameraPublication = nil }
            } catch { failure = error }
        }

        // Unpublish and teardown the buffer-capturer track.
        if let pub = bufferPublication {
            if let track = pub.track as? LocalVideoTrack { retainCameraCapture(track) }
            do {
                if let room { try await sdk.unpublish(room, pub) }
                if bufferPublication === pub { bufferPublication = nil }
            } catch { if failure == nil { failure = error } }
        }
        do { try await stopCameraCaptureCleanup() }
        catch { if failure == nil { failure = error } }
        if let failure { throw failure }
        bufferTrack = nil
        localCameraTrack = nil
    }

    @MainActor
    private func retainCameraCapture(_ track: LocalVideoTrack) {
        if !cameraCaptureCleanup.contains(where: { $0 === track }) { cameraCaptureCleanup.append(track) }
    }

    @MainActor
    private func stopCameraCaptureCleanup() async throws {
        var failure: (any Error)?
        for track in cameraCaptureCleanup {
            do {
                if partialCameraStarts.contains(where: { $0 === track }) {
                    _ = try await Task { try await track.capturer.stopCapture() }.value
                    partialCameraStarts.removeAll { $0 === track }
                } else {
                    try await Task { try await sdk.stop(track) }.value
                }
                cameraCaptureCleanup.removeAll { $0 === track }
            } catch { if failure == nil { failure = error } }
        }
        if let failure { throw failure }
    }

    @MainActor
    public func captureImage(config: CameraConfig) async throws -> CapturedImage {
        guard let room, room.connectionState == .connected else { throw StreamError.notConnected }
        if let localCameraTrack {
            return try await StillImageCapture.capture(track: localCameraTrack)
        }

        #if targetEnvironment(simulator)
        let generation = cameraGeneration
        let connection = connectionGeneration
        let track = await LocalVideoTrack.createBufferTrack(name: "still-capture", source: .camera)
        try Task.checkCancellation()
        guard self.room === room, room.connectionState == .connected,
              connectionGeneration == connection else { throw StreamError.notConnected }
        guard cameraGeneration == generation else { throw CancellationError() }
        let pending = Task { try await StillImageCapture.capture(track: track) }
        await Task.yield()
        let pts = CMClockGetTime(CMClockGetHostTimeClock())
        let sample = Self.loadGIFFrames().flatMap { Self.sampleBuffer(from: $0[0].image, pts: pts) }
            ?? Self.makeSyntheticSampleBuffer(frameIndex: 0)
        guard let sample, let capturer = track.capturer as? BufferCapturer else {
            pending.cancel()
            throw StreamError.imageCaptureUnavailable("Simulator still capture failed.")
        }
        capturer.capture(sample)
        return try await pending.value
        #elseif os(visionOS)
        let track = makeVisionOSTrack()
        #else
        let track = makeIOSTrack(config: config)
        #endif

        #if !targetEnvironment(simulator)
        try await track.start()
        do {
            let image = try await StillImageCapture.capture(track: track)
            try? await track.stop()
            return image
        } catch {
            try? await track.stop()
            throw error
        }
        #endif
    }

    // MARK: - FrameInjectable

    /// Push a ``CMSampleBuffer`` from an external camera source into the LiveKit video stream.
    ///
    /// Frames from any external camera — such as the **Meta wearables SDK** — can be
    /// streamed to remote participants by calling this method for every buffer the SDK
    /// delivers. A `BufferCapturer`-backed LiveKit track is created on the first call
    /// and published to the room automatically once dimensions are known.
    ///
    /// On the **simulator** this is called internally by `startCamera()` with synthetic
    /// test frames, so you can exercise the full pipeline without hardware.
    ///
    /// - Parameter sampleBuffer: A `CMSampleBuffer` containing a `CVPixelBuffer`.
    ///   The pixel format must be one supported by LiveKit
    ///   (`kCVPixelFormatType_420YpCbCr8BiPlanarFullRange`, `kCVPixelFormatType_32BGRA`, etc.).
    /// - Throws: ``StreamError/notConnected`` if not connected.
    public func injectVideoFrame(_ sampleBuffer: sending CMSampleBuffer) async throws {
        try await injectVideoFrame(sampleBuffer, encoding: nil)
    }

    public func injectVideoFrame(_ sampleBuffer: sending CMSampleBuffer,
                                 encoding: CameraEncodingConfig?) async throws {
        try await injectCameraFrame(sampleBuffer, encoding: encoding)
    }

    @MainActor
    private func injectCameraFrame(_ sampleBuffer: sending CMSampleBuffer,
                                   encoding: CameraEncodingConfig?) async throws {
        guard let room, room.connectionState == .connected else {
            throw StreamError.notConnected
        }
        guard !cameraOperations.isStopping,
              cameraCaptureCleanup.isEmpty || cameraPublishTask?.generation == cameraGeneration else {
            throw CancellationError()
        }
        if bufferPublication != nil && !cameraOperations.hasPendingStart {
            (bufferTrack?.capturer as? BufferCapturer)?.capture(sampleBuffer)
            return
        }
        let generation = cameraGeneration
        let connection = connectionGeneration
        try await cameraOperations.start { [self] in
            guard self.room === room, connectionGeneration == connection else { throw StreamError.notConnected }
            guard cameraGeneration == generation else { throw CancellationError() }
            try await performInjectCameraFrame(sampleBuffer, room: room, encoding: encoding)
        }
    }

    @MainActor
    private func performInjectCameraFrame(_ sampleBuffer: CMSampleBuffer, room: Room,
                                          encoding: CameraEncodingConfig?) async throws {
        // Subsequent frames retain the publication's policy. Validate/map only
        // when these options can actually be consumed by a first publication.
        if bufferPublication == nil { _ = try videoPublishOptions(encoding) }

        // Create the buffer track lazily — allows calling injectVideoFrame without
        // calling startCamera first (useful for the Meta wearables use case on device).
        if bufferTrack == nil {
            let generation = cameraGeneration
            let connection = connectionGeneration
            let t = await LocalVideoTrack.createBufferTrack(name: "meta-camera", source: .camera)
            try Task.checkCancellation()
            guard self.room === room, room.connectionState == .connected,
                  connectionGeneration == connection else { throw StreamError.notConnected }
            guard cameraGeneration == generation else { throw CancellationError() }
            // Another frame may have installed a track while the factory was suspended.
            if bufferTrack == nil {
                bufferTrack = t
                localCameraTrack = t
            }
        }

        guard let track = bufferTrack,
              let capturer = track.capturer as? BufferCapturer else { return }

        // Deliver the frame (LiveKit resolves stream dimensions on the first call).
        capturer.capture(sampleBuffer)

        // Publish the track lazily — dimensions are now known from the frame above.
        if bufferPublication == nil {
            let generation = cameraGeneration
            let publication = try await publishCameraTrack(track, room: room, encoding: encoding)
            guard cameraGeneration == generation else { throw CancellationError() }
            bufferPublication = publication
        }
    }

    // MARK: - StreamingBackend: data

    public func send(_ data: Data, reliable: Bool) async throws {
        try await send(data, reliable: reliable, topic: nil)
    }

    public func send(_ data: Data, reliable: Bool, topic: String?) async throws {
        guard let room, room.connectionState == .connected else {
            throw StreamError.notConnected
        }
        // Address outbound data to the hub participant only so it is not
        // broadcast to — and surfaced by — other participants sharing the room.
        // Clients only ever talk to the hub. nil hubIdentity → whole-room broadcast.
        let destinations = config.hubIdentity.map { [Participant.Identity(from: $0)] } ?? []
        let options = DataPublishOptions(destinationIdentities: destinations, topic: topic, reliable: reliable)
        try await room.localParticipant.publish(data: data, options: options)
    }

    public func sendBytes(_ data: Data, options: FileSendOptions) async throws -> FileTransferInfo {
        let effective = try makeFileOptions(options, size: data.count, defaultName: nil)
        let connection = try activeByteStreamConnection()
        let streamID: String
        do {
            streamID = try await LiveKitByteStreamWriter.sendBytes(
                data,
                options: effective.wire,
                connection: connection,
                isConnectionActive: isByteStreamConnectionActive
            )
        } catch ByteStreamTransportError.connectionChanged {
            throw StreamError.fileTransferIncomplete
        }
        return effective.transferInfo(id: streamID)
    }

    public func sendFile(_ fileURL: URL, options: FileSendOptions) async throws -> FileTransferInfo {
        var effective = try makeFileOptions(
            options,
            size: 0,
            defaultName: fileURL.lastPathComponent
        )
        let connection = try activeByteStreamConnection()
        let values: URLResourceValues
        do {
            values = try fileURL.resourceValues(
                forKeys: [.fileSizeKey, .isRegularFileKey]
            )
        } catch {
            throw StreamError.invalidFileMetadata("file is not readable")
        }
        guard values.isRegularFile == true, let size = values.fileSize else {
            throw StreamError.invalidFileMetadata("file is not readable")
        }
        effective = effective.withSize(size)
        let streamID: String
        do {
            streamID = try await LiveKitByteStreamWriter.sendFile(
                fileURL,
                options: effective.wire,
                connection: connection,
                isConnectionActive: isByteStreamConnectionActive
            )
        } catch ByteStreamTransportError.connectionChanged {
            throw StreamError.fileTransferIncomplete
        }
        return effective.transferInfo(id: streamID)
    }

    // MARK: - Private helpers

    /// Roll the recording engine back to its idle state: drop prepared mode and
    /// take the mic input side down so the OS mic indicator clears, leaving output
    /// up for agent playback.
    private func releaseRecordingEngine() async throws {
        try await MicrophoneCleanup.releaseEngine {
            try await AudioManager.shared.setRecordingAlwaysPreparedMode(false)
        } releaseInput: {
            try AudioManager.shared.setEngineAvailability(
                AudioEngineAvailability(isInputAvailable: false, isOutputAvailable: true)
            )
        }
    }

    private struct EffectiveFileOptions {
        let topic: String
        let name: String
        let mimeType: String
        let size: Int
        let wire: ByteStreamWireOptions

        func transferInfo(id: String) -> FileTransferInfo {
            FileTransferInfo(
                id: id,
                topic: topic,
                name: name,
                mimeType: mimeType,
                size: size
            )
        }

        func withSize(_ size: Int) -> EffectiveFileOptions {
            EffectiveFileOptions(
                topic: topic,
                name: name,
                mimeType: mimeType,
                size: size,
                wire: ByteStreamWireOptions(
                    topic: wire.topic,
                    attributes: wire.attributes,
                    destinationIdentities: wire.destinationIdentities,
                    mimeType: wire.mimeType,
                    name: wire.name,
                    totalSize: size
                )
            )
        }
    }

    private func makeByteStreamWireOptions(
        topic: String,
        attributes: [String: String],
        mimeType: String?,
        name: String?,
        totalSize: Int
    ) -> ByteStreamWireOptions {
        ByteStreamWireOptions(
            topic: topic,
            attributes: attributes,
            destinationIdentities: config.hubIdentity.map {
                [Participant.Identity(from: $0)]
            } ?? [],
            mimeType: mimeType,
            name: name,
            totalSize: totalSize
        )
    }

    private func makeFileOptions(
        _ options: FileSendOptions,
        size: Int,
        defaultName: String?
    ) throws -> EffectiveFileOptions {
        let topic = try Self.validateFileField(
            options.topic,
            name: "topic",
            maxBytes: Self.fileMaxFieldBytes
        )
        guard !topic.hasPrefix(Self.fileReservedPrefix) else {
            throw StreamError.invalidFileMetadata("topic uses the reserved _streamkit. prefix")
        }
        let name = try Self.validateFileField(
            options.name ?? defaultName,
            name: "name",
            maxBytes: Self.fileMaxFieldBytes
        )
        let mimeType = try Self.validateFileField(
            options.mimeType.flatMap { $0.isEmpty ? nil : $0 } ?? "application/octet-stream",
            name: "MIME type",
            maxBytes: Self.fileMaxFieldBytes
        )
        var attributes = options.attributes
        guard attributes.count <= Self.fileMaxAttributes else {
            throw StreamError.invalidFileMetadata("attributes exceed 32 application entries")
        }
        var attributeBytes = 0
        for (key, value) in attributes {
            _ = try Self.validateFileField(
                key,
                name: "attribute key",
                maxBytes: Self.fileMaxAttributeKeyBytes
            )
            _ = try Self.validateFileField(
                value,
                name: "attribute value",
                maxBytes: Self.fileMaxAttributeValueBytes,
                allowsEmpty: true
            )
            guard !key.hasPrefix(Self.fileReservedPrefix) else {
                throw StreamError.invalidFileMetadata("attribute \(key) is reserved")
            }
            attributeBytes += key.utf8.count + value.utf8.count
        }
        guard attributeBytes <= Self.fileMaxAttributesBytes else {
            throw StreamError.invalidFileMetadata("attributes exceed 8192 UTF-8 bytes")
        }
        attributes[Self.fileTopicAttribute] = topic
        return EffectiveFileOptions(
            topic: topic,
            name: name,
            mimeType: mimeType,
            size: size,
            wire: makeByteStreamWireOptions(
                topic: Self.fileStreamTopic,
                attributes: attributes,
                mimeType: mimeType,
                name: name,
                totalSize: size
            )
        )
    }

    private func activeByteStreamConnection() throws -> ByteStreamConnection {
        guard let room, room.connectionState == .connected else {
            throw StreamError.notConnected
        }
        return ByteStreamConnection(room: room, generation: connectionGeneration)
    }

    private func isByteStreamConnectionActive(_ connection: ByteStreamConnection) -> Bool {
        room === connection.room &&
            connectionGeneration == connection.generation &&
            connection.room.connectionState == .connected
    }

    private static func validateFileField(
        _ value: String?,
        name: String,
        maxBytes: Int,
        allowsEmpty: Bool = false
    ) throws -> String {
        guard let value, allowsEmpty || !value.isEmpty else {
            throw StreamError.invalidFileMetadata("\(name) must be nonempty")
        }
        guard !value.contains("\0") else {
            throw StreamError.invalidFileMetadata("\(name) cannot contain NUL")
        }
        guard value.utf8.count <= maxBytes else {
            throw StreamError.invalidFileMetadata(
                "\(name) exceeds \(maxBytes) UTF-8 bytes"
            )
        }
        return value
    }

    private enum TeardownPurpose { case disconnect, reconnect }

    @MainActor
    private func tearDown(_ purpose: TeardownPurpose) async throws {
        connectionGeneration &+= 1
        cameraGeneration &+= 1
        let room = room
        self.room = nil
        try await microphoneOperations.disconnect { [self] in
            try await stopMicrophone(in: room)
        } close: { [self] in
            do { try await closeRoom(room) }
            catch {
                switch purpose {
                case .disconnect: throw error
                case .reconnect:
                    // isolation boundary: camera quarantine must not prevent transport admission.
                    mediaLog.error("Camera remains unavailable after transport close: \(error.localizedDescription, privacy: .public)")
                }
            }
        }
    }

    @MainActor
    private func closeRoom(_ closingRoom: Room?) async throws {
        try await cameraOperations.stop { [self] in try await closeCameraRoom(closingRoom) }
    }

    @MainActor
    private func closeCameraRoom(_ closingRoom: Room?) async throws {
        let cameraTask = cameraPublishTask
        cameraTask?.task.cancel()
        if let track = cameraPublication?.track as? LocalVideoTrack { retainCameraCapture(track) }
        if let track = bufferPublication?.track as? LocalVideoTrack { retainCameraCapture(track) }
        let metricsTask = networkMetricsTask
        metricsTask?.cancel()
        networkMetricsTask = nil
        await metricsTask?.value
        let reportedTracks = Array(statisticsTracks.values)
        statisticsTracks.removeAll()
        for track in reportedTracks {
            await track.set(reportStatistics: false)
        }
        #if targetEnvironment(simulator)
        simulatorFrameTask?.cancel()
        simulatorFrameTask = nil
        #endif

        if let closingRoom {
            closingRoom.delegates.remove(delegate: self)
            await sdk.disconnect(closingRoom)
        }
        // ignored: the start caller owns its result; retained capture cleanup below owns release failure.
        _ = try? await cameraTask?.task.value
        cameraPublishTask = nil
        if let track = cameraPublication?.track as? LocalVideoTrack { retainCameraCapture(track) }
        if let track = bufferPublication?.track as? LocalVideoTrack { retainCameraCapture(track) }
        defer {
            cameraPublication = nil
            bufferPublication = nil
            bufferTrack = nil
            localCameraTrack = nil
        }
        // The connection is closed even if native capture release fails. Its
        // exact owner survives for retry and the caller receives the failure.
        try await stopCameraCaptureCleanup()
    }

    private func startNetworkMetricsReporting(for room: Room) {
        networkMetricsTask?.cancel()
        networkMetricsTask = Task { [weak self] in
            while !Task.isCancelled {
                guard let self, self.room === room else { return }
                guard room.connectionState != .disconnected else { return }
                if room.connectionState == .connected {
                    let metrics = await self.collectNetworkMetrics(from: room)
                    if !Task.isCancelled,
                       self.room === room,
                       room.connectionState == .connected {
                        self.onNetworkMetrics?(metrics)
                    }
                }
                try? await Task.sleep(nanoseconds: 1_000_000_000)
            }
        }
    }

    private func collectNetworkMetrics(from room: Room) async -> NetworkMetrics {
        var tracks = room.localParticipant.trackPublications.values.compactMap(\.track)
        for participant in room.remoteParticipants.values {
            tracks.append(contentsOf: participant.trackPublications.values.compactMap(\.track))
        }
        let currentTrackIDs = Set(tracks.map { ObjectIdentifier($0) })
        let departedTracks = statisticsTracks.filter { !currentTrackIDs.contains($0.key) }
        for (id, track) in departedTracks {
            await track.set(reportStatistics: false)
            statisticsTracks.removeValue(forKey: id)
        }
        for track in tracks {
            let id = ObjectIdentifier(track)
            if statisticsTracks[id] == nil {
                statisticsTracks[id] = track
                await track.set(reportStatistics: true)
            }
        }

        let statistics = tracks.compactMap(\.statistics)
        let selectedPairIDs = Set(statistics.compactMap { $0.transportStats?.selectedCandidatePairId })
        let candidatePairs = statistics.flatMap(\.iceCandidatePair)
        let selectedPairs = candidatePairs.filter { selectedPairIDs.contains($0.id) }
        let activePairs = selectedPairs.isEmpty
            ? candidatePairs.filter { $0.nominated == true }
            : selectedPairs
        let roundTripTimeMs = activePairs
            .compactMap(\.currentRoundTripTime)
            .filter { $0.isFinite && $0 >= 0 }
            .max()
            .map { $0 * 1_000 }
        let receiveJitterMs = statistics
            .lazy
            .flatMap(\.inboundRtpStream)
            .compactMap(\.jitter)
            .filter { $0.isFinite && $0 >= 0 }
            .max()
            .map { $0 * 1_000 }

        return NetworkMetrics(
            quality: room.localParticipant.connectionQuality.toStreamKitQuality(),
            roundTripTimeMs: roundTripTimeMs,
            receiveJitterMs: receiveJitterMs
        )
    }

    // MARK: - Track factories

    #if os(visionOS) && !targetEnvironment(simulator)
    private func makeVisionOSTrack() -> LocalVideoTrack {
        // ARCameraFrameProvider streams at the hardware's native resolution;
        // dimension/fps hints are ignored by the system.
        // Requires com.apple.developer.arkit.main-camera-access.allow entitlement.
        return LocalVideoTrack.createARCameraTrack(options: ARCameraCaptureOptions())
    }
    #elseif !os(visionOS) && !targetEnvironment(simulator)
    private func makeIOSTrack(config: CameraConfig) -> LocalVideoTrack {
        let options = CameraCaptureOptions(position: config.avCapturePosition)
        return LocalVideoTrack.createCameraTrack(options: options)
    }
    #endif

    // MARK: - Simulator frame loop

    #if targetEnvironment(simulator)

    // ── GIF frame type ───────────────────────────────────────────────────────────

    private struct GIFFrame {
        let image: CGImage
        /// Display duration in nanoseconds.
        let durationNanos: UInt64
    }

    // ── GIF loader ───────────────────────────────────────────────────────────────

    /// Loads ``SimulatorFeed.gif`` from the StreamKit bundle.
    ///
    /// To use a custom feed, replace `StreamKit/Sources/StreamKit/Resources/SimulatorFeed.gif`
    /// with any animated GIF before building. The file is declared as a package resource so
    /// Swift Package Manager copies it into `Bundle.module` automatically.
    ///
    /// Returns `nil` if the file is missing or unreadable, in which case the frame loop
    /// falls back to a synthetic colour-cycling pattern.
    private static func loadGIFFrames() -> [GIFFrame]? {
        guard let url  = Bundle.module.url(forResource: "SimulatorFeed", withExtension: "gif"),
              let data = try? Data(contentsOf: url),
              let src  = CGImageSourceCreateWithData(data as CFData, nil)
        else { return nil }

        let count = CGImageSourceGetCount(src)
        guard count > 0 else { return nil }

        var frames: [GIFFrame] = []
        for i in 0 ..< count {
            guard let img = CGImageSourceCreateImageAtIndex(src, i, nil) else { continue }

            // Prefer unclampedDelayTime (more accurate for variable-rate GIFs).
            let props    = CGImageSourceCopyPropertiesAtIndex(src, i, nil) as? [CFString: Any]
            let gifProps = props?[kCGImagePropertyGIFDictionary] as? [CFString: Any]
            let secs = (gifProps?[kCGImagePropertyGIFUnclampedDelayTime] as? Double)
                    ?? (gifProps?[kCGImagePropertyGIFDelayTime]          as? Double)
                    ?? (1.0 / 12.0)

            frames.append(GIFFrame(image: img, durationNanos: UInt64(max(secs, 0.01) * 1_000_000_000)))
        }
        return frames.isEmpty ? nil : frames
    }

    // ── CGImage → CMSampleBuffer conversion ─────────────────────────────────────

    private static func sampleBuffer(from image: CGImage, pts: CMTime) -> CMSampleBuffer? {
        let w = image.width, h = image.height

        // Allocate a BGRA pixel buffer (IOSurface-backed so LiveKit can consume it).
        var pb: CVPixelBuffer?
        let attrs = [kCVPixelBufferIOSurfacePropertiesKey: [:] as CFDictionary] as CFDictionary
        guard CVPixelBufferCreate(kCFAllocatorDefault, w, h,
                                  kCVPixelFormatType_32BGRA, attrs, &pb) == kCVReturnSuccess,
              let pixelBuffer = pb else { return nil }

        // Draw the CGImage into the pixel buffer using CoreGraphics.
        CVPixelBufferLockBaseAddress(pixelBuffer, [])
        let ctx = CGContext(
            data:            CVPixelBufferGetBaseAddress(pixelBuffer),
            width:           w,
            height:          h,
            bitsPerComponent: 8,
            bytesPerRow:     CVPixelBufferGetBytesPerRow(pixelBuffer),
            space:           CGColorSpaceCreateDeviceRGB(),
            bitmapInfo:      CGBitmapInfo.byteOrder32Little.rawValue
                           | CGImageAlphaInfo.premultipliedFirst.rawValue
        )
        ctx?.draw(image, in: CGRect(x: 0, y: 0, width: w, height: h))
        CVPixelBufferUnlockBaseAddress(pixelBuffer, [])

        var fd: CMFormatDescription?
        CMVideoFormatDescriptionCreateForImageBuffer(allocator: kCFAllocatorDefault,
                                                    imageBuffer: pixelBuffer,
                                                    formatDescriptionOut: &fd)
        guard let formatDesc = fd else { return nil }

        var timing = CMSampleTimingInfo(duration: .invalid,
                                        presentationTimeStamp: pts,
                                        decodeTimeStamp: .invalid)
        var sb: CMSampleBuffer?
        CMSampleBufferCreateForImageBuffer(allocator: kCFAllocatorDefault,
                                           imageBuffer: pixelBuffer,
                                           dataReady: true,
                                           makeDataReadyCallback: nil,
                                           refcon: nil,
                                           formatDescription: formatDesc,
                                           sampleTiming: &timing,
                                           sampleBufferOut: &sb)
        return sb
    }

    // ── Frame loop ───────────────────────────────────────────────────────────────

    /// Feeds the simulator's virtual camera with frames from ``SimulatorFeed.gif``,
    /// falling back to a synthetic colour-cycling pattern when the GIF is unavailable.
    ///
    /// - Parameter startingAt: Frame index to begin from. Pass `1` when frame 0 was
    ///   already captured to seed the track before publish.
    private func runSimulatorFrameLoop(startingAt startIndex: Int = 0) async {
        if let gifFrames = Self.loadGIFFrames() {
            // ── GIF playback ─────────────────────────────────────────────────────
            var idx = startIndex % gifFrames.count
            var pts = CMClockGetTime(CMClockGetHostTimeClock())

            while !Task.isCancelled {
                let frame = gifFrames[idx]
                if let buf = Self.sampleBuffer(from: frame.image, pts: pts) {
                    try? await injectVideoFrame(buf)
                }
                idx  = (idx + 1) % gifFrames.count
                pts  = CMTimeAdd(pts, CMTimeMake(value: Int64(frame.durationNanos), timescale: 1_000_000_000))
                try? await Task.sleep(nanoseconds: frame.durationNanos)
            }
        } else {
            // ── Synthetic colour-cycle fallback ──────────────────────────────────
            var frameIndex = startIndex
            while !Task.isCancelled {
                if let buf = Self.makeSyntheticSampleBuffer(frameIndex: frameIndex) {
                    try? await injectVideoFrame(buf)
                }
                frameIndex += 1
                try? await Task.sleep(nanoseconds: 33_333_333) // ~30 fps
            }
        }
    }

    // ── Synthetic fallback generator ─────────────────────────────────────────────

    /// Returns a 640×480 BGRA ``CMSampleBuffer`` whose colour cycles slowly over time.
    /// Used only when ``SimulatorFeed.gif`` cannot be loaded from the bundle.
    private static func makeSyntheticSampleBuffer(frameIndex: Int) -> CMSampleBuffer? {
        let width = 640, height = 480
        let t = Double(frameIndex) / 30.0

        let r = UInt8(max(0, min(255, Int(sin(t * 0.3)         * 100 + 155))))
        let g = UInt8(max(0, min(255, Int(sin(t * 0.5 + 2.094) * 100 + 155))))
        let b = UInt8(max(0, min(255, Int(sin(t * 0.7 + 4.189) * 100 + 155))))

        var pixelBuffer: CVPixelBuffer?
        let attrs = [kCVPixelBufferIOSurfacePropertiesKey: [:] as CFDictionary] as CFDictionary
        guard CVPixelBufferCreate(kCFAllocatorDefault, width, height,
                                  kCVPixelFormatType_32BGRA, attrs,
                                  &pixelBuffer) == kCVReturnSuccess,
              let pb = pixelBuffer else { return nil }

        CVPixelBufferLockBaseAddress(pb, [])
        let bytesPerRow = CVPixelBufferGetBytesPerRow(pb)
        if let base = CVPixelBufferGetBaseAddress(pb) {
            let buf = base.bindMemory(to: UInt8.self, capacity: height * bytesPerRow)
            for row in 0 ..< height {
                for col in 0 ..< width {
                    let i = row * bytesPerRow + col * 4
                    buf[i] = b; buf[i+1] = g; buf[i+2] = r; buf[i+3] = 255
                }
            }
        }
        CVPixelBufferUnlockBaseAddress(pb, [])

        var formatDesc: CMFormatDescription?
        CMVideoFormatDescriptionCreateForImageBuffer(allocator: kCFAllocatorDefault,
                                                    imageBuffer: pb,
                                                    formatDescriptionOut: &formatDesc)
        guard let fd = formatDesc else { return nil }

        var timing = CMSampleTimingInfo(duration: CMTimeMake(value: 1, timescale: 30),
                                        presentationTimeStamp: CMClockGetTime(CMClockGetHostTimeClock()),
                                        decodeTimeStamp: .invalid)
        var sampleBuffer: CMSampleBuffer?
        CMSampleBufferCreateForImageBuffer(allocator: kCFAllocatorDefault,
                                           imageBuffer: pb, dataReady: true,
                                           makeDataReadyCallback: nil, refcon: nil,
                                           formatDescription: fd,
                                           sampleTiming: &timing,
                                           sampleBufferOut: &sampleBuffer)
        return sampleBuffer
    }
    #endif

    // MARK: - Token fetch

    internal static func tokenRequestURLs(from base: URL, identity: String) throws -> (request: URL, display: URL) {
        guard base.scheme == "https", let host = base.host, !host.contains("_"),
              base.user == nil, base.password == nil,
              base.fragment == nil, (1...65535).contains(base.port ?? 443) else { throw StreamError.invalidTokenURL }
        guard var components = URLComponents(url: base, resolvingAgainstBaseURL: true) else {
            throw StreamError.invalidTokenURL
        }
        var displayComponents = components
        displayComponents.query = nil
        guard let displayURL = displayComponents.url else { throw StreamError.invalidTokenURL }

        var items = components.queryItems ?? []
        items.removeAll { $0.name == "identity" }
        items.append(URLQueryItem(name: "identity", value: identity))
        components.queryItems = items
        guard let url = components.url else { throw StreamError.invalidTokenURL }
        return (url, displayURL)
    }

    private static func fetchToken(from base: URL, identity: String) async throws -> String {
        let (url, displayURL) = try tokenRequestURLs(from: base, identity: identity)
        let data: Data
        let response: URLResponse
        do {
            (data, response) = try await URLSession.shared.data(from: url)
        } catch let error as URLError {
            try Task.checkCancellation()
            let trustErrors: [URLError.Code] = [
                .secureConnectionFailed, .serverCertificateHasBadDate, .serverCertificateUntrusted,
                .serverCertificateHasUnknownRoot, .serverCertificateNotYetValid,
            ]
            let hint = trustErrors.contains(error.code) ? " Check that the issuer certificate is trusted." : ""
            throw StreamError.tokenFetchFailed(displayURL, detail: "Network error \(error.errorCode)." + hint)
        } catch {
            try Task.checkCancellation()
            throw StreamError.tokenFetchFailed(displayURL)
        }
        guard let http = response as? HTTPURLResponse else {
            throw StreamError.tokenFetchFailed(displayURL)
        }
        guard (200 ..< 300).contains(http.statusCode) else {
            throw StreamError.tokenFetchFailed(displayURL, detail: "HTTP \(http.statusCode).")
        }

        struct Envelope: Decodable { let token: String }
        if let e = try? JSONDecoder().decode(Envelope.self, from: data) { return e.token }
        if let plain = String(data: data, encoding: .utf8)?
            .trimmingCharacters(in: .whitespacesAndNewlines), !plain.isEmpty { return plain }
        throw StreamError.tokenFetchFailed(displayURL)
    }
}

extension LiveKitBackend {
    internal func sendByteStream(
        _ data: Data,
        topic: String,
        attributes: [String: String],
        mimeType: String?,
        name: String?
    ) async throws -> String {
        let connection = try activeByteStreamConnection()
        return try await LiveKitByteStreamWriter.sendBytes(
            data,
            options: makeByteStreamWireOptions(
                topic: topic,
                attributes: attributes,
                mimeType: mimeType,
                name: name,
                totalSize: data.count
            ),
            connection: connection,
            isConnectionActive: { [weak self] candidate in
                self?.isByteStreamConnectionActive(candidate) ?? false
            }
        )
    }
}

// MARK: - RoomDelegate

extension LiveKitBackend: RoomDelegate {

    public func room(
        _ room: Room,
        didUpdateConnectionState connectionState: LiveKit.ConnectionState,
        from oldState: LiveKit.ConnectionState
    ) {
        Task { @MainActor [weak self] in
            guard let self, self.room === room else { return }
            if oldState == .connected, connectionState != .connected {
                self.connectionGeneration &+= 1
            }
            if connectionState == .disconnected {
                do { try await self.tearDown(.disconnect) }
                catch { mediaLog.error("Camera cleanup after disconnect failed: \(error.localizedDescription, privacy: .public)") }
                guard self.room == nil else { return }
            }
            self.onConnectionStateChanged?(connectionState.toStreamKitState())
        }
    }

    public func room(
        _ room: Room,
        participant: RemoteParticipant?,
        didReceiveData data: Data,
        forTopic topic: String,
        encryptionType _: EncryptionType
    ) {
        Task { @MainActor [weak self] in
            guard let self, self.room === room else { return }
        // Intercept the reserved agent-status topic — never forward to onDataReceived.
        if topic == Self.agentStatusTopic {
            if let json = try? JSONSerialization.jsonObject(with: data) as? [String: Any],
               let status = json["status"] as? String, !status.isEmpty {
                onAgentStatus?(status)
            }
            return
        }
        // Isolation: only surface data from the hub/agent, never from peer
        // participants. nil hubIdentity keeps the legacy accept-from-anyone behaviour.
        if let hub = config.hubIdentity, participant?.identity != Participant.Identity(from: hub) {
            return
        }
        onDataReceived?(topic, data)
        }
    }

    public func room(
        _ room: Room,
        participant: RemoteParticipant,
        didPublishTrack publication: RemoteTrackPublication
    ) {
        // Audio isolation: subscribe only to the hub participant's tracks.
        Task { @MainActor [weak self] in
        guard let self, self.room === room, let hub = self.config.hubIdentity,
              participant.identity == Participant.Identity(from: hub) else { return }
        try? await publication.set(subscribed: true)
        }
    }

    // Diagnostic (DEBUG only): LiveKit's own view of our local mic/camera. These
    // reflect the SDK's model (explicit publish/mute), not OS interruptions, and
    // are gated so StreamKit adopters aren't spammed in release. See
    // MediaSessionDiagnostics for the AVAudioSession/AVCaptureSession truth.

    public func room(
        _ room: Room,
        participant: LocalParticipant,
        didPublishTrack publication: LocalTrackPublication
    ) {
        #if DEBUG
        mediaLog.info("livekit local didPublishTrack: source=\(String(describing: publication.source), privacy: .public) muted=\(publication.isMuted, privacy: .public)")
        #endif
    }

    public func room(
        _ room: Room,
        participant: LocalParticipant,
        didUnpublishTrack publication: LocalTrackPublication
    ) {
        #if DEBUG
        mediaLog.info("livekit local didUnpublishTrack: source=\(String(describing: publication.source), privacy: .public)")
        #endif
    }

    public func room(
        _ room: Room,
        participant: Participant,
        trackPublication: TrackPublication,
        didUpdateIsMuted isMuted: Bool
    ) {
        #if DEBUG
        guard participant is LocalParticipant else { return }
        mediaLog.info("livekit local didUpdateIsMuted: source=\(String(describing: trackPublication.source), privacy: .public) muted=\(isMuted, privacy: .public)")
        #endif
    }
}

extension LiveKit.ConnectionQuality {
    func toStreamKitQuality() -> NetworkQuality {
        switch self {
        case .excellent: return .excellent
        case .good: return .good
        case .poor: return .poor
        case .lost: return .lost
        case .unknown: return .unknown
        }
    }
}

// MARK: - Helpers

private extension LiveKit.ConnectionState {
    func toStreamKitState() -> ConnectionState {
        switch self {
        case .disconnected, .disconnecting: return .disconnected
        case .connecting:                   return .connecting
        case .connected:                    return .connected
        case .reconnecting:                 return .reconnecting
        }
    }
}

extension AudioCaptureOptions {
    convenience init(from config: AudioConfig) {
        // AUVoiceIO (Apple's hardware Voice-Processing I/O unit) is unavailable in the
        // simulator, so we silently promote voiceProcessing → softwareProcessing there.
        #if targetEnvironment(simulator)
        let mode: AudioConfig.MicrophoneMode =
            config.mode == .voiceProcessing ? .softwareProcessing : config.mode
        #else
        let mode = config.mode
        #endif

        switch mode {
        case .voiceProcessing:
            self.init(echoCancellation: true, autoGainControl: true, noiseSuppression: true,
                      echoCancellationMode: .platform, autoGainControlMode: .platform,
                      noiseSuppressionMode: .platform)
        case .softwareProcessing:
            self.init(echoCancellation: true,  autoGainControl: true,  noiseSuppression: true,
                      highpassFilter: config.highpassFilter, typingNoiseDetection: config.typingNoiseDetection,
                      echoCancellationMode: .software, autoGainControlMode: .software,
                      noiseSuppressionMode: .software, highpassFilterMode: .software)
        case .raw, .disabled:
            self.init(echoCancellation: false, autoGainControl: false, noiseSuppression: false,
                      highpassFilter: false, typingNoiseDetection: false)
        }
    }

    var recordingProcessingOptions: AudioProcessingOptions {
        AudioProcessingOptions(
            echoCancellation: echoCancellation, autoGainControl: autoGainControl,
            noiseSuppression: noiseSuppression, highpassFilter: highpassFilter,
            echoCancellationMode: echoCancellationMode, autoGainControlMode: autoGainControlMode,
            noiseSuppressionMode: noiseSuppressionMode, highpassFilterMode: highpassFilterMode
        )
    }
}

private extension CameraConfig {
    #if !os(visionOS)
    var avCapturePosition: AVCaptureDevice.Position {
        position == .front ? .front : .back
    }
    #endif
}
