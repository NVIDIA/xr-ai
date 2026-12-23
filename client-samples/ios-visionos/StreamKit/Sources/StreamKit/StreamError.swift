// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import Foundation

/// Errors thrown by ``StreamSession`` and its backends.
public enum StreamError: Error, LocalizedError, Sendable {

    /// Host string could not be turned into a valid URL.
    case invalidHost(String)
    /// The supplied LiveKit URL is not a WSS base URL.
    case invalidLiveKitURL

    /// The token endpoint is not an HTTPS URL.
    case invalidTokenURL

    /// An operation that requires an active connection was called while disconnected.
    case notConnected

    /// Pre-start cleanup or rollback could not verify that capture stopped.
    /// `startup` is nil when cleanup failed before capture was attempted.
    /// Capture may still be running. Retry `stopAudio()` before reporting idle.
    case microphoneCleanupFailed(startup: (any Error)?, cleanup: any Error)

    /// Neither a `token` nor a `tokenURL` was provided to the LiveKit backend.
    case missingToken

    /// Token-server request failed or returned an unparseable body.
    case tokenFetchFailed(URL, detail: String? = nil)

    /// `startCamera()` was called while not connected.
    case cameraRequiresConnection

    /// Publish-side bitrate or frame rate is invalid.
    case invalidCameraEncoding(String)

    /// *(visionOS)* `startCamera()` was called but no immersive space is open.
    ///
    /// Open your app's `ImmersiveSpace` scene **before** calling `startCamera()`.
    case immersiveSpaceRequired

    /// *(simulator)* `injectVideoFrame(_:)` was called before `startCamera()`.
    case cameraNotStarted

    /// A requested still image could not be captured or encoded.
    case imageCaptureUnavailable(String)

    /// The selected custom backend does not implement file transfer.
    case fileTransferUnsupported

    /// File-transfer metadata is invalid.
    case invalidFileMetadata(String)

    /// The local transport could not verify successful stream completion.
    case fileTransferIncomplete

    // MARK: - LocalizedError

    public var errorDescription: String? {
        switch self {
        case .invalidHost(let h):         return "'\(h)' is not a valid hostname."
        case .invalidLiveKitURL:          return "Enter a full wss:// LiveKit URL."
        case .invalidTokenURL:            return "Enter a full HTTPS token URL."
        case .notConnected:               return "Not connected. Call connect() first."
        case .microphoneCleanupFailed(_, let cleanup):
            return "Microphone cleanup failed; capture may still be running. \(cleanup.localizedDescription)"
        case .missingToken:               return "Enter a Token URL or paste a JWT."
        case .tokenFetchFailed(let url, let detail):
            return "Failed to fetch token from \(url)." + (detail.map { " \($0)" } ?? "")
        case .cameraRequiresConnection:   return "Connect before starting the camera."
        case .invalidCameraEncoding(let reason): return "Invalid camera encoding: \(reason)"
        case .immersiveSpaceRequired:
            return "Camera capture on visionOS requires an open ImmersiveSpace. " +
                   "Call openImmersiveSpace() in your app before startCamera()."
        case .cameraNotStarted:
            return "Call startCamera() before injecting frames."
        case .imageCaptureUnavailable(let detail):
            return detail
        case .fileTransferUnsupported:
            return "The selected streaming backend does not support file transfer."
        case .invalidFileMetadata(let reason):
            return "Invalid file metadata: \(reason)"
        case .fileTransferIncomplete:
            return "The file stream did not close successfully on the active connection."
        }
    }
}
