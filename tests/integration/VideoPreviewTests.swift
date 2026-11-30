import AppKit
import SwiftUI
import AVKit

/// Run with a real MP4, without loading any model or MLX library.
@main struct VideoPreviewTests {
    @MainActor static func main() {
        guard CommandLine.arguments.count >= 2 else {
            print("video-preview-tests VIDEO.mp4 [UPSCALED.mp4]"); exit(1)
        }
        let path = CommandLine.arguments[1]
        let app = NSApplication.shared
        app.setActivationPolicy(.accessory)
        let window = NSWindow(contentRect: NSRect(x: 0, y: 0, width: 704, height: 448),
                              styleMask: [.titled, .closable], backing: .buffered, defer: false)
        window.isReleasedWhenClosed = false
        window.contentView = NSHostingView(rootView: SafeVideoPreview(path: path))
        window.orderFrontRegardless()
        Task { @MainActor in
            do {
                let thumbnails = VideoThumbnailCache()
                let first = try await thumbnails.thumbnail(path: path, maxPixel: 120)
                precondition(first.width > 0 && first.height > 0 && max(first.width, first.height) <= 120,
                             "Video thumbnail ignored the requested pixel bound")
                let cached = try await thumbnails.thumbnail(path: path, maxPixel: 120)
                precondition(first === cached, "Repeated history previews did not reuse their thumbnail")
                let larger = try await thumbnails.thumbnail(path: path, maxPixel: 320)
                precondition(max(larger.width, larger.height) <= 320, "Large thumbnail exceeded its bound")
                let root = FileManager.default.temporaryDirectory.appendingPathComponent("tc-video-preview-\(UUID())")
                try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
                defer { try? FileManager.default.removeItem(at: root) }
                let delayed = root.appendingPathComponent("leading-empty-edit.mov")
                try await writeDelayedFixture(source: path, output: delayed)
                let delayedClip = try await thumbnails.thumbnail(path: delayed.path, maxPixel: 120)
                precondition(delayedClip.width > 0 && delayedClip.height > 0 &&
                             max(delayedClip.width, delayedClip.height) <= 120,
                             "A playable clip with an initial empty edit could not supply its first picture")
                let replaced = root.appendingPathComponent("replaced.mp4")
                try FileManager.default.copyItem(at: URL(fileURLWithPath: path), to: replaced)
                let timestamp = Date(timeIntervalSince1970: 1_700_000_000)
                let attributes: [FileAttributeKey: Any] = [.modificationDate: timestamp]
                try FileManager.default.setAttributes(attributes, ofItemAtPath: replaced.path)
                let metadataKeys: Set<URLResourceKey> = [.fileSizeKey, .contentModificationDateKey, .fileResourceIdentifierKey]
                let originalMetadata = try replaced.resourceValues(forKeys: metadataKeys)
                guard let fileSize = originalMetadata.fileSize, fileSize > 0 else { fatalError("Fixture video is empty") }
                _ = try await thumbnails.thumbnail(path: replaced.path, maxPixel: 120)
                let invalid = root.appendingPathComponent("invalid.mp4")
                try Data().write(to: invalid)
                let invalidFile = try FileHandle(forWritingTo: invalid)
                try invalidFile.truncate(atOffset: UInt64(fileSize))
                try invalidFile.close()
                try FileManager.default.setAttributes(attributes, ofItemAtPath: invalid.path)
                precondition(rename(invalid.path, replaced.path) == 0, "Could not atomically replace the fixture")
                let newMetadata = try URL(fileURLWithPath: replaced.path).resourceValues(forKeys: metadataKeys)
                let originalIdentity = String(describing: originalMetadata.fileResourceIdentifier)
                let newIdentity = String(describing: newMetadata.fileResourceIdentifier)
                precondition(originalMetadata.fileSize == newMetadata.fileSize &&
                             originalMetadata.contentModificationDate == newMetadata.contentModificationDate &&
                             originalIdentity != newIdentity, "Fixture must keep the old cache key fields")
                do {
                    _ = try await thumbnails.thumbnail(path: replaced.path, maxPixel: 120)
                    fatalError("Replacing the file at the same size and date reused the old thumbnail")
                } catch { /* An unreadable replacement must fail, not show stale media. */ }
                try FileManager.default.removeItem(at: replaced)
                try FileManager.default.copyItem(at: URL(fileURLWithPath: path), to: replaced)
                _ = try await thumbnails.thumbnail(path: replaced.path, maxPixel: 120)
                let cancelled = Task {
                    withUnsafeCurrentTask { $0?.cancel() }
                    return try await thumbnails.thumbnail(path: path, maxPixel: 120)
                }
                do {
                    _ = try await cancelled.value
                    fatalError("A cancelled thumbnail request returned cached media")
                } catch is CancellationError { }
                try await Task.sleep(for: .seconds(2))
                let asset = AVURLAsset(url: URL(fileURLWithPath: path))
                let tracks = try await asset.loadTracks(withMediaType: .video)
                guard !tracks.isEmpty else { fatalError("No video track") }
                let generator = AVAssetImageGenerator(asset: asset)
                _ = try await generator.image(at: .zero)
                do {
                    @MainActor func playerView(_ view: NSView) -> AVPlayerView? {
                        if let player = view as? AVPlayerView { return player }
                        return view.subviews.lazy.compactMap { playerView($0) }.first
                    }
                    guard let view = window.contentView.flatMap(playerView), let player = view.player else {
                        fatalError("SwiftUI did not mount the AppKit video player")
                    }
                    SafeVideoPreview.setPath(path, on: view)
                    precondition(view.player === player, "A refresh recreated the player")
                    player.play()
                    try await Task.sleep(for: .seconds(1))
                    precondition(player.currentTime().seconds > 0, "Playback did not advance")
                    SafeVideoPreview.releasePlayer(on: view)
                    precondition(view.player == nil && player.currentItem == nil, "Preview retained its media")
                    SafeVideoPreview.setPath(path, on: view)
                    precondition(view.player !== player, "Preview failed to reload")
                }
                try Data("invalid playback fixture".utf8).write(to: invalid)
                var playbackFailures = 0
                window.contentView = NSHostingView(rootView: SafeVideoPreview(path: invalid.path, autoplay: true) {
                    playbackFailures += 1
                })
                let failureDeadline = ContinuousClock.now + .seconds(4)
                while playbackFailures == 0 && ContinuousClock.now < failureDeadline {
                    try await Task.sleep(for: .milliseconds(20))
                }
                try await Task.sleep(for: .milliseconds(50))
                precondition(playbackFailures == 1, "The failed native player did not report its error once")
                window.contentView = NSView()
                window.close()
                print("PASS video preview: bounded/cached thumbnails, file replacement, corrupt-file recovery, cancellation, mount, playback, stable updates, release and reload; no inference runtime")
                try export(source: URL(fileURLWithPath: path), in: root)
                await finishPendingExports()
                if CommandLine.arguments.count >= 3 {
                    try await compare(source: path, output: CommandLine.arguments[2])
                }
                exit(0)
            } catch { print("FAIL \(error)"); exit(1) }
        }
        app.run()
    }

    private static func writeDelayedFixture(source: String, output: URL) async throws {
        let asset = AVURLAsset(url: URL(fileURLWithPath: source))
        let composition = AVMutableComposition()
        guard let sourceTrack = try await asset.loadTracks(withMediaType: .video).first,
              let targetTrack = composition.addMutableTrack(withMediaType: .video, preferredTrackID: kCMPersistentTrackID_Invalid),
              let exporter = AVAssetExportSession(asset: composition, presetName: AVAssetExportPresetPassthrough) else {
            fatalError("Cannot construct the leading edit fixture")
        }
        let range = try await sourceTrack.load(.timeRange)
        try targetTrack.insertTimeRange(range, of: sourceTrack, at: CMTime(value: 4, timescale: 1))
        try await exporter.export(to: output, as: .mov)
        let result = AVURLAsset(url: output)
        guard let resultTrack = try await result.loadTracks(withMediaType: .video).first else {
            fatalError("The exported leading edit fixture has no video track")
        }
        let segments = try await resultTrack.load(.segments)
        precondition(segments.first?.isEmpty == true && segments.contains { !$0.isEmpty },
                     "The fixture did not contain an initial empty edit followed by media")
    }

    private static func export(source: URL, in root: URL) throws {
        let fileManager = FileManager.default
        let alias = root.appendingPathComponent("linked.mp4")
        let destination = root.appendingPathComponent("exported.mp4")
        try fileManager.createSymbolicLink(at: alias, withDestinationURL: source)
        try MediaResultExport.copy(from: alias, to: destination)
        precondition(fileManager.contentsEqual(atPath: source.path, andPath: destination.path),
                     "Export did not copy the source bytes")
        let exported = try destination.resourceValues(forKeys: [.isSymbolicLinkKey])
        precondition(exported.isSymbolicLink == false, "Export copied a link instead of media")
        do {
            try MediaResultExport.copy(from: root.appendingPathComponent("missing.mp4"), to: destination)
            fatalError("Export succeeded without its source")
        } catch {
            precondition(fileManager.contentsEqual(atPath: source.path, andPath: destination.path),
                         "Failed export changed the previous result")
        }
        try Data("Old export".utf8).write(to: destination)
        try MediaResultExport.copy(from: source, to: destination)
        precondition(fileManager.contentsEqual(atPath: source.path, andPath: destination.path),
                     "Confirmed export did not replace the old contents")
        let directory = root.appendingPathComponent("occupied.mp4", isDirectory: true)
        try fileManager.createDirectory(at: directory, withIntermediateDirectories: false)
        let marker = directory.appendingPathComponent("keep")
        try Data().write(to: marker)
        do {
            try MediaResultExport.copy(from: source, to: directory)
            fatalError("Export replaced a directory")
        } catch {
            precondition(fileManager.fileExists(atPath: marker.path), "Failed publication changed the destination")
            let contents = try fileManager.contentsOfDirectory(atPath: root.path)
            precondition(!contents.contains { $0.hasPrefix(".tc-export-") }, "Failed export left a staging directory")
        }
        print("PASS media export: private content copy, confirmed overwrite, failure preservation and staging cleanup")
    }

    @MainActor private static func finishPendingExports() async {
        let exports = MediaResultExports()
        precondition(exports.finishForTermination() == nil, "An idle exporter deferred termination")
        var first: CheckedContinuation<Bool, Never>?
        var second: CheckedContinuation<Bool, Never>?
        exports.start { await withCheckedContinuation { first = $0 } }
        exports.start { await withCheckedContinuation { second = $0 } }
        guard let completion = exports.finishForTermination() else {
            fatalError("Termination ignored exports queued in the same event turn")
        }
        precondition(exports.isFinishing, "The exporter did not mark deferred termination")
        var thirdStarted = false
        exports.start { thirdStarted = true; return true }
        var outcome: Bool?
        let observer = Task { outcome = await completion.value }
        let deadline = ContinuousClock.now.advanced(by: .seconds(2))
        while (first == nil || second == nil) && ContinuousClock.now < deadline { await Task.yield() }
        guard let first, let second else { fatalError("Queued exports did not start") }
        first.resume(returning: true)
        await Task.yield()
        precondition(outcome == nil && !thirdStarted, "Quit did not wait for all pending exports")
        second.resume(returning: false)
        await observer.value
        precondition(outcome == false && !exports.isFinishing && exports.finishForTermination() == nil,
                     "A failed export quit the app or kept it from accepting a retry")
        exports.start { true }
        let retry = await exports.finishForTermination()?.value
        precondition(retry == true && !exports.isFinishing, "A successful retry did not allow termination")
        print("PASS export termination: tracks concurrent saves, rejects new work while quitting, keeps the app open after failure and allows retry")
    }

    @MainActor private static func compare(source: String, output: String) async throws {
        let playback = VideoComparisonPlayback()
        defer { playback.unload() }
        await playback.load(originalPath: source, resultPath: output)
        precondition(playback.size != nil && playback.duration > 0.35, "Comparison could not load the fixture pair")
        precondition(playback.original.isMuted && !playback.result.isMuted, "Both soundtracks could play together")
        playback.toggleAudio()
        precondition(playback.original.isMuted && playback.result.isMuted, "Mute did not affect both sides")

        let initialLeft = playback.original.currentTime().seconds
        let initialRight = playback.result.currentTime().seconds
        func times() -> (left: Double, right: Double) {
            (playback.original.currentTime().seconds - initialLeft,
             playback.result.currentTime().seconds - initialRight)
        }
        func aligned(at expected: Double) -> Bool {
            let (left, right) = times()
            return abs(left - expected) < 0.012 && abs(right - expected) < 0.012
        }
        func waitFor(_ description: String, until condition: () -> Bool) async throws {
            let deadline = ContinuousClock.now + .seconds(4)
            while !condition() {
                precondition(ContinuousClock.now < deadline, description)
                try await Task.sleep(for: .milliseconds(15))
            }
        }

        playback.togglePlayback()
        try await waitFor("The players did not start from the same anchor") {
            let (left, right) = times()
            return min(left, right) > 0.09 && abs(left - right) < 0.012
        }
        playback.togglePlayback()
        let paused = playback.position
        try await waitFor("The players did not pause on the same time") { aligned(at: paused) }
        try await Task.sleep(for: .milliseconds(100))
        precondition(!playback.playing && aligned(at: paused), "One side continued playing while paused")

        playback.togglePlayback()
        playback.setScrubbing(true)
        playback.seek(to: playback.duration * 0.4)
        try await waitFor("The two frames did not follow a drag in progress") { aligned(at: playback.duration * 0.4) }
        playback.seek(to: playback.duration * 0.2)
        playback.seek(to: playback.duration * 0.6)
        let target = playback.duration * 0.6
        try await waitFor("A superseded seek won the scrub queue") { aligned(at: target) }
        precondition(playback.original.rate == 0 && playback.result.rate == 0, "A decoder ran ahead during scrubbing")
        playback.setScrubbing(false)
        try await waitFor("Playback did not resume together after scrubbing") {
            let (left, right) = times()
            return min(left, right) > target + 0.05 && abs(left - right) < 0.012
        }
        try await waitFor("Both sides did not stop at their shared end") {
            !playback.playing && playback.position >= playback.duration && aligned(at: playback.duration)
        }
        playback.togglePlayback()
        try await waitFor("Play did not restart both players from the beginning") {
            let (left, right) = times()
            return min(left, right) > 0.05 && max(left, right) < target && abs(left - right) < 0.012
        }
        playback.unload()
        precondition(playback.original.currentItem == nil && playback.result.currentItem == nil, "Comparison retained a decoder")
        await playback.load(originalPath: source + ".missing", resultPath: output)
        precondition(playback.failure == .original, "A missing history source prevented output-only playback")
        print("PASS video comparison: same-clock play and pause, coalesced accurate scrubbing, synchronized resume and replay, audio and decoder cleanup")
    }
}
