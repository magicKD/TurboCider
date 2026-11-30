import SwiftUI
import AVKit

func firstVideoPictureTime(in range: CMTimeRange, segments: [AVAssetTrackSegment]) -> CMTime {
    // An initial empty edit carries no picture, even when it starts the track.
    let picture = segments.first { !$0.isEmpty }?.timeMapping.target.start ?? range.start
    return picture.isNumeric ? CMTimeMaximum(range.start, picture) : range.start
}

/// Only decoded stills are cached. History grids never retain video players or
/// full-resolution frames, and replacing a file at the same path invalidates it.
actor VideoThumbnailCache {
    static let shared = VideoThumbnailCache()
    private let images = NSCache<NSString, CGImage>()

    init() {
        images.countLimit = 96
        images.totalCostLimit = 32 * 1024 * 1024
    }

    func thumbnail(path: String, maxPixel: Int = 320) async throws -> CGImage {
        try Task.checkCancellation()
        let url = URL(fileURLWithPath: path).resolvingSymlinksInPath().standardizedFileURL
        let values = try url.resourceValues(forKeys: [.fileResourceIdentifierKey, .contentModificationDateKey, .fileSizeKey])
        let identity = values.fileResourceIdentifier.map { String(describing: $0) } ?? ""
        let limit = min(2400, max(1, maxPixel))
        let key = "\(url.path)#\(identity)#\(values.contentModificationDate?.timeIntervalSince1970 ?? 0)#\(values.fileSize ?? 0)#\(limit)" as NSString
        if let image = images.object(forKey: key) { return image }
        let asset = AVURLAsset(url: url)
        let generator = AVAssetImageGenerator(asset: asset)
        generator.appliesPreferredTrackTransform = true
        generator.maximumSize = CGSize(width: limit, height: limit)
        let image = try await withTaskCancellationHandler {
            do { return try await generator.image(at: .zero).image }
            catch {
                try Task.checkCancellation()
                guard let track = try await asset.loadTracks(withMediaType: .video).first else { throw error }
                let (range, segments) = try await track.load(.timeRange, .segments)
                let start = firstVideoPictureTime(in: range, segments: segments)
                try Task.checkCancellation()
                guard start.isNumeric, start != .zero else { throw error }
                return try await generator.image(at: start).image
            }
        } onCancel: {
            generator.cancelAllCGImageGeneration()
        }
        try Task.checkCancellation()
        images.setObject(image, forKey: key, cost: image.bytesPerRow * image.height)
        return image
    }
}

struct VideoThumbnail: View {
    let path: String
    var maxPixel = 320
    var showsBadge = true
    var play: (() -> Void)?
    @State private var image: NSImage?
    @State private var failed = false
    @State private var reload = 0

    var body: some View {
        Group {
            if let image {
                if let play {
                    Button(action: play) {
                        Image(nsImage: image).resizable().scaledToFit()
                            .overlay {
                                Image(systemName: "play.circle.fill").font(.system(size: 54))
                                    .foregroundStyle(.white).shadow(radius: 6)
                            }.contentShape(Rectangle())
                    }.buttonStyle(.plain).accessibilityLabel("播放视频").accessibilityIdentifier("playVideo")
                } else {
                    Image(nsImage: image).resizable().scaledToFit()
                }
            } else if failed {
                VideoPreviewFailure(retry: play == nil ? nil : { reload += 1 })
            } else { ProgressView().controlSize(.small) }
        }.frame(maxWidth: .infinity, maxHeight: .infinity)
            .background(Color.primary.opacity(0.06))
            .overlay(alignment: .bottomTrailing) {
                if showsBadge && image != nil {
                    Image(systemName: "play.fill").font(.system(size: 10)).foregroundStyle(.white)
                        .padding(5).background(.black.opacity(0.55), in: Circle()).padding(4)
                }
            }
            .task(id: "\(path)#\(maxPixel)#\(reload)") {
                image = nil; failed = false
                do {
                    let decoded = try await VideoThumbnailCache.shared.thumbnail(path: path, maxPixel: maxPixel)
                    guard !Task.isCancelled else { return }
                    image = NSImage(cgImage: decoded, size: .zero)
                } catch {
                    guard !Task.isCancelled else { return }
                    failed = true
                }
            }
    }
}

private struct VideoPreviewFailure: View {
    var retry: (() -> Void)?
    var body: some View {
        VStack(spacing: 8) {
            Label("无法读取视频", systemImage: "film").font(.caption).foregroundStyle(.secondary)
            if let retry { Button("重新读取视频", action: retry).accessibilityIdentifier("retryVideoPreview") }
        }.frame(maxWidth: .infinity, maxHeight: .infinity)
    }
}

/// Show the actual first frame immediately; create a player only on play.
struct VideoOutputPreview: View {
    let path: String
    @State private var playing = false
    @State private var playbackFailed = false

    var body: some View {
        Group {
            if playing {
                SafeVideoPreview(path: path, autoplay: true) {
                    playing = false
                    playbackFailed = true
                }
            } else if playbackFailed {
                VideoPreviewFailure { playbackFailed = false }
            } else {
                VideoThumbnail(path: path, maxPixel: 1600, showsBadge: false) { playing = true }
            }
        }.onChange(of: path) { _, _ in
            playing = false
            playbackFailed = false
        }
    }
}

/// A concrete AVPlayerView reference also ensures AVKit is directly linked.
/// The old VideoPlayer-only App linked _AVKit_SwiftUI but not AVKit and aborted
/// resolving VideoPlayerView's AVPlayerView superclass on macOS 26.6.2.
/// Keep one item per preview, and release the decoder when it leaves the view.
struct SafeVideoPreview: NSViewRepresentable {
    let path: String
    var autoplay = false
    var onFailure: (() -> Void)?

    @MainActor final class Coordinator {
        weak var item: AVPlayerItem?
        var statusObservation: NSKeyValueObservation?
        var onFailure: (() -> Void)?
    }

    func makeCoordinator() -> Coordinator { Coordinator() }
    func makeNSView(context: Context) -> AVPlayerView {
        let view = AVPlayerView()
        view.controlsStyle = .floating
        updateNSView(view, context: context)
        return view
    }
    func updateNSView(_ view: AVPlayerView, context: Context) {
        Self.setPath(path, on: view, autoplay: autoplay)
        let coordinator = context.coordinator
        coordinator.onFailure = onFailure
        guard onFailure != nil, let item = view.player?.currentItem, coordinator.item !== item else { return }
        coordinator.item = item
        coordinator.statusObservation = item.observe(\.status, options: [.initial, .new]) { [weak coordinator, weak view] observed, _ in
            guard observed.status == .failed else { return }
            Task { @MainActor [weak coordinator, weak view, weak observed] in
                guard let coordinator, coordinator.statusObservation != nil, let observed,
                      view?.player?.currentItem === observed, coordinator.item === observed else { return }
                coordinator.statusObservation = nil
                coordinator.onFailure?()
            }
        }
    }
    static func setPath(_ path: String, on view: AVPlayerView, autoplay: Bool = false) {
        let url = URL(fileURLWithPath: path)
        if (view.player?.currentItem?.asset as? AVURLAsset)?.url == url { return }
        releasePlayer(on: view)
        view.player = AVPlayer(url: url)
        if autoplay { view.player?.play() }
    }
    static func releasePlayer(on view: AVPlayerView) {
        view.player?.pause()
        view.player?.replaceCurrentItem(with: nil)
        view.player = nil
    }
    static func dismantleNSView(_ view: AVPlayerView, coordinator: Coordinator) {
        coordinator.statusObservation = nil
        releasePlayer(on: view)
    }
}
