import AppKit
import SwiftUI

/// Render only our own views; this is not OS screen capture or GUI-click QA.
@main struct UpscalePresentationTests {
    @MainActor static func main() async throws {
        guard CommandLine.arguments.count == 2 else { throw NativeFailure(message: "OUTPUT_DIRECTORY required") }
        let root = URL(fileURLWithPath: CommandLine.arguments[1])
        guard !FileManager.default.fileExists(atPath: root.path) else { throw NativeFailure(message: "fresh output required") }
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
        _ = NSApplication.shared
        @discardableResult
        func render<V: View>(_ name: String, width: CGFloat, height: CGFloat, _ content: V) throws -> NSBitmapImageRep {
            let host = NSHostingView(rootView: content.padding(14).frame(width: width, height: height)
                .background(Color(nsColor: .windowBackgroundColor)).environment(\.colorScheme,.light))
            host.frame = NSRect(x: 0, y: 0, width: width, height: height)
            host.layoutSubtreeIfNeeded()
            guard let bitmap = host.bitmapImageRepForCachingDisplay(in: host.bounds) else { throw NativeFailure(message: "cannot render \(name)") }
            host.cacheDisplay(in: host.bounds, to: bitmap)
            guard let png = bitmap.representation(using: .png, properties: [:]) else { throw NativeFailure(message: "cannot encode \(name)") }
            try png.write(to: root.appendingPathComponent(name + ".png"))
            return bitmap
        }
        let studio = StudioState(directory: root.appendingPathComponent("state"))
        _ = studio.activateSeedVR2Upscaling(kind: "video")
        let source = StudioAsset(path: "metadata-only.mp4",name: "source.mp4",width: 512,height: 512,kind: "video",frames: 97,fps: 24)
        studio.draft.assets = [source]; studio.draft.initImageID = source.id
        studio.draft.width = 1024;studio.draft.height = 1024;studio.draft.frames = 97
        studio.draft.modelPaths["seedvr2-3b"] = "metadata-only"
        try render("video-header",width: 760,height: 100,
                   UpscaleWorkspaceHeader(kind: .constant("video"),locked: false))
        try render("image-header",width: 760,height: 100,
                   UpscaleWorkspaceHeader(kind: .constant("image"),locked: false))
        try render("image-model-picker",width: 270,height: 90,
                   UpscaleModelPicker(studio: studio,modelID: .constant("real-esrgan-x2plus"),kind: "image",locked: false))
        try render("video-model-picker",width: 270,height: 90,
                   UpscaleModelPicker(studio: studio,modelID: .constant("seedvr2-3b"),kind: "video",locked: false))
        try render("settings-speed",width: 270,height: 344,
                   SeedVR2UpscaleControls(studio: studio, locked: false))
        studio.applySeedVR2MemoryAdvice()
        try render("settings-memory",width: 270,height: 344,
                   SeedVR2UpscaleControls(studio: studio, locked: false))
        let region = CGRect(x: 0, y: 0, width: 332, height: 202)
        for fraction: CGFloat in [0.5, 0.25] {
            let bitmap = try render("comparison-\(fraction)", width: 360, height: 230,
                UpscaleComparisonSplit(imageRect: region, visibleRect: region, fraction: .constant(fraction)) {
                    Color(red: 0.95, green: 0.05, blue: 0.05)
                } restored: {
                    Color(red: 0.05, green: 0.05, blue: 0.95)
                }
            )
            func redDominates(_ x: Double) throws -> Bool {
                guard let color = bitmap.colorAt(x: Int(Double(bitmap.pixelsWide) * x), y: bitmap.pixelsHigh / 2)?
                    .usingColorSpace(.deviceRGB) else { throw NativeFailure(message: "cannot sample comparison") }
                return color.redComponent > color.blueComponent
            }
            let leading = try redDominates(0.15), middle = try redDominates(0.39), trailing = try redDominates(0.78)
            guard leading && middle == (fraction == 0.5) && !trailing else {
                throw NativeFailure(message: "comparison did not clip the original to the left of the moving divider")
            }
        }
        let available = studio.models
        let draft = studio.draft
        guard UpscaleModelChoice.preferred(for: "video", models: available, draft: draft, remembered: .realesrgan2) == .seedvr2,
              UpscaleModelChoice.preferred(for: "image", models: available, draft: draft, remembered: .realesrgan2) == .realesrgan2 else {
            throw NativeFailure(message: "workspace model preference was not filtered by media kind")
        }
        var request = NativeRequest(prompt: "",output: "metadata-only.mp4")
        request.model = "seedvr2-3b";request.operation = "video.upscale";request.width = 1024;request.height = 1024
        request.frames = 97;request.fps = 24
        for (phase,completed,total) in [("seedvr2_encode_progress",49,97),("seedvr2_dit",17,32),("seedvr2_decode_progress",30,97)] {
            let job = NativeJob(id: UUID(),createdAt: Date().addingTimeInterval(-160),request: request,state: "running",phase: phase,
                                completed: completed,total: total,elapsed: 160,phaseStartedElapsed: 100)
            try render(phase,width: 480,height: 170,SeedVR2RunProgressView(job: job,cancel: {}))
        }
        let cache = ImageThumbnailCache()
        let thumbnailSource = root.appendingPathComponent("thumbnail-input.png")
        try FileManager.default.copyItem(at: root.appendingPathComponent("comparison-0.5.png"), to: thumbnailSource)
        guard let first = await cache.thumbnail(path: thumbnailSource.path, maxPixel: 160),
              let repeated = await cache.thumbnail(path: thumbnailSource.path, maxPixel: 160),
              let smaller = await cache.thumbnail(path: thumbnailSource.path, maxPixel: 96),
              first === repeated, first.width == 160, smaller.width == 96 else {
            throw NativeFailure(message: "History image thumbnails did not reuse decoded sizes independently")
        }
        let changed = try Data(contentsOf: root.appendingPathComponent("video-header.png"))
        try changed.write(to: thumbnailSource, options: .atomic)
        guard let updated = await cache.thumbnail(path: thumbnailSource.path, maxPixel: 160),
              updated !== first, updated.height < first.height else {
            throw NativeFailure(message: "History thumbnails retained a replaced file")
        }

        func bitmapData(width: Int, height: Int) throws -> Data {
            guard let bitmap = NSBitmapImageRep(bitmapDataPlanes: nil, pixelsWide: width, pixelsHigh: height,
                bitsPerSample: 8, samplesPerPixel: 3, hasAlpha: false, isPlanar: false,
                colorSpaceName: .deviceRGB, bytesPerRow: 0, bitsPerPixel: 0), let pixels = bitmap.bitmapData else {
                throw NativeFailure(message: "Cannot create thumbnail fixture")
            }
            pixels.initialize(repeating: 127, count: bitmap.bytesPerRow * height)
            guard let bytes = bitmap.representation(using: .bmp, properties: [:]) else {
                throw NativeFailure(message: "Cannot encode thumbnail fixture")
            }
            return bytes
        }
        let preservedTimestamp = Date(timeIntervalSince1970: 1_700_000_000)
        let sameMetadataSource = root.appendingPathComponent("thumbnail-same-metadata.bmp")
        let landscape = try bitmapData(width: 32, height: 16)
        let portrait = try bitmapData(width: 16, height: 32)
        guard landscape.count == portrait.count else { throw NativeFailure(message: "Expected equal-sized BMP fixtures") }
        try landscape.write(to: sameMetadataSource, options: .atomic)
        try FileManager.default.setAttributes([.modificationDate: preservedTimestamp], ofItemAtPath: sameMetadataSource.path)
        let landscapeThumbnail = await cache.thumbnail(path: sameMetadataSource.path, maxPixel: 160)
        try portrait.write(to: sameMetadataSource, options: .atomic)
        try FileManager.default.setAttributes([.modificationDate: preservedTimestamp], ofItemAtPath: sameMetadataSource.path)
        let portraitThumbnail = await cache.thumbnail(path: sameMetadataSource.path, maxPixel: 160)
        guard landscapeThumbnail?.width == 32, portraitThumbnail?.width == 16, portraitThumbnail?.height == 32 else {
            throw NativeFailure(message: "History thumbnail was stale after replacing a file with the same timestamp and size")
        }
        print("PASS offscreen render: model headers, comparison, stage progress and image thumbnail cache reuse and invalidation")
    }
}
