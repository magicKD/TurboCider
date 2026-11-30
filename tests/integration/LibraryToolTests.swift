import Foundation
import Darwin
import os

@main struct LibraryToolTests {
    static func main() async throws {
        let root = FileManager.default.temporaryDirectory.appendingPathComponent("tc-library-tool-test-\(UUID())")
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: root) }
        let executable = Bundle.main.executableURL!.deletingLastPathComponent().appendingPathComponent("turbocider-library")
        let raw = try await LibraryTool.run(["list", "--root", root.path], executable: executable)
        let index = try LibraryTool.decode(LibraryIndex.self, from: raw)
        guard index.installations.isEmpty else { throw NativeFailure(message: "UI helper did not use requested root") }
        let folder = root.appendingPathComponent("external"); try FileManager.default.createDirectory(at: folder, withIntermediateDirectories: true)
        let registered = try await LibraryTool.run(["register", "fixture", folder.path, "--root", root.path], executable: executable)
        let item = try LibraryTool.decode(LibraryInstallation.self, from: registered)
        guard item.path == folder.resolvingSymlinksInPath().path else { throw NativeFailure(message: "UI helper registration path mismatch") }
        _ = try await LibraryTool.run(["remove", item.id, "--root", root.path], executable: executable)
        let adapter = folder.appendingPathComponent("style.safetensors")
        try Data(repeating: 0, count: 16).write(to: adapter)
        let config = root.appendingPathComponent("models.json")
        let payload: [String: Any] = ["schemaVersion": 1, "modelPaths": ["z-image-turbo": folder.path],
                                     "loras": [["modelID": "z-image-turbo", "path": adapter.path]]]
        try JSONSerialization.data(withJSONObject: payload).write(to: config)
        _ = try await LibraryTool.run(["import", config.path, "--root", root.path], executable: executable)
        let imported = try LibraryTool.decode(LibraryIndex.self, from: await LibraryTool.run(["list", "--root", root.path], executable: executable))
        guard imported.installations.count == 1, imported.loras?.first?.modelID == "z-image-turbo" else {
            throw NativeFailure(message: "Model and LoRA configuration import lost associations")
        }
        let failureHelper = root.appendingPathComponent("failure-helper")
        let failureEvents = root.appendingPathComponent("failure-events")
        let expectedError = "Local fixture could not read the model file."
        let progressLine = #"{"phase":"resolving","file":"","completedFiles":0,"totalFiles":1,"completedBytes":0,"totalBytes":1}"# + "\n"
        let failureLine = #"{"error":"\#(expectedError)"}"#
        try Data((String(repeating: progressLine, count: 6000) + failureLine + "\n").utf8).write(to: failureEvents)
        try "#!/bin/sh\n/bin/sleep 0.05\n/bin/cat \"$1\" >&2\nexit 1\n".write(to: failureHelper, atomically: true, encoding: .utf8)
        try FileManager.default.setAttributes([.posixPermissions: 0o700], ofItemAtPath: failureHelper.path)
        let progressCount = OSAllocatedUnfairLock(initialState: 0)
        do {
            _ = try await LibraryTool.run([failureEvents.path], executable: failureHelper) { _ in
                progressCount.withLock { $0 += 1 }
            }
            throw NativeFailure(message: "Failure helper succeeded")
        } catch let error as NativeFailure where error.message == expectedError {}
        guard progressCount.withLock({ $0 }) == 6000 else { throw NativeFailure(message: "Helper lost final progress events") }
        try Data(failureLine.utf8).write(to: failureEvents)
        do {
            _ = try await LibraryTool.run([failureEvents.path], executable: failureHelper)
            throw NativeFailure(message: "Unterminated failure helper succeeded")
        } catch let error as NativeFailure where error.message == expectedError {}

        let settings = root.appendingPathComponent("settings.json")
        let oldRoot = root.appendingPathComponent("former-library")
        try Data().write(to: oldRoot)
        try JSONEncoder().encode(LibrarySettings(modelRoot: oldRoot.path)).write(to: settings)
        let previousSettings = getenv("TURBOCIDER_LIBRARY_SETTINGS").map { String(cString: $0) }
        let previousRoot = getenv("TURBOCIDER_MODEL_LIBRARY").map { String(cString: $0) }
        setenv("TURBOCIDER_LIBRARY_SETTINGS", settings.path, 1)
        setenv("TURBOCIDER_MODEL_LIBRARY", "", 1)
        defer {
            if let previousSettings { setenv("TURBOCIDER_LIBRARY_SETTINGS", previousSettings, 1) } else { unsetenv("TURBOCIDER_LIBRARY_SETTINGS") }
            if let previousRoot { setenv("TURBOCIDER_MODEL_LIBRARY", previousRoot, 1) } else { unsetenv("TURBOCIDER_MODEL_LIBRARY") }
        }
        let newRoot = root.appendingPathComponent("replacement-library").resolvingSymlinksInPath()
        let configured = try await LibraryTool.run(["configure", newRoot.path], executable: executable)
        let location = try LibraryTool.decode([String: String].self, from: configured)
        guard location["root"] == newRoot.path, LibraryStore.defaultRoot.path == newRoot.path else {
            throw NativeFailure(message: "Could not recover a library with an unavailable previous root")
        }
        let readOnlyRoot = root.appendingPathComponent("read-only-library")
        try FileManager.default.createDirectory(at: readOnlyRoot, withIntermediateDirectories: false,
                                                attributes: [.posixPermissions: 0o500])
        do {
            _ = try await LibraryTool.run(["configure", readOnlyRoot.path], executable: executable)
            throw NativeFailure(message: "Configured a read-only library that cannot register models")
        } catch let error as NativeFailure where error.message.contains("可写目录") {}
        guard LibraryStore.defaultRoot.path == newRoot.path else {
            throw NativeFailure(message: "Rejected configuration replaced the previous writable library")
        }

        let stub = root.appendingPathComponent("slow-helper")
        try "#!/bin/sh\nexec /bin/sleep 30\n".write(to: stub, atomically: true, encoding: .utf8)
        try FileManager.default.setAttributes([.posixPermissions: 0o700], ofItemAtPath: stub.path)
        let start = ContinuousClock.now
        guard ["download", "download-tiny", "download-vae"].allSatisfy({ LibraryTool.metadataDeadline(for: [$0]) == nil }),
              LibraryTool.metadataDeadline(for: ["import", config.path, "--validate-installations"]) == nil,
              LibraryTool.metadataDeadline(for: ["import", config.path]) == .seconds(20),
              LibraryTool.metadataDeadline(for: ["inspect"]) == .seconds(20),
              LibraryTool.metadataDeadline(for: ["plan"]) == .seconds(180) else {
            throw NativeFailure(message: "Model transfers or validated import inherited the metadata deadline, or metadata lost its deadline")
        }
        let work = Task { try await LibraryTool.run(["download-vae"], executable: stub) }
        try await Task.sleep(for: .milliseconds(150)); work.cancel()
        do { _ = try await work.value; throw NativeFailure(message: "Cancelled UI helper completed") } catch is CancellationError {}
        guard start.duration(to: .now) < .seconds(7) else { throw NativeFailure(message: "UI helper cancellation exceeded deadline") }
        print("PASS: App helper progress and error drain, typed registration, recovery from unavailable root, transfer deadline and cancellation")
    }
}
