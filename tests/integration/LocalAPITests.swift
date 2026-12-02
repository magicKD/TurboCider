import Foundation

// Pause only after receiving a real owned service response. The service can
// therefore terminate/restart while an old App continuation remains pending.
@MainActor private final class PausedAPITransport {
    @MainActor final class Reply {
        var started = false
        private var released = false
        private var continuation: CheckedContinuation<Void, Never>?
        let fail: Bool
        let markStale: Bool
        let result: [String: Any]?
        init(fail: Bool, markStale: Bool, result: [String: Any]?) {
            self.fail = fail; self.markStale = markStale; self.result = result
        }
        func wait() async {
            started = true
            if released { return }
            await withCheckedContinuation { continuation = $0 }
        }
        func release() {
            released = true
            let pending = continuation; continuation = nil; pending?.resume()
        }
    }
    private let executable: URL
    private let socket: String
    private var pending: [Reply] = []
    private var replies: [Reply] = []
    private(set) var requests: [[String: Any]] = []
    init(executable: URL, socket: String) { self.executable = executable; self.socket = socket }
    func pause(fail: Bool = false, markStale: Bool = false, result: [String: Any]? = nil) -> Reply {
        let reply = Reply(fail: fail, markStale: markStale, result: result)
        pending.append(reply); replies.append(reply); return reply
    }
    func releaseAll() { for reply in replies { reply.release() } }
    func send(_ request: [String: Any]) async throws -> [String: Any] {
        requests.append(request)
        let reply = pending.isEmpty ? nil : pending.removeFirst()
        let payload = try JSONSerialization.data(withJSONObject: request)
        let data = try await LibraryTool.run(["rpc", socket, "{request}"], payload: payload, executable: executable)
        guard var raw = try JSONSerialization.jsonObject(with: data) as? [String: Any], raw["ok"] as? Bool == true else {
            throw NativeFailure(message: "Paused API transport received an invalid real response")
        }
        if let reply {
            await reply.wait()
            if reply.fail { throw NativeFailure(message: "old RPC failure") }
            if let result = reply.result { raw["result"] = result }
            if reply.markStale {
                var result = raw["result"] as? [String: Any] ?? [:]
                result["active_job"] = "old-job"; result["session_model"] = "old-model"; result["history_count"] = 7
                raw["result"] = result
            }
        }
        return raw
    }
}

@main struct LocalAPITests {
    @MainActor static func main() async throws {
        let root = FileManager.default.temporaryDirectory.appendingPathComponent("tc-api-test-\(UUID())")
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: root) }
        let socket = "/private/tmp/tc-api-\(UUID().uuidString.prefix(8)).sock"
        defer { try? FileManager.default.removeItem(atPath: socket + ".lock") }
        let executable = Bundle.main.executableURL!.deletingLastPathComponent().appendingPathComponent("turbocider")
        let store = NativeJobStore(directory: root.appendingPathComponent("studio"))
        let transport = PausedAPITransport(executable: executable, socket: socket)
        defer { transport.releaseAll() }
        let api = LocalAPIController(directory: root, executable: executable, socketPath: socket,
                                     rpcTransport: { try await transport.send($0) }, httpPort: 0)
        defer { api.terminateNow() }
        func check(_ ok: Bool, _ text: String) throws { if !ok { throw NativeFailure(message: text) } }
        let turbo = root.appendingPathComponent("turbo-plan")
        for relative in ["diffusion_models/qwen_image_2.1_turbo_int8_convrot.safetensors",
                         "text_encoders/qwen3vl_8b_int8_convrot.safetensors",
                         "vae/qwen_image_2.1_vae_bf16.safetensors", "processor/tokenizer.json"] {
            let file = turbo.appendingPathComponent(relative)
            try FileManager.default.createDirectory(at: file.deletingLastPathComponent(), withIntermediateDirectories: true)
            try Data([0]).write(to: file)
        }
        let plan = try await LocalAPIQueue(store: store).call(["action": "plan", "model_path": turbo.path,
            "request": ["model": "qwen-image-2.1", "prompt": "fixture", "residency": "streamed",
                "allow_approximation": true, "output": root.appendingPathComponent("turbo-fixture.png").path,
                "width": 512, "height": 512, "steps": 8, "seed": 31, "fps": 24]])
        try check(plan["model_variant"] as? String == "qwen-image-2.1-turbo" &&
                  plan["steps"] as? Int == 8 && plan["seed"] as? Int == 31 && plan["fps"] as? Int == 24,
                  "Installed HTTP plan lost resolved request metadata")
        func wait(_ text: String, until condition: () -> Bool) async throws {
            for _ in 0..<500 {
                if condition() { return }
                try await Task.sleep(for: .milliseconds(20))
            }
            throw NativeFailure(message: "Timed out: \(text)")
        }
        await api.start(store: store)
        try check(api.running && store.externalServiceActive, "App service did not start: \(api.error ?? "")")
        let firstHTTPURL = api.httpURL
        func health(_ url: String) async throws -> [String: Any] {
            var request = URLRequest(url: URL(string: url + "/v1/health")!)
            request.timeoutInterval = 3
            let (data, response) = try await URLSession.shared.data(for: request)
            try check((response as? HTTPURLResponse)?.statusCode == 200, "App HTTP health failed")
            return try JSONSerialization.jsonObject(with: data) as! [String: Any]
        }
        let initialHealth = try await health(firstHTTPURL)
        try check(initialHealth["pid"] as? Int != nil && api.httpPort > 0, "App did not start an owned HTTP gateway")
        let conflictSocket = "/private/tmp/tc-conflict-\(UUID().uuidString.prefix(8)).sock"
        let conflict = LocalAPIController(directory: root.appendingPathComponent("port-conflict"), executable: executable,
                                          socketPath: conflictSocket, httpPort: api.httpPort)
        let conflictStore = NativeJobStore(directory: root.appendingPathComponent("conflict-studio"))
        await conflict.start(store: conflictStore)
        try await wait("HTTP startup rollback", until: { !conflict.changing })
        try check(!conflict.running && conflict.error != nil && !conflictStore.externalServiceActive &&
                  !FileManager.default.fileExists(atPath: conflictSocket), "Port conflict did not roll back its native service")
        _ = try await health(firstHTTPURL)
        await api.refresh()
        try check(api.error == nil && api.jobCount == 0 && api.activeJob.isEmpty, "App service status failed")
        for fail in [false, true] {
            let oldStatus = transport.pause(fail: fail, markStale: true)
            let oldRefresh = Task { @MainActor in await api.refresh() }
            try await wait("older status in the same service", until: { oldStatus.started })
            await api.refresh()
            oldStatus.release()
            await oldRefresh.value
            try check(api.error == nil && api.jobCount == 0 && api.activeJob.isEmpty && api.sessionModel.isEmpty,
                      "An older status response changed the refreshed service state")
        }
        do {
            try await store.load(modelURL: root, modelID: "z-image-turbo")
            throw NativeFailure(message: "Embedded model loaded while API owned execution")
        } catch { try check(error.localizedDescription.contains("API"), "Wrong execution ownership error") }
        let other = LocalAPIController(directory: root.appendingPathComponent("other"), executable: executable, socketPath: socket, httpPort: 0)
        let otherStore = NativeJobStore(directory: root.appendingPathComponent("other-studio"))
        await other.start(store: otherStore)
        try check(!other.running && other.error != nil, "Second App attached to another process's socket")
        await api.refresh(); try check(api.error == nil, "Second start damaged the running service")
        api.stop()
        for _ in 0..<100 { if !api.changing && !api.running { break }; try await Task.sleep(for: .milliseconds(100)) }
        try check(!api.running && !store.externalServiceActive && !FileManager.default.fileExists(atPath: socket), "App stop left socket or execution reservation")
        try check(api.httpPort == 0, "App stop retained gateway port")
        do { _ = try await health(firstHTTPURL); throw NativeFailure(message: "HTTP listener survived App stop") }
        catch is URLError { }

        await api.start(store: store)
        try check(api.running, "App service cannot restart: \(api.error ?? "")")
        api.stop()
        for _ in 0..<100 { if !api.changing && !api.running { break }; try await Task.sleep(for: .milliseconds(100)) }
        try check(!api.running && !store.externalServiceActive, "Restarted service did not release execution")
        let missing = LocalAPIController(directory: root.appendingPathComponent("missing"), executable: root.appendingPathComponent("missing-cli"), socketPath: socket)
        await missing.start(store: store)
        try check(!missing.running && !store.externalServiceActive && missing.error != nil, "Spawn failure left execution reserved")

        // Both an old successful response and a late transport error must be
        // ignored while a replacement service start owns the execution lock.
        for fail in [false, true] {
            await api.start(store: store)
            try check(api.running, "Service did not start before stale refresh test")
            let oldReply = transport.pause(fail: fail, markStale: true)
            var refreshFinished = false
            let refreshTask = Task { @MainActor in await api.refresh(); refreshFinished = true }
            try await wait("old status response", until: { oldReply.started })
            api.stop()
            try await wait("owned service stop", until: { !api.changing && !api.running })
            let newReply = transport.pause()
            var startFinished = false
            let startTask = Task { @MainActor in await api.start(store: store); startFinished = true }
            try await wait("replacement startup response", until: { newReply.started })
            oldReply.release()
            try await wait("old refresh completion", until: { refreshFinished })
            await refreshTask.value
            // Cover the previous 200 ms unbound stop poll after a new start.
            try await Task.sleep(for: .milliseconds(250))
            try check(api.changing && !api.running && store.externalServiceActive,
                      "Old stop/refresh unlocked replacement service start")
            try check(api.error == nil && api.activeJob.isEmpty && api.sessionModel.isEmpty && api.jobCount == 0,
                      "Old status/error polluted the replacement service")
            newReply.release()
            try await wait("replacement startup completion", until: { startFinished })
            await startTask.value
            try check(api.running && !api.changing, "Replacement service failed after stale response")
            await api.refresh()
            try check(api.error == nil && api.activeJob.isEmpty && api.sessionModel.isEmpty, "Fresh service status failed")
            api.stop()
            try await wait("replacement stop", until: { !api.changing && !api.running })
        }

        // Read-only jobs UI uses protocol fixtures over the same real owned
        // service transport; no request is submitted and no model is opened.
        func job(_ id: String, state: String = "succeeded", output: String? = nil,
                 operation: String = "image.edit") -> [String: Any] {
            var value: [String: Any] = ["id": id, "state": state, "created_at": 1700000000.0,
                "request": ["model": "qwen-image-2.1", "operation": operation, "prompt": "Keep the scene.",
                            "output": root.appendingPathComponent("proposed-only.png").path]]
            if let output {
                value["result"] = ["schema_version": 1, "model": "qwen-image-2.1", "operation": operation,
                                   "output": output, "width": 512, "height": 512,
                                   "timings_seconds": ["request_wall": 2.5]]
            }
            if state == "failed" { value["error"] = "fixture failure" }
            return value
        }
        func page(_ values: [[String: Any]], total: Int, next: Int? = nil) -> [String: Any] {
            ["jobs": values, "total": total, "next_offset": next.map { $0 as Any } ?? NSNull()]
        }
        let imagePath = root.appendingPathComponent("image.png").path
        let image = try LocalAPIJob(job("image", output: imagePath))
        try check(image.isImage && image.outputURL?.path == imagePath && image.elapsedSeconds == 2.5,
                  "Successful image metadata was not available for preview/import")
        let video = try LocalAPIJob(job("video", output: root.appendingPathComponent("video.mp4").path, operation: "video.generate"))
        try check(video.outputURL != nil && !video.isImage, "Video result was mistaken for an image preview")
        for state in ["queued", "running", "cancelling", "failed", "cancelled", "interrupted"] {
            let value = try LocalAPIJob(job("incomplete", state: state, output: imagePath))
            try check(value.outputURL == nil && !value.isImage, "Incomplete job exposed a proposed/unpublished output")
        }
        for path in ["https://example.invalid/result.png", "relative.png", "/result\0.png"] {
            try check(try LocalAPIJob(job("bad-path", output: path)).outputURL == nil, "Nonlocal/invalid result path was trusted")
        }
        var proposed = job("proposed")
        try check(try LocalAPIJob(proposed).outputURL == nil, "request.output was mistaken for a successful result")
        proposed["result"] = ["schema_version": true, "output": imagePath, "model": "qwen-image-2.1", "operation": "image.edit"]
        try check(try LocalAPIJob(proposed).outputURL == nil, "Boolean result schema was accepted")
        await api.start(store: store)
        await api.refreshJobs()
        try check(api.running && api.jobs.isEmpty && api.jobsTotal == 0 && !api.jobsStale && api.jobsError == nil,
                  "Real empty service history did not decode as a confirmed empty page")
        let initialPage = page([job("image", output: imagePath), job("failed", state: "failed"),
                                job("video", output: root.appendingPathComponent("video.mp4").path, operation: "video.generate")], total: 13, next: 3)
        let initialReply = transport.pause(result: initialPage)
        let initialTask = Task { @MainActor in await api.refreshJobs(offset: 0) }
        try await wait("initial jobs response", until: { initialReply.started })
        initialReply.release(); await initialTask.value
        try check(api.jobs.count == 3 && api.jobsTotal == 13 && api.jobsNextOffset == 3 && !api.jobsStale && api.jobsUpdatedAt != nil,
                  "Jobs page metadata did not publish")
        try check(store.jobs.isEmpty, "API read-only history was inserted into creation history")
        let savedJobs = api.jobs, savedDate = api.jobsUpdatedAt
        let requestsBefore = transport.requests.count
        await api.refreshJobs(offset: -1); await api.refreshJobs(offset: Int.max)
        try check(transport.requests.count == requestsBefore && api.jobs == savedJobs && api.jobsStale,
                  "Invalid page bound sent an RPC or cleared cached jobs")
        let failedPage = transport.pause(fail: true)
        let failedTask = Task { @MainActor in await api.refreshJobs() }
        try await wait("failed jobs response", until: { failedPage.started })
        failedPage.release(); await failedTask.value
        try check(api.jobs == savedJobs && api.jobsUpdatedAt == savedDate && api.jobsStale && api.jobsError != nil && !api.jobsLoading,
                  "Disconnected history was presented as an empty/fresh page")
        let invalidPages: [[String: Any]] = [
            ["jobs": [], "total": true, "next_offset": NSNull()],
            ["jobs": [job("one")], "total": 2, "next_offset": 0],
            ["jobs": [job("duplicate"), job("duplicate")], "total": 2, "next_offset": NSNull()],
            ["jobs": [], "total": 0],
        ]
        for invalid in invalidPages {
            let reply = transport.pause(result: invalid)
            let task = Task { @MainActor in await api.refreshJobs(offset: 0) }
            try await wait("invalid jobs response", until: { reply.started })
            reply.release(); await task.value
            try check(api.jobs == savedJobs && api.jobsStale && api.jobsError != nil, "Malformed page erased or refreshed history")
        }
        // A slower page-zero reply must not overwrite a newer page, even if
        // both calls target the same service lifecycle.
        let slowPage = transport.pause(result: initialPage)
        let slowTask = Task { @MainActor in await api.refreshJobs(offset: 0) }
        try await wait("slow old page", until: { slowPage.started })
        let latestPage = transport.pause(result: page([job("latest", output: imagePath)], total: 11))
        let latestTask = Task { @MainActor in await api.refreshJobs(offset: 10) }
        try await wait("latest page", until: { latestPage.started })
        latestPage.release(); await latestTask.value
        slowPage.release(); await slowTask.value
        try check(api.jobs.map(\.id) == ["latest"] && api.jobsOffset == 10 && !api.jobsStale && api.jobsError == nil,
                  "Slow earlier page overwrote the latest page")
        for fail in [false, true] {
            let cache = api.jobs
            let oldPage = transport.pause(fail: fail, result: initialPage)
            let oldTask = Task { @MainActor in await api.refreshJobs(offset: 0) }
            try await wait("old lifecycle jobs", until: { oldPage.started })
            api.stop()
            try await wait("history service stop", until: { !api.changing && !api.running })
            try check(api.jobs == cache && api.jobsStale && !api.jobsLoading, "Stop erased history cache or left loading locked")
            await api.start(store: store)
            let fresh = transport.pause(result: page([], total: 0))
            let freshTask = Task { @MainActor in await api.refreshJobs(offset: 0) }
            try await wait("replacement history", until: { fresh.started })
            oldPage.release(); await oldTask.value
            try check(api.jobsLoading && api.jobs == cache && api.jobsError == nil,
                      "Old history success/error/defer polluted or unlocked the replacement page")
            fresh.release(); await freshTask.value
            try check(api.jobs.isEmpty && api.jobsTotal == 0 && api.jobsOffset == 0 && api.jobsNextOffset == nil && !api.jobsStale,
                      "Fresh confirmed empty page did not replace stale history")
        }
        api.stop()
        try await wait("history tests stop", until: { !api.changing && !api.running })

        // A startup continuation has a defer and retry catch too: neither may
        // publish running=true nor release a newer generation's reservation.
        let oldStartReply = transport.pause()
        var oldStartFinished = false
        let oldStart = Task { @MainActor in await api.start(store: store); oldStartFinished = true }
        try await wait("old startup response", until: { oldStartReply.started })
        api.stop()
        try await wait("cancelled startup stop", until: { !api.changing && !api.running })
        let replacementReply = transport.pause()
        var replacementFinished = false
        let replacement = Task { @MainActor in await api.start(store: store); replacementFinished = true }
        try await wait("new startup response", until: { replacementReply.started })
        oldStartReply.release()
        try await wait("old startup completion", until: { oldStartFinished })
        await oldStart.value
        try check(api.changing && !api.running && store.externalServiceActive && api.error == nil,
                  "Old startup success/defer changed a new service generation")
        replacementReply.release()
        try await wait("new startup completion", until: { replacementFinished })
        await replacement.value
        try check(api.running && !api.changing, "Replacement start did not complete")
        api.stop()
        try await wait("final service stop", until: { !api.changing && !api.running })
        try check(!store.externalServiceActive && !FileManager.default.fileExists(atPath: socket), "Final stop left service ownership")
        await api.start(store: store)
        let interruptedURL = api.httpURL
        let ownedPID = try await health(interruptedURL)["pid"] as! Int
        kill(pid_t(ownedPID), SIGTERM)
        try await wait("native exit closes HTTP", until: { !api.running && !api.changing })
        try check(api.httpPort == 0 && !store.externalServiceActive, "Native exit retained HTTP/execution ownership")
        do { _ = try await health(interruptedURL); throw NativeFailure(message: "HTTP survived native exit") }
        catch is URLError { }
        let accumulatedDirectory = root.appendingPathComponent("accumulated-shared-history")
        try FileManager.default.createDirectory(at: accumulatedDirectory, withIntermediateDirectories: true)
        let request = NativeRequest(prompt: "history fixture", output: accumulatedDirectory.appendingPathComponent("unused.png").path)
        let requestJSON = String(decoding: try JSONEncoder().encode(request), as: UTF8.self)
        let accumulated = (1...10_001).reversed().map { index in
            NativeJob(id: UUID(), createdAt: Date(timeIntervalSince1970: Double(index)),
                request: request, state: "failed", phase: "failed", completed: 0, total: 1,
                elapsed: 0, automationRequestJSON: requestJSON)
        }
        try JSONEncoder().encode(accumulated).write(to: accumulatedDirectory.appendingPathComponent("jobs.json"))
        let populatedStore = NativeJobStore(directory: accumulatedDirectory)
        await api.startShared(store: populatedStore)
        try check(api.running && api.shared && !populatedStore.externalServiceActive, "Shared HTTP service could not start with existing history")
        let accumulatedHealth = try await health(api.httpURL)
        try check(accumulatedHealth["history_count"] as? Int == accumulated.count, "Loopback API did not see the full accumulated history")
        await api.refreshJobs(offset: 10_000)
        let loadedLargeHistory = api.jobs.map(\.id) == [accumulated.last!.id.uuidString] &&
            api.jobsOffset == 10_000 && api.jobsTotal == accumulated.count && !api.jobsStale
        try populatedStore.deleteJobs(Set(accumulated.dropFirst().map(\.id)))
        await api.refreshJobs(offset: 10_000)
        let recoveredShrinkingHistory = api.jobs.map(\.id) == [accumulated[0].id.uuidString] &&
            api.jobsOffset == 0 && api.jobsTotal == 1 && api.jobsNextOffset == nil && !api.jobsStale
        try check(loadedLargeHistory && recoveredShrinkingHistory,
                  "Shared history failed: loaded all persisted entries = \(loadedLargeHistory), returned to a valid page after deletion = \(recoveredShrinkingHistory)")
        api.stop()
        try check(!api.running && !api.changing && api.jobsStale, "Shared service did not stop cleanly after history changes")
        print("PASS: App-backed API displays accumulated history and returns to a valid page after desktop deletions")

        let slowRoot = root.appendingPathComponent("slow-start")
        try FileManager.default.createDirectory(at: slowRoot, withIntermediateDirectories: true)
        let launcher = slowRoot.appendingPathComponent("delayed-cli")
        try FileManager.default.createSymbolicLink(at: slowRoot.appendingPathComponent("native-cli"),
                                                   withDestinationURL: executable)
        let script = """
        #!/bin/sh
        if [ "$1" = serve ]; then /bin/sleep 7; fi
        exec "$(/usr/bin/readlink "${0%/*}/native-cli")" "$@"
        """
        try script.write(to: launcher, atomically: true, encoding: .utf8)
        try FileManager.default.setAttributes([.posixPermissions: 0o700], ofItemAtPath: launcher.path)
        let slowSocket = "/private/tmp/tc-slow-api-\(UUID().uuidString.prefix(8)).sock"
        defer { try? FileManager.default.removeItem(atPath: slowSocket + ".lock") }
        let slow = LocalAPIController(directory: slowRoot, executable: launcher, socketPath: slowSocket, httpPort: 0)
        defer { slow.terminateNow() }
        await slow.start(store: store)
        try check(slow.running && store.externalServiceActive, "Slow packaged service did not start: \(slow.error ?? "")")
        _ = try await health(slow.httpURL)
        slow.stop()
        try await wait("slow service stop", until: { !slow.running && !slow.changing })
        try check(!store.externalServiceActive && !FileManager.default.fileExists(atPath: slowSocket),
                  "Slow service did not release its socket or execution reservation")
        print("PASS: independent service accepts cold startup beyond five seconds and releases its reservation on stop")
        print("PASS: App API lifecycle, execution ownership, history/result validation, safe pagination, retained stale history, slow-page and restarted-service isolation; automatic HTTP startup, occupied-port rollback, stop and native-exit shutdown")
    }
}
