import Foundation
import CoreGraphics
import ImageIO
import Combine

/// Fake worker tests cover App transactions/recovery, not native qualification.
enum PublicImageJobTests {
    @MainActor static func run(root: URL) async throws {
        let fm = FileManager.default
        try fm.createDirectory(at: root, withIntermediateDirectories: true)
        func check(_ value: Bool, _ message: String) throws { if !value { throw NativeFailure(message: message) } }
        func sharedHealth(_ api: LocalAPIController) async throws -> [String: Any] {
            var request = URLRequest(url: URL(string: api.httpURL + "/v1/health")!)
            request.timeoutInterval = 3
            let (data, response) = try await URLSession.shared.data(for: request)
            guard (response as? HTTPURLResponse)?.statusCode == 200,
                  let status = try JSONSerialization.jsonObject(with: data) as? [String: Any] else {
                throw NativeFailure(message: "Shared recovery health request did not return an HTTP status document")
            }
            return status
        }
        let pngURL = root.appendingPathComponent("fixture.png")
        let context = CGContext(data: nil, width: 64, height: 64, bitsPerComponent: 8, bytesPerRow: 0,
            space: CGColorSpaceCreateDeviceRGB(), bitmapInfo: CGImageAlphaInfo.premultipliedLast.rawValue)!
        context.setFillColor(CGColor(red: 0.2, green: 0.5, blue: 0.3, alpha: 1)); context.fill(CGRect(x: 0, y: 0, width: 64, height: 64))
        let writer = CGImageDestinationCreateWithURL(pngURL as CFURL, "public.png" as CFString, 1, nil)!
        CGImageDestinationAddImage(writer, context.makeImage()!, nil)
        try check(CGImageDestinationFinalize(writer), "fixture encode failed")
        let png = try Data(contentsOf: pngURL)
        func worker(_ mode: String) throws -> URL {
            let path = root.appendingPathComponent("worker-\(mode).py")
            let code = """
            #!/usr/bin/python3
            import sys,json,base64,hashlib,signal,time,uuid
            from pathlib import Path
            if sys.stdin.buffer.read(1)!=b'\\1':sys.exit(1)
            wire=json.loads(Path(sys.argv[2]).read_text());request=wire['native_request_v2'];out=request['outputs'][0]
            mode='\(mode)'
            if mode in ['hang','gated-cancel','gated-progress']:signal.signal(signal.SIGTERM,signal.SIG_IGN)
            pixels=base64.b64decode('\(png.base64EncodedString())') if mode!='invalid_png' else b'not a PNG'
            Path(out['path']).write_bytes(pixels)
            if mode=='hang':
                while True:time.sleep(1)
            def wait_for_gate(name):
                release=Path(sys.argv[2]).with_name(name)
                for _ in range(400):
                    if release.is_file():break
                    time.sleep(0.025)
                else:sys.exit('Fixture was not released')
            if mode in ['gated','gated-cancel']:wait_for_gate('fixture-release')
            if mode=='gated-progress':wait_for_gate('fixture-progress')
            selector=request['execution']['streaming'];budget=selector['target_request_memory_bytes']
            exact=dict(selector,selection='preset',preset_id='fixture',preset_revision=1,catalog_revision='catalog',expected_resolution_digest='resolution')
            selection=dict(preset_id='fixture',preset_revision=1,record_digest='record',release_channel='public',target_request_memory_bytes=budget,calibrated_request_bytes=1024,memory_scope='request',layout_digest='layout',component_policy_revision='policy',execution_container='cli_worker')
            identity=dict(source_digest='source',runtime_digest='runtime',device_digest='device')
            resolution=dict(schema_version=1,status='resolved',request_digest='workload',resolution_digest='resolution',catalog_revision='catalog',requested_selector=selector,exact_selector=exact,selection=selection,identity=identity)
            if mode in ['events','bad_event','partial_event','gated-progress']:
                event=dict(event_schema_version=1,kind='resolved',sequence=1,job_id=wire['job_id'],request_id=wire['request_id'],request_digest=wire['request_digest'],execution_container='cli_worker',runtime_fingerprint='\(NativeEngine.runtimeBuildIdentity())',payload=resolution)
                print('TC_EVENT\\t'+json.dumps(event),file=sys.stderr,flush=True)
                event.update(kind='progress',sequence=2,payload=dict(sequence=10,phase='denoise',completed=0,total=4,elapsed_seconds=1))
                if mode=='bad_event':event['request_id']=str(uuid.uuid4())
                print('TC_EVENT\\t'+json.dumps(event),file=sys.stderr,flush=True)
                event.update(sequence=3,payload=dict(sequence=11,phase='denoise',completed=2,total=4,elapsed_seconds=3))
                print('TC_EVENT\\t'+json.dumps(event),file=sys.stderr,flush=True)
                if mode=='partial_event':sys.stderr.write('TC_EVENT\\t{');sys.stderr.flush()
                if mode=='gated-progress':wait_for_gate('fixture-release')
                else:time.sleep(1)
            summary=dict(selection,**identity,schema_version=1,catalog_revision='catalog',resolution_digest='resolution',workload_digest='workload',authorized_layout_digest='layout',actual_layout_digest='layout',receipt_schema_version=3,receipt_source_generation=1,receipt_digest='receipt',receipt_verifier_revision='verifier',actual_plan_verified=True)
            result=dict(schema_version=1,model=request['model'],operation=request['operation'],output=out['path'],width=out['width'],height=out['height'],steps=request['sampling']['steps'],seed=request['sampling']['seed'],warmup=False,public_streaming=summary)
            artifact=dict(path=out['path'],size=len(pixels),sha256=hashlib.sha256(pixels).hexdigest() if mode!='bad_hash' else '0'*64)
            terminal=dict(protocol_version=1,job_id=wire['job_id'],request_id=wire['request_id'] if mode!='bad_id' else str(uuid.uuid4()),request_digest=wire['request_digest'],status='succeeded',actual_container='cli_worker',runtime_fingerprint='\(NativeEngine.runtimeBuildIdentity())',resolution_digest='resolution',record_digest='record',layout_digest='layout',error=None,resolution=resolution,result=result,public_streaming_summary=summary,artifact=artifact)
            print(json.dumps(terminal))
            """
            try Data(code.utf8).write(to: path)
            try fm.setAttributes([.posixPermissions: 0o700], ofItemAtPath: path.path)
            return path
        }
        func request(_ store: NativeJobStore) -> NativeRequest {
            var value = NativeRequest(prompt: "fixture", output: store.directory.appendingPathComponent("outputs/final.png").path)
            value.model = "z-image-turbo"; value.operation = "image.generate"; value.width = 64; value.height = 64; value.steps = 4
            return value
        }
        for mode in ["success", "bad_id", "bad_hash", "invalid_png", "bad_event", "partial_event"] {
            let store = NativeJobStore(directory: root.appendingPathComponent(mode), workerExecutable: try worker(mode))
            let original = request(store)
            var failure: Error?
            do { _ = try await store.generate(modelURL: root, request: original, streamingRequest: NativeRequestV2(legacy: original, targetBytes: 10 << 30)) }
            catch { failure = error }
            try check(!store.busy && !store.workerCleanupPending, "Worker did not release App busy: \(mode)")
            try check(store.jobs.count == 1 && store.jobs[0].publicWorker?.exitConfirmed == true, "Missing durable worker exit: \(mode)")
            try check(store.jobs[0].state == (mode == "success" ? "succeeded" : "failed"), "Wrong terminal state: \(mode), \(String(describing: failure))")
            if mode == "success" {
                try check(failure == nil, "Success threw")
                let actual = try Data(contentsOf: URL(fileURLWithPath: original.output))
                try check(actual == png, "Published pixels changed")
                let reopened = NativeJobStore(directory: store.directory)
                try check(reopened.jobs[0].state == "succeeded" && !reopened.busy, "Successful worker history did not restore")
            } else { try check(!fm.fileExists(atPath: original.output), "Rejected worker published a file") }
            let leftovers = try fm.contentsOfDirectory(atPath: store.directory.appendingPathComponent("outputs").path)
            try check(!leftovers.contains(where: { $0.hasPrefix(".tc-image-staging-") }), "Worker staging leaked: \(mode)")
        }
        let archiveRoot = root.appendingPathComponent("success")
        let archiveFile = archiveRoot.appendingPathComponent("retained-results.json")
        let archiveBytes = Data("broken retained results".utf8)
        try archiveBytes.write(to: archiveFile)
        let archiveStore = NativeJobStore(directory: archiveRoot, workerExecutable: try worker("success"))
        try check(archiveStore.storageError == nil && archiveStore.libraryResults.count == 1,
                  "Unreadable retained results blocked otherwise healthy task history")
        try check(archiveStore.retainedResultsError != nil, "Unreadable retained results were not reported")
        var archiveRequest = request(archiveStore)
        archiveRequest.output = archiveRoot.appendingPathComponent("outputs/after-archive-error.png").path
        let afterArchiveError = try await archiveStore.generateInQueue(modelURL: root, request: archiveRequest,
            streamingRequest: NativeRequestV2(legacy: archiveRequest, targetBytes: 10 << 30))
        try check(afterArchiveError.state == "succeeded", "Archive damage prevented a new queued image")
        var deletionRejected = false
        do { try archiveStore.deleteJob(afterArchiveError.id) }
        catch { deletionRejected = error.localizedDescription == archiveStore.retainedResultsError }
        let persistedArchive = try Data(contentsOf: archiveFile)
        try check(deletionRejected && persistedArchive == archiveBytes && archiveStore.libraryResults.count == 2,
                  "Deleting completed history overwrote the unreadable archive or removed a new work")
        try check(NativeJobStore(directory: archiveRoot).libraryResults.count == 2,
                  "Healthy history did not survive restart with unreadable retained results")
        print("PASS: unreadable retained results preserve live history, queue admission and archived bytes")
        let streaming = NativeJobStore(directory: root.appendingPathComponent("events"), workerExecutable: try worker("events"))
        let streamedRequest = request(streaming)
        let streamed = Task { try await streaming.generate(modelURL: root, request: streamedRequest,
            streamingRequest: NativeRequestV2(legacy: streamedRequest, targetBytes: 10 << 30)) }
        var observed = false
        for _ in 0..<100 {
            if let job = streaming.jobs.first, job.phase == "denoise", job.completed == 2,
               job.elapsed == 3, job.state == "running", job.publicWorker?.exitConfirmed == false {
                observed = true; break
            }
            try await Task.sleep(for: .milliseconds(25))
        }
        _ = try await streamed.value
        try check(observed, "Progress was not visible before worker exit")
        try check(streaming.jobs[0].state == "succeeded", "Events prevented valid publication")
        let reference = streaming.jobs[0].publicWorker!
        let diagnostics = reference.directory(jobID: streaming.jobs[0].id, store: streaming.directory)
        let wire = try JSONSerialization.jsonObject(with: Data(contentsOf: diagnostics.appendingPathComponent("input.json"))) as! [String: Any]
        let intent = try JSONDecoder().decode(NativeRequestV2.self, from: JSONSerialization.data(withJSONObject: wire["native_request_v2"]!))
        let log = try Data(contentsOf: diagnostics.appendingPathComponent("stderr.log"))
        let records = log.split(separator: 10).filter { $0.starts(with: Data("TC_EVENT\t".utf8)) }.map { Data($0) }
        try check(records.count == 3, "Missing saved telemetry")
        func parser() -> WorkerEventStream {
            WorkerEventStream(jobID: streaming.jobs[0].id, reference: reference, request: intent) { _ in }
        }
        let fragmented = parser()
        try fragmented.consume(Data(repeating: 120, count: 200_000)) // Bounded non-event diagnostic discard.
        try fragmented.consume(Data([10]))
        for byte in log { try fragmented.consume(Data([byte])) }
        try fragmented.finish(resolution: nil)
        let firstObject = try JSONSerialization.jsonObject(with: records[0].dropFirst(9)) as! [String: Any]
        var different = firstObject["payload"] as! [String: Any]
        different["resolution_digest"] = "different-terminal"
        let differentResolution = try JSONDecoder().decode(NativeStreamingResolution.self, from: JSONSerialization.data(withJSONObject: different))
        do { try fragmented.finish(resolution: differentResolution); throw NativeFailure(message: "Accepted mismatched terminal resolution") }
        catch let error as NativeFailure { try check(!error.message.hasPrefix("Accepted"), error.message) }
        for key in ["job_id", "request_id", "request_digest", "execution_container", "runtime_fingerprint", "event_schema_version", "sequence", "kind"] {
            var value = try JSONSerialization.jsonObject(with: records[0].dropFirst(9)) as! [String: Any]
            value[key] = ["event_schema_version", "sequence"].contains(key) ? 0 : "wrong"
            var bad = Data("TC_EVENT\t".utf8); bad.append(try JSONSerialization.data(withJSONObject: value)); bad.append(10)
            do { try parser().consume(bad); throw NativeFailure(message: "Accepted bad event \(key)") }
            catch let error as NativeFailure { try check(!error.message.hasPrefix("Accepted"), error.message) }
            catch {} // Typed decoder rejection is also valid.
        }
        let duplicate = parser()
        var first = records[0]; first.append(10)
        try duplicate.consume(first)
        do { try duplicate.consume(first); throw NativeFailure(message: "Accepted duplicate event") }
        catch let error as NativeFailure { try check(!error.message.hasPrefix("Accepted"), error.message) }
        let truncated = parser()
        try truncated.consume(records[0])
        do { try truncated.finish(resolution: nil); throw NativeFailure(message: "Accepted truncated event") }
        catch let error as NativeFailure { try check(!error.message.hasPrefix("Accepted"), error.message) }
        var oversized = Data("TC_EVENT\t".utf8); oversized.append(Data(repeating: 120, count: 128 * 1024 + 1))
        do { try parser().consume(oversized); throw NativeFailure(message: "Accepted oversized event") }
        catch let error as NativeFailure { try check(!error.message.hasPrefix("Accepted"), error.message) }
        print("PASS: live worker telemetry before exit, fragmented framing and identity/order/size checks; malformed/truncated events block publication")
        let gatedWorker = try worker("gated")
        func waitForGatedWorker(_ store: NativeJobStore, excluding previousJobID: UUID? = nil) async throws -> (NativeJob, URL) {
            for _ in 0..<200 {
                if let job = store.activeJob, job.id != previousJobID,
                   let worker = job.publicWorker, fm.fileExists(atPath: worker.stagedOutput) {
                    let gate = worker.directory(jobID: job.id, store: store.directory).appendingPathComponent("fixture-release")
                    return (job, gate)
                }
                try await Task.sleep(for: .milliseconds(25))
            }
            throw NativeFailure(message: "Fake worker never became ready")
        }
        let diagnosticStore = NativeJobStore(directory: root.appendingPathComponent("diagnostic-save-failure"), workerExecutable: gatedWorker)
        let diagnosticRequest = request(diagnosticStore)
        let diagnosticJob = Task { try await diagnosticStore.generateInQueue(modelURL: root, request: diagnosticRequest,
            streamingRequest: NativeRequestV2(legacy: diagnosticRequest, targetBytes: 10 << 30)) }
        let (diagnosticActiveJob, diagnosticGate) = try await waitForGatedWorker(diagnosticStore)
        let diagnosticDirectory = diagnosticGate.deletingLastPathComponent()
        let blockedLog = diagnosticDirectory.appendingPathComponent("stdout.json", isDirectory: true)
        try fm.createDirectory(at: blockedLog, withIntermediateDirectories: false)
        let diagnosticMarker = blockedLog.appendingPathComponent("keep")
        try Data([11]).write(to: diagnosticMarker)
        try Data().write(to: diagnosticGate)
        let diagnosticResult: NativeJob
        do { diagnosticResult = try await diagnosticJob.value }
        catch { throw NativeFailure(message: "Worker discarded a valid image when the diagnostic copy could not be saved: \(error.localizedDescription)") }
        let diagnosticOutput = try Data(contentsOf: URL(fileURLWithPath: diagnosticRequest.output))
        let diagnosticPreserved = try Data(contentsOf: diagnosticMarker)
        try check(diagnosticOutput == png && diagnosticPreserved == Data([11]) &&
                  fm.fileExists(atPath: diagnosticDirectory.appendingPathComponent("stderr.log").path),
                  "Failed diagnostic copy changed the verified image, blocked path or other log")
        let diagnosticRestart = NativeJobStore(directory: diagnosticStore.directory)
        try check(diagnosticResult.id == diagnosticActiveJob.id && diagnosticRestart.jobs.first?.state == "succeeded" &&
                  diagnosticRestart.jobs.first?.publicWorker?.exitConfirmed == true && diagnosticRestart.storageError == nil,
                  "A failed diagnostic copy changed durable job state or worker exit")
        print("PASS: a diagnostic copy failure preserves verified publication, durable job state and the other log")

        let shared = NativeJobStore(directory: root.appendingPathComponent("shared-queue"), workerExecutable: gatedWorker)
        let sharedRequest = request(shared)
        let runningTask = Task { try await shared.generateInQueue(modelURL: root, request: sharedRequest,
            streamingRequest: NativeRequestV2(legacy: sharedRequest, targetBytes: 10 << 30)) }
        let (running, gate) = try await waitForGatedWorker(shared)
        var pendingRequest = sharedRequest
        pendingRequest.output = shared.directory.appendingPathComponent("outputs/cancelled.png").path
        let pendingJob = NativeJob(id: UUID(), createdAt: Date(), request: pendingRequest, state: "queued", phase: "queued",
            completed: 0, total: 1, elapsed: 0, modelPath: root.path)
        try shared.enqueueGenerationJobs([pendingJob])
        try shared.cancelGeneration(pendingJob.id)
        try Data().write(to: gate)
        let completed = try await runningTask.value
        let restarted = NativeJobStore(directory: shared.directory)
        let completedRecord = restarted.jobs.first { $0.id == completed.id }
        let cancelledRecord = restarted.jobs.first { $0.id == pendingJob.id }
        try check(completed.id == running.id && completedRecord?.state == "succeeded", "Concurrent queue edit changed the active job")
        try check(completedRecord?.publicWorker?.exitConfirmed == true && completedRecord?.publicStreamingResolutionJSON != nil,
                  "Active worker lost its durable exit or resolution after concurrent enqueue")
        try check(cancelledRecord?.state == "cancelled" && cancelledRecord?.publicStreamingResolutionJSON == nil && !fm.fileExists(atPath: pendingRequest.output),
                  "Cancelled queued job inherited the active worker resolution or output")
        print("PASS: enqueue and cancel while a fake worker runs preserve each job's result and durable exit metadata")

        let finalizing = NativeJobStore(directory: root.appendingPathComponent("published-result-save-retry"), workerExecutable: gatedWorker)
        let publishedRequest = request(finalizing)
        let publishingTask = Task { try await finalizing.generateInQueue(modelURL: root, request: publishedRequest,
            streamingRequest: NativeRequestV2(legacy: publishedRequest, targetBytes: 10 << 30)) }
        let (publishingJob, publishGate) = try await waitForGatedWorker(finalizing)
        var laterRequest = publishedRequest
        laterRequest.output = finalizing.directory.appendingPathComponent("outputs/next.png").path
        let waitingRequest = laterRequest
        let waitingTask = Task { try await finalizing.generateInQueue(modelURL: root, request: waitingRequest,
            streamingRequest: NativeRequestV2(legacy: waitingRequest, targetBytes: 10 << 30)) }
        for _ in 0..<200 where !finalizing.hasQueuedGeneration { try await Task.sleep(for: .milliseconds(25)) }
        guard let waitingID = finalizing.jobs.first(where: { $0.state == "queued" })?.id else {
            throw NativeFailure(message: "Waiting caller did not enter the publication recovery fixture")
        }
        let publishedHistory = finalizing.directory.appendingPathComponent("jobs.json")
        let publishedFile = URL(fileURLWithPath: publishedRequest.output)
        defer { try? fm.setAttributes([.immutable: false], ofItemAtPath: publishedHistory.path) }
        var lockedAfterPublish = false
        var lockError: Error?
        let observer = finalizing.$jobs.sink { jobs in
            guard !lockedAfterPublish, lockError == nil, jobs.first(where: { $0.id == publishingJob.id })?.state == "succeeded" else { return }
            do {
                try check(fm.fileExists(atPath: publishedFile.path), "History succeeded before the fixture published its image")
                try fm.setAttributes([.immutable: true], ofItemAtPath: publishedHistory.path)
                lockedAfterPublish = true
            } catch { lockError = error }
        }
        try Data().write(to: publishGate)
        var publicationSaveError: Error?
        do { _ = try await publishingTask.value } catch { publicationSaveError = error }
        observer.cancel()
        if let lockError { throw lockError }
        let publishedBytes = try Data(contentsOf: publishedFile)
        let savedFinalization = try JSONDecoder().decode([NativeJob].self, from: Data(contentsOf: publishedHistory))
        try check(lockedAfterPublish && publicationSaveError != nil && publishedBytes == png &&
                  savedFinalization.first(where: { $0.id == publishingJob.id })?.state == "finalizing",
                  "The fixture did not preserve a verified, published image and its finalizing receipt")
        await finalizing.refreshWorkerCleanup()
        let fencedWhileLocked = finalizing.storageError != nil &&
            finalizing.jobs.first(where: { $0.id == publishingJob.id })?.state == "finalizing" &&
            finalizing.jobs.first(where: { $0.id == waitingID })?.state == "queued"
        let publicationAPI = LocalAPIController(directory: finalizing.directory, httpPort: 0)
        defer { publicationAPI.stop() }
        await publicationAPI.startShared(store: finalizing)
        let finalizingHealth = try await sharedHealth(publicationAPI)
        await publicationAPI.refresh()
        let healthReportedFinalizing = finalizingHealth["active_job"] as? String == publishingJob.id.uuidString &&
            finalizingHealth["external_worker_active"] as? Bool == false && publicationAPI.activeJob == publishingJob.id.uuidString &&
            !publicationAPI.externalWorkerActive
        try fm.setAttributes([.immutable: false], ofItemAtPath: publishedHistory.path)
        await finalizing.refreshWorkerCleanup()
        let recoveredFinalization = try JSONDecoder().decode([NativeJob].self, from: Data(contentsOf: publishedHistory))
        let reopenedPublication = finalizing.storageError == nil &&
            recoveredFinalization.first(where: { $0.id == publishingJob.id })?.state == "succeeded"
        if !reopenedPublication {
            try? finalizing.cancelGeneration(waitingID)
            _ = try? await waitingTask.value
        }
        try check(fencedWhileLocked && reopenedPublication,
                  "Published result could not finish its history save and reopen the queue without an App restart")
        let recoveredOutput = try Data(contentsOf: publishedFile)
        let (nextPublished, nextPublishGate) = try await waitForGatedWorker(finalizing)
        try check(nextPublished.id == waitingID && recoveredOutput == publishedBytes,
                  "Retry changed the published pixels or restarted the wrong queued job")
        let nextHealth = try await sharedHealth(publicationAPI)
        try Data().write(to: nextPublishGate)
        let nextPublishedResult = try await waitingTask.value
        let finishedHealth = try await sharedHealth(publicationAPI)
        try check(nextPublishedResult.state == "succeeded", "An unaffected caller did not survive the result save retry")
        try check(healthReportedFinalizing && nextHealth["active_job"] as? String == waitingID.uuidString &&
                  nextHealth["external_worker_active"] as? Bool == true && finishedHealth["active_job"] as? String == "" &&
                  finishedHealth["external_worker_active"] as? Bool == false,
                  "Shared API reported idle while the published image still fenced the queue")
        publicationAPI.stop()
        print("PASS: a published image can finish its history save in the same App session and resume other queued callers")

        let presentationDirectory = root.appendingPathComponent("desktop-queue-presentation")
        try fm.createDirectory(at: presentationDirectory, withIntermediateDirectories: true)
        let presentationHistory = presentationDirectory.appendingPathComponent("jobs.json")
        let oldRequest = NativeRequest(prompt: "old fixture", output: presentationDirectory.appendingPathComponent("old.png").path)
        let oldJob = NativeJob(id: UUID(), createdAt: Date(timeIntervalSince1970: 0), request: oldRequest,
            state: "failed", phase: "failed", completed: 0, total: 1, elapsed: 0)
        try JSONEncoder().encode([oldJob]).write(to: presentationHistory)
        let presentation = NativeJobStore(directory: presentationDirectory, workerExecutable: gatedWorker)
        let desktopRequest = request(presentation)
        let desktopTask = Task { try await presentation.generateInQueue(modelURL: root, request: desktopRequest,
            streamingRequest: NativeRequestV2(legacy: desktopRequest, targetBytes: 10 << 30)) }
        let (desktop, _) = try await waitForGatedWorker(presentation)
        var appRequest = desktopRequest
        appRequest.output = presentation.directory.appendingPathComponent("outputs/queued-app.png").path
        let appIntent = NativeRequestV2(legacy: appRequest, targetBytes: 10 << 30)
        let app = NativeJob(id: UUID(), createdAt: Date(timeIntervalSince1970: 200), request: appRequest,
            state: "queued", phase: "queued", completed: 0, total: 1, elapsed: 0, modelPath: root.path,
            publicStreamingIntentJSON: String(decoding: try JSONEncoder().encode(appIntent), as: UTF8.self),
            miniAppOrigin: MiniAppJobOrigin(appID: "org.turbocider.queue-fixture", appVersion: "1", appName: "Queue fixture",
                workflow: "fixture", requestID: UUID(), label: nil, references: []))
        let device = UUID()
        var webRequest = desktopRequest
        webRequest.output = presentation.directory.appendingPathComponent("outputs/queued-web.png").path
        let webIntent = NativeRequestV2(legacy: webRequest, targetBytes: 10 << 30)
        let web = NativeJob(id: UUID(), createdAt: Date(timeIntervalSince1970: 100), request: webRequest,
            state: "queued", phase: "queued", completed: 0, total: 1, elapsed: 0, modelPath: root.path,
            publicStreamingIntentJSON: String(decoding: try JSONEncoder().encode(webIntent), as: UTF8.self),
            webOrigin: WebJobOrigin(deviceID: device, requestID: UUID(), digest: "fixture", mediaIDs: [], template: nil, afterJob: nil))
        var cancelledRequest = desktopRequest
        cancelledRequest.output = presentation.directory.appendingPathComponent("outputs/queued-cancelled.png").path
        let queuedToCancel = NativeJob(id: UUID(), createdAt: Date(timeIntervalSince1970: 300), request: cancelledRequest,
            state: "queued", phase: "queued", completed: 0, total: 1, elapsed: 0, modelPath: root.path)
        do {
            try presentation.enqueueMiniAppJobs([app])
            try presentation.enqueueGenerationJobs([web, queuedToCancel])
            let initial = HistoryTaskQueue(jobs: presentation.jobs)
            try check(initial.active.map(\.id) == [desktop.id] && initial.waiting.map(\.id) == [app.id, web.id, queuedToCancel.id] &&
                      initial.history.map(\.id) == [oldJob.id],
                      "Unified queue hid an origin or displayed tasks out of actual FIFO order")
            var browserApp = app
            browserApp.miniAppOrigin?.deviceID = device
            try check(HistoryTaskSource(job: desktop) == .desktop && HistoryTaskSource(job: app) == .miniApp &&
                      HistoryTaskSource(job: web) == .browser && HistoryTaskSource(job: browserApp) == .browser,
                      "Unified queue mislabeled Mac, embedded app, or browser work")
            let activeID = presentation.activeJob?.id
            try check(HistoryTaskQueue.canCancel(desktop, activeJobID: activeID) &&
                      initial.waiting.allSatisfy { HistoryTaskQueue.canCancel($0, activeJobID: activeID) } &&
                      !HistoryTaskQueue.canCancel(desktop, activeJobID: web.id), "Cancellation controls did not follow task identity and state")

            try presentation.cancelGeneration(queuedToCancel.id)
            let afterQueuedCancel = HistoryTaskQueue(jobs: presentation.jobs)
            try check(afterQueuedCancel.active.first?.id == desktop.id && afterQueuedCancel.active.first?.state == "running" &&
                      afterQueuedCancel.waiting.map(\.id) == [app.id, web.id] && afterQueuedCancel.history.first?.id == queuedToCancel.id &&
                      afterQueuedCancel.history.first?.state == "cancelled", "Targeted cancellation disturbed another origin or did not renumber the queue")
            try check(afterQueuedCancel.history.allSatisfy { !HistoryTaskQueue.canCancel($0, activeJobID: activeID) },
                      "Cancelled history still offered a cancel action")

            // A clock adjustment can give a later submission an earlier date.
            try presentation.deleteJob(oldJob.id)
            try presentation.undoDeleteJob()
            let restoredOrder = HistoryTaskQueue(jobs: presentation.jobs)
            let persistedOrder = HistoryTaskQueue(jobs: try JSONDecoder().decode([NativeJob].self, from: Data(contentsOf: presentationHistory)))
            try check(restoredOrder.waiting.map(\.id) == [app.id, web.id] && persistedOrder.waiting.map(\.id) == [app.id, web.id] &&
                      restoredOrder.history.map(\.id) == [queuedToCancel.id, oldJob.id],
                      "Undoing unrelated history deletion changed the waiting jobs' admission order")

            try presentation.cancelGeneration(desktop.id)
            let duringStop = HistoryTaskQueue(jobs: presentation.jobs)
            try check(duringStop.active.first?.state == "cancelling" && duringStop.waiting.map(\.id) == [app.id, web.id] &&
                      duringStop.active.allSatisfy { !HistoryTaskQueue.canCancel($0, activeJobID: activeID) },
                      "Stopping the running task also cancelled another row or left its action enabled")
            do { _ = try await desktopTask.value; throw NativeFailure(message: "Running task ignored its exact-row cancellation") }
            catch is CancellationError {}
            let (first, firstGate) = try await waitForGatedWorker(presentation)
            try check(first.id == app.id, "Undo changed the first admitted worker launch")
            try Data().write(to: firstGate)
            let (next, nextGate) = try await waitForGatedWorker(presentation, excluding: first.id)
            try check(next.id == web.id, "The remaining browser task did not run next")
            try Data().write(to: nextGate)
            for _ in 0..<200 where presentation.busy { try await Task.sleep(for: .milliseconds(25)) }
            let recovered = HistoryTaskQueue(jobs: NativeJobStore(directory: presentation.directory).jobs)
            try check(recovered.active.isEmpty && recovered.waiting.isEmpty &&
                      recovered.history.first(where: { $0.id == desktop.id })?.state == "cancelled" &&
                      recovered.history.first(where: { $0.id == queuedToCancel.id })?.state == "cancelled" &&
                      recovered.history.first(where: { $0.id == app.id })?.state == "succeeded" &&
                      recovered.history.first(where: { $0.id == web.id })?.state == "succeeded" &&
                      !fm.fileExists(atPath: cancelledRequest.output) && !fm.fileExists(atPath: desktopRequest.output),
                      "Unified queue did not durably settle the targeted rows and preserve browser work")
        } catch {
            try? presentation.cancelGeneration(app.id)
            try? presentation.cancelGeneration(web.id)
            try? presentation.cancelGeneration(queuedToCancel.id)
            try? presentation.cancelGeneration(desktop.id)
            _ = try? await desktopTask.value
            throw error
        }
        print("PASS: unified queue preserves Mac, embedded app and browser FIFO through history undo and exact-row cancellation")

        for activeStartedInQueue in [true, false] {
            let folder = root.appendingPathComponent("unwritable-queue-\(activeStartedInQueue)")
            let blocked = NativeJobStore(directory: folder, workerExecutable: gatedWorker)
            let activeRequest = request(blocked)
            let activeIntent = NativeRequestV2(legacy: activeRequest, targetBytes: 10 << 30)
            let active = Task {
                if activeStartedInQueue {
                    return try await blocked.generateInQueue(modelURL: root, request: activeRequest, streamingRequest: activeIntent)
                }
                return try await blocked.generate(modelURL: root, request: activeRequest, streamingRequest: activeIntent)
            }
            let (_, blockedGate) = try await waitForGatedWorker(blocked)
            var blockedRequest = activeRequest
            blockedRequest.output = folder.appendingPathComponent("outputs/unwritten.png").path
            var blockedResult: Result<NativeJob, Error>?
            let waiting = Task {
                do { blockedResult = .success(try await blocked.generateInQueue(modelURL: root, request: blockedRequest)) }
                catch { blockedResult = .failure(error) }
            }
            var survivingRequest = activeRequest
            survivingRequest.output = folder.appendingPathComponent("outputs/still-waiting.png").path
            let survivingIntent = NativeRequestV2(legacy: survivingRequest, targetBytes: 10 << 30)
            let surviving = Task { try await blocked.generateInQueue(modelURL: root, request: survivingRequest, streamingRequest: survivingIntent) }
            for _ in 0..<200 where blocked.jobs.count < 3 { try await Task.sleep(for: .milliseconds(25)) }
            guard let queued = blocked.jobs.first(where: { $0.request.output == blockedRequest.output && $0.state == "queued" }),
                  let unaffected = blocked.jobs.first(where: { $0.request.output == survivingRequest.output && $0.state == "queued" }) else {
                throw NativeFailure(message: "Test requests did not enter the queue")
            }
            let history = folder.appendingPathComponent("jobs.json")
            let backup = folder.appendingPathComponent("jobs.backup")
            try fm.moveItem(at: history, to: backup)
            try fm.createDirectory(at: history, withIntermediateDirectories: false)
            waiting.cancel()
            for _ in 0..<80 where blockedResult == nil { try await Task.sleep(for: .milliseconds(25)) }
            let failedBeforeWorkerExit: Bool
            if case .failure(let error) = blockedResult {
                failedBeforeWorkerExit = error.localizedDescription == blocked.storageError && !(error is CancellationError)
            } else { failedBeforeWorkerExit = false }
            try fm.removeItem(at: history)
            try fm.moveItem(at: backup, to: history)
            try Data().write(to: blockedGate)
            _ = try await active.value
            let pausedUntilRetry = blocked.storageError != nil && blocked.jobs.first(where: { $0.id == unaffected.id })?.state == "queued"
            try blocked.cancelGeneration(queued.id)
            await waiting.value
            let reopened = blocked.storageError == nil
            if !reopened {
                // Settle the unaffected caller even when the regression fails.
                try blocked.cancelGeneration(unaffected.id)
                _ = try? await surviving.value
            }
            try check(failedBeforeWorkerExit && pausedUntilRetry && reopened && !fm.fileExists(atPath: blockedRequest.output),
                      "Queued cancellation did not recover (active started in queue: \(activeStartedInQueue), reported before exit: \(failedBeforeWorkerExit), paused until retry: \(pausedUntilRetry), reopened: \(reopened))")
            let (_, survivingGate) = try await waitForGatedWorker(blocked)
            try Data().write(to: survivingGate)
            let survived = try await surviving.value
            let persisted = try JSONDecoder().decode([NativeJob].self, from: Data(contentsOf: history))
            try check(survived.id == unaffected.id && survived.state == "succeeded" &&
                      persisted.first(where: { $0.id == queued.id })?.state == "cancelled",
                      "Retry did not durably cancel only the failed request and complete the unaffected caller")
        }
        print("PASS: queued cancellation reports a failed save promptly, and a successful retry resumes unaffected callers")

        let progressWorker = try worker("gated-progress")
        for (activeStartedInQueue, failProgressSave) in [(true, false), (false, false), (true, true), (false, true)] {
            let folder = root.appendingPathComponent("active-cancel-recovery-\(activeStartedInQueue)-\(failProgressSave)")
            let cancelling = NativeJobStore(directory: folder, workerExecutable: failProgressSave ? progressWorker : gatedWorker)
            let cancellingRequest = request(cancelling)
            let cancellingIntent = NativeRequestV2(legacy: cancellingRequest, targetBytes: 10 << 30)
            let cancellable = Task {
                if activeStartedInQueue {
                    return try await cancelling.generateInQueue(modelURL: root, request: cancellingRequest, streamingRequest: cancellingIntent)
                }
                return try await cancelling.generate(modelURL: root, request: cancellingRequest, streamingRequest: cancellingIntent)
            }
            let (cancellingJob, cancelGate) = try await waitForGatedWorker(cancelling)
            var pending = cancellingRequest
            pending.output = folder.appendingPathComponent("outputs/pending.png").path
            let pendingRequest = pending
            let next = Task { try await cancelling.generateInQueue(modelURL: root, request: pendingRequest,
                streamingRequest: NativeRequestV2(legacy: pendingRequest, targetBytes: 10 << 30)) }
            for _ in 0..<200 where !cancelling.hasQueuedGeneration { try await Task.sleep(for: .milliseconds(25)) }
            try check(cancelling.hasQueuedGeneration, "Another job did not enter the queue before active cancellation")
            // Progress is normally saved only once a second.
            if failProgressSave { try await Task.sleep(for: .milliseconds(1100)) }
            let cancellingHistory = folder.appendingPathComponent("jobs.json")
            let cancellingBackup = folder.appendingPathComponent("jobs.backup")
            try fm.moveItem(at: cancellingHistory, to: cancellingBackup)
            try fm.createDirectory(at: cancellingHistory, withIntermediateDirectories: false)
            if failProgressSave {
                try Data().write(to: cancelGate.deletingLastPathComponent().appendingPathComponent("fixture-progress"))
                for _ in 0..<200 where cancelling.activeJob?.state != "cancelling" {
                    try await Task.sleep(for: .milliseconds(25))
                }
            } else { cancelling.cancel() }
            let reportedCancellationSaveFailure = cancelling.storageError != nil && cancelling.activeJob?.state == "cancelling"
            try fm.removeItem(at: cancellingHistory)
            try fm.moveItem(at: cancellingBackup, to: cancellingHistory)
            if failProgressSave { try Data().write(to: cancelGate) }
            do { _ = try await cancellable.value; throw NativeFailure(message: "Cancelled active worker published its image") }
            catch is CancellationError {}
            let saved = try JSONDecoder().decode([NativeJob].self, from: Data(contentsOf: cancellingHistory))
            try check(reportedCancellationSaveFailure && saved.first(where: { $0.id == cancellingJob.id })?.state == "cancelled" &&
                      !fm.fileExists(atPath: cancellingRequest.output), "Active cancellation was not durably recovered after a failed save")
            let admissionRestored = cancelling.storageError == nil
            if !admissionRestored {
                // Settle the waiting caller even when the regression fails.
                if let pendingJob = cancelling.jobs.first(where: { $0.state == "queued" }) { try cancelling.cancelGeneration(pendingJob.id) }
                _ = try? await next.value
            }
            try check(admissionRestored,
                      "Durable cancellation did not reopen the queue (active in queue: \(activeStartedInQueue), failed progress save: \(failProgressSave))")
            let (_, nextGate) = try await waitForGatedWorker(cancelling)
            if failProgressSave {
                try Data().write(to: nextGate.deletingLastPathComponent().appendingPathComponent("fixture-progress"))
            }
            try Data().write(to: nextGate)
            let nextResult = try await next.value
            try check(nextResult.state == "succeeded" && nextResult.id != cancellingJob.id,
                      "A recovered queue could not complete the waiting caller's job")
        }
        print("PASS: durable active cancellation clears transient cancellation and progress save errors and resumes waiting callers")

        let terminalCancel = NativeJobStore(directory: root.appendingPathComponent("terminal-cancellation-save-retry"),
            workerExecutable: try worker("gated-cancel"))
        let terminalRequest = request(terminalCancel)
        let cancelledWork = Task { try await terminalCancel.generateInQueue(modelURL: root, request: terminalRequest,
            streamingRequest: NativeRequestV2(legacy: terminalRequest, targetBytes: 10 << 30)) }
        let (terminalJob, terminalGate) = try await waitForGatedWorker(terminalCancel)
        var remaining = terminalRequest
        remaining.output = terminalCancel.directory.appendingPathComponent("outputs/remaining.png").path
        let remainingRequest = remaining
        let remainingWork = Task { try await terminalCancel.generateInQueue(modelURL: root, request: remainingRequest,
            streamingRequest: NativeRequestV2(legacy: remainingRequest, targetBytes: 10 << 30)) }
        for _ in 0..<200 where !terminalCancel.hasQueuedGeneration { try await Task.sleep(for: .milliseconds(25)) }
        guard let remainingID = terminalCancel.jobs.first(where: { $0.state == "queued" })?.id else {
            throw NativeFailure(message: "Waiting caller did not enter terminal cancellation fixture")
        }
        let terminalHistory = terminalCancel.directory.appendingPathComponent("jobs.json")
        let recordedJobs = { try JSONDecoder().decode([NativeJob].self, from: Data(contentsOf: terminalHistory)) }
        defer { try? fm.setAttributes([.immutable: false], ofItemAtPath: terminalHistory.path) }
        try terminalCancel.cancelGeneration(terminalJob.id)
        let durableCancellation = try recordedJobs().first(where: { $0.id == terminalJob.id })
        try check(durableCancellation?.state == "cancelling" && durableCancellation?.publicWorker?.cancellationRequested == true,
                  "Cancellation was not committed before the terminal save fault")
        try fm.setAttributes([.immutable: true], ofItemAtPath: terminalHistory.path)
        try Data().write(to: terminalGate)
        let cancellationFailed = await cancelledWork.result
        let whileLocked = try recordedJobs().first(where: { $0.id == terminalJob.id })
        if case .success = cancellationFailed { throw NativeFailure(message: "Cancelled worker completed successfully") }
        try check(whileLocked?.state == "cancelling" && terminalCancel.activeJob == nil &&
                  terminalCancel.jobs.first(where: { $0.id == terminalJob.id })?.supervisedWorker?.exitConfirmed == true &&
                  !fm.fileExists(atPath: terminalRequest.output), "Fixture did not stop its worker while the terminal save remained blocked")
        await terminalCancel.refreshWorkerCleanup()
        let stayedFenced = terminalCancel.workerCleanupPending && terminalCancel.storageError != nil &&
            terminalCancel.jobs.first(where: { $0.id == terminalJob.id })?.state == "cleanup_pending" &&
            terminalCancel.jobs.first(where: { $0.id == remainingID })?.state == "queued"
        try fm.setAttributes([.immutable: false], ofItemAtPath: terminalHistory.path)
        await terminalCancel.refreshWorkerCleanup()
        let durableStop = try recordedJobs().first(where: { $0.id == terminalJob.id })
        let resumedAfterStop = terminalCancel.storageError == nil && durableStop?.state == "cancelled" && durableStop?.phase == "cancelled"
        if !resumedAfterStop {
            try? terminalCancel.cancelGeneration(remainingID)
            _ = await remainingWork.result
        }
        try check(stayedFenced && resumedAfterStop,
                  "Restored storage could not finish the cancelled worker's terminal save in the same session")
        let (resumedJob, resumedGate) = try await waitForGatedWorker(terminalCancel)
        try Data().write(to: resumedGate)
        let resumedResult = try await remainingWork.value
        try check(resumedJob.id == remainingID && resumedResult.state == "succeeded",
                  "A failed cancellation terminal save discarded an unaffected queued caller")
        print("PASS: a cancelled worker can save its terminal state after confirmed exit and resume queued work")

        let live = NativeJobStore(directory: root.appendingPathComponent("live"), workerExecutable: try worker("hang"))
        let recoveryAPI = LocalAPIController(directory: root.appendingPathComponent("shared-recovery-api"), httpPort: 0)
        defer { recoveryAPI.stop() }
        let original = request(live)
        let task = Task { try await live.generate(modelURL: root, request: original, streamingRequest: NativeRequestV2(legacy: original, targetBytes: 10 << 30)) }
        var restored: NativeJobStore?
        var recoveryFailure: Error?
        var previousWorkerID: UUID?
        do {
            for _ in 0..<400 {
                if let job = live.activeJob, let reference = job.publicWorker, fm.fileExists(atPath: reference.stagedOutput) {
                    previousWorkerID = job.id; break
                }
                try await Task.sleep(for: .milliseconds(25))
            }
            guard let previousWorkerID else { throw NativeFailure(message: "Fake worker never wrote partial output") }
            var dependentRequest = original
            dependentRequest.output = live.directory.appendingPathComponent("outputs/dependent.png").path
            let dependent = NativeJob(id: UUID(), createdAt: Date(), request: dependentRequest, state: "queued", phase: "queued",
                completed: 0, total: 1, elapsed: 0, webOrigin: WebJobOrigin(deviceID: UUID(), requestID: UUID(), digest: "fixture",
                    mediaIDs: [previousWorkerID], template: nil, afterJob: previousWorkerID))
            try live.enqueueGenerationJobs([dependent])
            let reopened = NativeJobStore(directory: live.directory)
            restored = reopened
            // The original store is still alive only to drive the fake worker to exit.
            try live.cancelGeneration(dependent.id)
            try check(reopened.busy && reopened.workerCleanupPending &&
                      reopened.jobs.first(where: { $0.id == previousWorkerID })?.state == "cleanup_pending",
                      "Live worker was marked interrupted on restore")
            try check(reopened.jobs.first(where: { $0.id == dependent.id })?.state == "interrupted" && !reopened.hasQueuedGeneration,
                      "Restart left a dependent job admitted before its parent result was confirmed")
            await reopened.refreshWorkerCleanup()
            try check(reopened.busy, "Live worker released admission")
            await recoveryAPI.startShared(store: reopened)
            try check(recoveryAPI.running && recoveryAPI.shared, "Could not start the shared HTTP recovery fixture")
            let pendingHealth = try await sharedHealth(recoveryAPI)
            await recoveryAPI.refresh()
            try check(pendingHealth["active_job"] as? String == previousWorkerID.uuidString &&
                      pendingHealth["external_worker_active"] as? Bool == true &&
                      recoveryAPI.activeJob == previousWorkerID.uuidString && recoveryAPI.externalWorkerActive,
                      "Shared API reported idle while a recovered worker still fenced the queue")
            do { _ = try await reopened.generate(modelURL: root, request: original); throw NativeFailure(message: "Recovery admitted a new job") }
            catch { try check(reopened.jobs.count == 2, "Blocked recovery created another job") }
        } catch { recoveryFailure = error }
        live.cancel()
        do { _ = try await task.value; throw NativeFailure(message: "Cancelled fake worker succeeded") }
        catch is CancellationError {}
        if let recoveryFailure { throw recoveryFailure }
        guard let restored, let previousWorkerID else { throw NativeFailure(message: "Missing recovered worker") }
        try check(live.jobs.first { $0.id == previousWorkerID }?.state == "cancelled" && !live.busy, "Cancellation did not settle")
        let restoredHistory = restored.directory.appendingPathComponent("jobs.json")
        let restoredBackup = restored.directory.appendingPathComponent("jobs.backup")
        try fm.moveItem(at: restoredHistory, to: restoredBackup)
        try fm.createDirectory(at: restoredHistory, withIntermediateDirectories: false)
        await restored.refreshWorkerCleanup()
        try check(restored.busy && restored.workerCleanupPending && restored.storageError != nil,
                  "Failed recovery save released work before it was durable")
        try fm.removeItem(at: restoredHistory)
        try fm.moveItem(at: restoredBackup, to: restoredHistory)
        await restored.refreshWorkerCleanup()
        try check(!restored.busy && !restored.workerCleanupPending && restored.storageError == nil &&
                  restored.jobs.first(where: { $0.id == previousWorkerID })?.state == "interrupted",
                  "Successful cleanup retry did not remove its storage error and reopen admission")
        let settledHealth = try await sharedHealth(recoveryAPI)
        await recoveryAPI.refresh()
        try check(settledHealth["active_job"] as? String == "" && settledHealth["external_worker_active"] as? Bool == false &&
                  recoveryAPI.activeJob.isEmpty && !recoveryAPI.externalWorkerActive,
                  "Shared API retained the old worker after exit and durable cleanup")
        recoveryAPI.stop()
        print("PASS: shared HTTP health and App status show a recovering worker until cleanup completes")
        let retry = NativeJob(id: UUID(), createdAt: Date(), request: original, state: "queued", phase: "queued",
            completed: 0, total: 1, elapsed: 0)
        try restored.enqueueGenerationJobs([retry])
        try restored.cancelGeneration(retry.id)
        try check(!fm.fileExists(atPath: original.output), "Cancelled worker published output")

        let restartCancellation = NativeJobStore(directory: root.appendingPathComponent("restart-while-cancelling"),
            workerExecutable: try worker("gated-cancel"))
        let stopRequest = request(restartCancellation)
        let stoppingTask = Task { try await restartCancellation.generateInQueue(modelURL: root, request: stopRequest,
            streamingRequest: NativeRequestV2(legacy: stopRequest, targetBytes: 10 << 30)) }
        let (stoppingJob, stopGate) = try await waitForGatedWorker(restartCancellation)
        let stopHistory = restartCancellation.directory.appendingPathComponent("jobs.json")
        try restartCancellation.cancelGeneration(stoppingJob.id)
        var recordedStop = try JSONDecoder().decode([NativeJob].self, from: Data(contentsOf: stopHistory))
        try check(recordedStop.first?.id == stoppingJob.id && recordedStop.first?.state == "cancelling" &&
                  recordedStop.first?.publicWorker?.cancellationRequested == true,
                  "The stop request was not saved before restart")
        // An existing history may record only the cancelling state at the first restart.
        recordedStop[0].publicWorker?.cancellationRequested = nil
        try JSONEncoder().encode(recordedStop).write(to: stopHistory, options: .atomic)
        let firstReopen = NativeJobStore(directory: restartCancellation.directory)
        let secondReopen = NativeJobStore(directory: restartCancellation.directory)
        let pendingStop = try Data(contentsOf: stopHistory)
        try check(firstReopen.workerCleanupPending && secondReopen.workerCleanupPending &&
                  secondReopen.jobs.first?.state == "cleanup_pending", "Restart admitted work before the cancelled worker exited")
        await secondReopen.refreshWorkerCleanup()
        try check(secondReopen.busy, "Worker still winding down released the queue")
        try Data().write(to: stopGate)
        do { _ = try await stoppingTask.value; throw NativeFailure(message: "Stopping worker unexpectedly published") }
        catch is CancellationError {}
        // The original store exists only to drive the child to exit, so restore the last restart checkpoint.
        try pendingStop.write(to: stopHistory, options: .atomic)
        await secondReopen.refreshWorkerCleanup()
        let finalStop = NativeJobStore(directory: restartCancellation.directory)
        try check(!secondReopen.busy && !secondReopen.workerCleanupPending &&
                  finalStop.jobs.first?.id == stoppingJob.id && finalStop.jobs.first?.state == "cancelled" &&
                  finalStop.jobs.first?.phase == "cancelled" && !fm.fileExists(atPath: stopRequest.output),
                  "A durably requested cancellation became interrupted after the worker exited and the App reopened")
        print("PASS: repeat App restart preserves requested cancellation until the worker exits")

        let embeddedRecovery = root.appendingPathComponent("restart-embedded-cancellation")
        let embeddedHistory = embeddedRecovery.appendingPathComponent("jobs.json")
        try fm.createDirectory(at: embeddedRecovery, withIntermediateDirectories: true)
        var embedded = NativeRequest(prompt: "embedded fixture", output: embeddedRecovery.appendingPathComponent("upscaled.png").path)
        embedded.model = "real-esrgan-x2plus"; embedded.operation = "image.upscale"
        var stagedVideo = NativeRequest(prompt: "worker fixture", output: embeddedRecovery.appendingPathComponent("staged.mp4").path)
        stagedVideo.model = "ltx-2.5-distilled"; stagedVideo.operation = "video.generate"
        stagedVideo.width = 64; stagedVideo.height = 64; stagedVideo.frames = 9
        stagedVideo.residency = "component_staged"
        var streamingVideo = stagedVideo
        streamingVideo.output = embeddedRecovery.appendingPathComponent("streamed.mp4").path
        streamingVideo.residency = "streamed"
        func savedCancellation(_ request: NativeRequest, state: String = "cancelling",
                               intent: NativeRequestV2? = nil) throws -> NativeJob {
            let requestJSON = String(decoding: try JSONEncoder().encode(request), as: UTF8.self)
            let streamingJSON = try intent.map { String(decoding: try JSONEncoder().encode($0), as: UTF8.self) }
            return NativeJob(id: UUID(), createdAt: Date(), request: request, state: state, phase: "prepare",
                completed: 0, total: 1, elapsed: 0, publicStreamingIntentJSON: streamingJSON, automationRequestJSON: requestJSON)
        }
        let cancelledEmbedded = try savedCancellation(embedded)
        let interruptedEmbedded = try savedCancellation(embedded, state: "running")
        let unconfirmedVideos = [try savedCancellation(stagedVideo),
                                 try savedCancellation(streamingVideo, intent: NativeRequestV2(legacy: streamingVideo, targetBytes: 8 << 30))]
        try JSONEncoder().encode([cancelledEmbedded, interruptedEmbedded] + unconfirmedVideos).write(to: embeddedHistory)
        let reopenedEmbedded = NativeJobStore(directory: embeddedRecovery)
        let interruptedIDs = Set([interruptedEmbedded.id] + unconfirmedVideos.map(\.id))
        try check(Set(reopenedEmbedded.jobs.filter { $0.state == "interrupted" }.map(\.id)).isSuperset(of: interruptedIDs),
                  "Recovery claimed a cancellation that had not been requested or a worker exit that was not confirmed")
        let cancellationStatus = try await LocalAPIQueue(store: reopenedEmbedded).call(["action": "status", "id": cancelledEmbedded.id.uuidString])
        try check(!reopenedEmbedded.busy && cancellationStatus["state"] as? String == "cancelled" && cancellationStatus["result"] == nil,
                  "A persisted embedded cancellation reopened as interrupted")
        let persistedEmbedded = try JSONDecoder().decode([NativeJob].self, from: Data(contentsOf: embeddedHistory))
        let secondEmbedded = NativeJobStore(directory: embeddedRecovery)
        try check(persistedEmbedded.first(where: { $0.id == cancelledEmbedded.id })?.phase == "cancelled" &&
                  secondEmbedded.jobs.first(where: { $0.id == cancelledEmbedded.id })?.state == "cancelled" &&
                  !fm.fileExists(atPath: embedded.output), "Recovered embedded cancellation was not durable")
        print("PASS: embedded cancellation survives repeated App restart and is visible to the shared API")

        for (mode, started, exitConfirmed) in [("never-started", false, false), ("unknown-launch", true, false),
                                                ("confirmed-exit", true, true)] {
            let folder = root.appendingPathComponent(mode)
            try fm.createDirectory(at: folder.appendingPathComponent("outputs"), withIntermediateDirectories: true)
            var pendingRequest = NativeRequest(prompt: "pending", output: folder.appendingPathComponent("outputs/final.png").path)
            pendingRequest.model = "z-image-turbo"
            let staging = folder.appendingPathComponent("outputs/.tc-image-staging-\(UUID())")
            try fm.createDirectory(at: staging, withIntermediateDirectories: false)
            let stagedOutput = staging.appendingPathComponent("output.png")
            try png.write(to: stagedOutput)
            let reference = PublicImageWorker.Reference(requestID: UUID(), requestDigest: String(repeating: "a", count: 64),
                runtimeFingerprint: NativeEngine.runtimeBuildIdentity(), stagedOutput: stagedOutput.path,
                started: started, exitConfirmed: exitConfirmed)
            let job = NativeJob(id: UUID(), createdAt: Date(), request: pendingRequest,
                state: exitConfirmed ? "running" : "preparing", phase: "prepare",
                completed: 0, total: 1, elapsed: 0, publicWorker: reference)
            try JSONEncoder().encode([job]).write(to: folder.appendingPathComponent("jobs.json"))
            let recovered = NativeJobStore(directory: folder)
            let waitingForExit = started && !exitConfirmed
            try check(recovered.busy == waitingForExit && recovered.workerCleanupPending == waitingForExit,
                      "Worker startup recovery state misclassified: \(mode)")
            try check(recovered.jobs[0].state == (waitingForExit ? "cleanup_pending" : "interrupted"),
                      "Worker startup recovery stored the wrong job state: \(mode)")
            await recovered.refreshWorkerCleanup()
            try check(recovered.busy == waitingForExit, "Unknown journal unblocked on refresh")
            try check(fm.fileExists(atPath: staging.path) == waitingForExit, "Unsafe or missing staging cleanup: \(mode)")
            try check(!fm.fileExists(atPath: pendingRequest.output), "Recovery published an unverified worker image: \(mode)")
        }
        print("PASS: restart cleans staged pictures after confirmed worker exit and preserves unconfirmed staging")

        let startupFolder = root.appendingPathComponent("startup-history-save-recovery")
        try fm.createDirectory(at: startupFolder.appendingPathComponent("outputs"), withIntermediateDirectories: true)
        let startupHistory = startupFolder.appendingPathComponent("jobs.json")
        let interruptedRequest = NativeRequest(prompt: "Previously running", output: startupFolder.appendingPathComponent("outputs/interrupted.png").path)
        let interrupted = NativeJob(id: UUID(), createdAt: Date(), request: interruptedRequest,
            state: "running", phase: "denoise", completed: 1, total: 4, elapsed: 1)
        let startupBytes = try JSONEncoder().encode([interrupted])
        try startupBytes.write(to: startupHistory)
        try fm.setAttributes([.immutable: true], ofItemAtPath: startupHistory.path)
        defer { try? fm.setAttributes([.immutable: false], ofItemAtPath: startupHistory.path) }
        let startup = NativeJobStore(directory: startupFolder, workerExecutable: try worker("success"))
        try check(startup.jobs.first?.id == interrupted.id && startup.jobs.first?.state == "interrupted" &&
                  startup.busy && startup.workerCleanupPending && startup.storageError != nil,
                  "Startup did not recover readable history or blocked admission incorrectly after its write failed")
        await startup.refreshWorkerCleanup()
        let lockedHistory = try Data(contentsOf: startupHistory)
        try check(startup.busy && startup.workerCleanupPending && lockedHistory == startupBytes,
                  "Unwritable history changed or let new work run before startup recovery was saved")
        try fm.setAttributes([.immutable: false], ofItemAtPath: startupHistory.path)
        await startup.refreshWorkerCleanup()
        try check(!startup.busy && !startup.workerCleanupPending && startup.storageError == nil,
                  "Readable startup history could not retry its interrupted save after disk recovery")
        let persistedStartup = try JSONDecoder().decode([NativeJob].self, from: Data(contentsOf: startupHistory))
        try check(persistedStartup.count == 1 && persistedStartup.first?.id == interrupted.id && persistedStartup.first?.state == "interrupted",
                  "Startup retry did not save the original task with its interrupted state")
        let nextStartupRequest = request(startup)
        let nextStartupJob = try await startup.generateInQueue(modelURL: root, request: nextStartupRequest,
            streamingRequest: NativeRequestV2(legacy: nextStartupRequest, targetBytes: 10 << 30))
        try check(nextStartupJob.state == "succeeded", "Startup retry left the generation queue unusable")
        print("PASS: readable history recovers a failed startup save in the same App session and accepts a new job")

        let cleanupRoot = root.appendingPathComponent("locked-worker-stage-recovery")
        func lockedWorkerStage(_ name: String) throws -> (job: NativeJob, stage: URL, temporary: URL) {
            let output = cleanupRoot.appendingPathComponent("outputs/\(name).png")
            let stage = output.deletingLastPathComponent().appendingPathComponent(".tc-image-staging-\(UUID())")
            let temporary = stage.appendingPathComponent("output.png")
            try fm.createDirectory(at: stage, withIntermediateDirectories: true)
            try png.write(to: temporary)
            let reference = PublicImageWorker.Reference(requestID: UUID(), requestDigest: String(repeating: "a", count: 64),
                runtimeFingerprint: NativeEngine.runtimeBuildIdentity(), stagedOutput: temporary.path, started: true, exitConfirmed: true)
            let job = NativeJob(id: UUID(), createdAt: Date(), request: NativeRequest(prompt: "Worker already exited", output: output.path),
                state: "running", phase: "denoise", completed: 1, total: 4, elapsed: 1, publicWorker: reference)
            return (job, stage, temporary)
        }
        let earlier = try lockedWorkerStage("earlier")
        let later = try lockedWorkerStage("later")
        let cleanupHistory = cleanupRoot.appendingPathComponent("jobs.json")
        try JSONEncoder().encode([earlier.job, later.job]).write(to: cleanupHistory)
        defer {
            for item in [earlier, later] { try? fm.setAttributes([.immutable: false], ofItemAtPath: item.temporary.path) }
        }
        for item in [earlier, later] { try fm.setAttributes([.immutable: true], ofItemAtPath: item.temporary.path) }
        let cleanup = NativeJobStore(directory: cleanupRoot, workerExecutable: try worker("success"))
        try check(cleanup.jobs.map(\.id) == [earlier.job.id, later.job.id] &&
                  cleanup.jobs.allSatisfy { $0.state == "cleanup_pending" && $0.supervisedWorker?.exitConfirmed == true } &&
                  cleanup.busy && cleanup.workerCleanupPending && cleanup.storageError != nil,
                  "Reopening did not fence work while confirmed workers' staging files could not be removed")
        let cleanupAPI = LocalAPIController(directory: cleanup.directory, httpPort: 0)
        defer { cleanupAPI.stop() }
        await cleanupAPI.startShared(store: cleanup)
        let lockedCleanupHealth = try await sharedHealth(cleanupAPI)
        await cleanup.refreshWorkerCleanup()
        let lockedStageBytes = try [earlier, later].map { try Data(contentsOf: $0.temporary) }
        try check(lockedStageBytes == [png, png] && cleanup.busy, "Locked staging bytes changed or the queue reopened early")
        try fm.setAttributes([.immutable: false], ofItemAtPath: later.temporary.path)
        await cleanup.refreshWorkerCleanup()
        let partiallyCleaned = try JSONDecoder().decode([NativeJob].self, from: Data(contentsOf: cleanupHistory))
        try check(partiallyCleaned.map(\.id) == [earlier.job.id, later.job.id] &&
                  partiallyCleaned.map(\.state) == ["cleanup_pending", "interrupted"] &&
                  fm.fileExists(atPath: earlier.temporary.path) && !fm.fileExists(atPath: later.stage.path) &&
                  cleanup.busy && cleanup.workerCleanupPending && cleanup.storageError != nil,
                  "An unrelated locked stage prevented saving cleanup of a later unlocked worker")
        let partialCleanupHealth = try await sharedHealth(cleanupAPI)
        try fm.setAttributes([.immutable: false], ofItemAtPath: earlier.temporary.path)
        await cleanup.refreshWorkerCleanup()
        try check(!cleanup.busy && !cleanup.workerCleanupPending && cleanup.storageError == nil,
                  "Unlocked staging could not be cleaned in the same App session after startup")
        let clearedCleanupHealth = try await sharedHealth(cleanupAPI)
        try check([lockedCleanupHealth, partialCleanupHealth].allSatisfy {
            $0["active_job"] as? String == earlier.job.id.uuidString && $0["external_worker_active"] as? Bool == false
        } && clearedCleanupHealth["active_job"] as? String == "" && clearedCleanupHealth["external_worker_active"] as? Bool == false,
                  "Shared API reported idle before cleanup of an exited worker finished")
        cleanupAPI.stop()
        let cleaned = NativeJobStore(directory: cleanupRoot)
        try check(cleaned.jobs.map(\.id) == [earlier.job.id, later.job.id] && cleaned.jobs.allSatisfy { $0.state == "interrupted" } &&
                  [earlier, later].allSatisfy { !fm.fileExists(atPath: $0.stage.path) && !fm.fileExists(atPath: $0.job.request.output) },
                  "Retry did not remove staging and save the original interrupted jobs")
        let nextCleanupRequest = request(cleanup)
        let nextCleanupJob = try await cleanup.generateInQueue(modelURL: root, request: nextCleanupRequest,
            streamingRequest: NativeRequestV2(legacy: nextCleanupRequest, targetBytes: 10 << 30))
        try check(nextCleanupJob.state == "succeeded", "Successful worker cleanup retry did not restore admission")
        print("PASS: cleanup retries save each job independently while other staging remains locked")

        let corrupt = root.appendingPathComponent("corrupt-history")
        try fm.createDirectory(at: corrupt, withIntermediateDirectories: true)
        let bytes = Data("broken history".utf8)
        try bytes.write(to: corrupt.appendingPathComponent("jobs.json"))
        let unreadable = NativeJobStore(directory: corrupt)
        try check(unreadable.busy && unreadable.workerCleanupPending && unreadable.storageError != nil, "Unreadable history admitted GPU work")
        await unreadable.refreshWorkerCleanup()
        let preserved = try Data(contentsOf: corrupt.appendingPathComponent("jobs.json"))
        try check(unreadable.busy && preserved == bytes, "Recovery overwrote unreadable history")
        try archiveBytes.write(to: corrupt.appendingPathComponent("retained-results.json"))
        let bothUnreadable = NativeJobStore(directory: corrupt)
        try check(bothUnreadable.storageError == unreadable.storageError && bothUnreadable.retainedResultsError != nil,
                  "Unreadable retained results masked the primary history error")
        print("PASS: public image worker success/mismatched ID/hash/PNG rejection, cancel, live/unknown/unstarted worker recovery and unreadable-history admission (fake worker)")
    }
}
