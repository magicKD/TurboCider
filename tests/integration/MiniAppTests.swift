import AppKit
import Foundation
import WebKit

private actor MaterialFixture {
    let webp: Data
    let png: Data
    private(set) var requests: [URL] = []
    private var failsFull = false
    private var delaysFull = false

    init(webp: Data, png: Data) { self.webp = webp; self.png = png }
    func failFullImages(_ enabled: Bool) { failsFull = enabled }
    func delayFullImages(_ enabled: Bool) { delaysFull = enabled }

    private var catalogs: [String: Data] {
        [
            "poses": Data(#"""
            [
              {"id":"full_single_P020","no":"P020","zh":"站姿示例","line":"全身","cat":"站姿","angles":[
                {"zh":"正面","en":"front","t":"p/t/front.webp","i":"p/i/front.webp"},
                {"zh":"斜侧","en":"three-quarter","t":"p/t/diag.webp","i":"p/i/diag.webp"}]},
              {"id":"unsafe","zh":"不读取","angles":[{"t":"https://example.invalid/thumbnail.webp","i":"p/i/front.webp"}]}
            ]
            """#.utf8),
            "depths": Data(#"""
            {"items":[{"id":"full_single_P020","pack":"gia-depth","zh":"站姿示例","angles":[
                {"zh":"正面","t":"https://pwimg.0vo.pro/d/thumbs/front.jpg","i":"https://pwimg.0vo.pro/d/img/front.png"},
                {"zh":"斜侧","t":"https://pwimg.0vo.pro/d/thumbs/diag.jpg","i":"https://pwimg.0vo.pro/d/img/diag.png"}]}]}
            """#.utf8),
            "portraits": Data(#"""
            [{"id":"f71f980dde3","ti":"短发 · 正脸","sec":"正脸","t":"r/t/face.webp","i":"r/m/face.webp"}]
            """#.utf8),
            "costumes": Data(#"""
            [{"id":"SPR-0001","ti":"牛仔套装","cat":"春季","t":"c/t/coat.webp","i":"c/i/coat.webp"}]
            """#.utf8),
            "hair": Data(#"""
            [{"id":"H001","ti":"长发","t":"https://charadb-2fi.pages.dev/thumb/H001.webp","i":"https://charadb-2fi.pages.dev/img/H001.jpg"}]
            """#.utf8),
            "dynasties": Data(#"""
            [{"id":"C001","ti":"历代服饰","angles":[
              {"zh":"正面","t":"y/t/c001-front.webp","i":"y/i/c001-front.webp"},
              {"zh":"斜侧","t":"y/t/c001-diag.webp","i":"y/i/c001-diag.webp"}]}]
            """#.utf8)
        ]
    }

    func read(_ url: URL, limit: Int) async throws -> Data {
        requests.append(url)
        try assertSource(url)
        let files = Dictionary(uniqueKeysWithValues: catalogs.map { label, body in
            ("\(label).\(PeopleMaterialSources.sha256(body).prefix(10)).json", body)
        })
        let script = Data(files.keys.sorted().map { "'/assets/\($0)'" }.joined(separator: ",").utf8)
        let scriptName = "app.\(PeopleMaterialSources.sha256(script).prefix(10)).js"
        if url == PeopleMaterialSources.posewear { return Data("<script src=\"/assets/\(scriptName)\"></script>".utf8) }
        if url.lastPathComponent == scriptName { return script }
        if let data = files[url.lastPathComponent] { return data }
        if url.path.contains("/y/i/") {
            if failsFull { throw PeopleStudioMaterials.Failure.http(503) }
            if delaysFull { try await Task.sleep(for: .seconds(2)) }
        }
        if ["webp", "jpg"].contains(url.pathExtension) { return webp }
        if url.pathExtension == "png" { return png }
        throw PeopleStudioMaterials.Failure.http(503)
    }

    private func assertSource(_ url: URL) throws {
        if !PeopleMaterialSources.allows(url) { throw PeopleStudioMaterials.Failure.invalidSource }
    }

}

@main
@MainActor
struct MiniAppTests {
    struct Check: LocalizedError {
        let errorDescription: String?
        init(_ message: String) { errorDescription = message }
    }

    static func require(_ value: Bool, _ message: String) throws {
        if !value { throw Check(message) }
    }

    static func rejected(_ code: String, _ work: () async throws -> Any) async throws {
        do { _ = try await work() }
        catch let failure as MiniAppRuntime.Failure {
            try require(failure.code == code, "Expected \(code), got \(failure.code): \(failure.message)")
            return
        }
        throw Check("Expected rejection: \(code)")
    }

    static func main() async {
        do { try await run() }
        catch {
            FileHandle.standardError.write(Data((error.localizedDescription + "\n").utf8))
            exit(1)
        }
    }

    static func run() async throws {
        let args = CommandLine.arguments
        guard args.count == 3 else { throw Check("Supply built-in app directory and example .tcapp.") }
        try testCanvasGeometry()
        _ = NSApplication.shared
        let directory = FileManager.default.temporaryDirectory.appendingPathComponent("TurboCiderMiniAppsTests-\(UUID())")
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: false)
        defer { try? FileManager.default.removeItem(at: directory) }
        setenv("TURBOCIDER_MODEL_LIBRARY", directory.appendingPathComponent("model-library").path, 1)
        let store = NativeJobStore(directory: directory)
        let studio = StudioState(directory: directory)
        let root = URL(fileURLWithPath: args[1], isDirectory: true).standardizedFileURL
        let liveMaterials = ProcessInfo.processInfo.environment["TURBOCIDER_TEST_LIVE_PEOPLE_MATERIALS"] == "1"
        let fixture = try MaterialFixture(webp: Data(contentsOf: root.appendingPathComponent("samples/demo-pose-front.webp")),
                                          png: Data(contentsOf: root.appendingPathComponent("samples/expr.png")))
        let materialRoot = directory.appendingPathComponent("test-materials")
        let materials: PeopleStudioMaterials
        if liveMaterials { materials = PeopleStudioMaterials(root: materialRoot) }
        else { materials = PeopleStudioMaterials(root: materialRoot, reader: { try await fixture.read($0, limit: $1) }) }
        let runtime = MiniAppRuntime(store: store, studio: studio, builtIn: root, materials: materials)
        guard let official = runtime.package(MiniAppPackage.officialID) else { throw Check(runtime.message ?? "Missing bundled application") }
        let example = try MiniAppPackage(source: URL(fileURLWithPath: args[2]))
        try require(official.builtIn && !example.builtIn && official.digest.count == 64, "Package trust and identity")
        try await testLibraryPicker(root: root, directory: directory.appendingPathComponent("library-picker"), example: example)
        try require(!MiniAppPackage.validPath("../asset.png") && !MiniAppPackage.validPath("a/%2E%2E") &&
                    !MiniAppPackage.validPath("a//b") && MiniAppPackage.validPath("assets/one.png"), "Package path guard")
        try runtime.install(example)
        let packageDirectory = directory.appendingPathComponent("mini-apps/packages")
        let note = Data("unrelated directory entry".utf8)
        let invalidArchive = Data("invalid archive".utf8)
        for index in 0..<33 {
            try note.write(to: packageDirectory.appendingPathComponent("00-note-\(index).txt"))
            try invalidArchive.write(to: packageDirectory.appendingPathComponent("01-corrupt-\(index).tcapp"))
        }
        let repeated = MiniAppRuntime(store: store, studio: studio, builtIn: root)
        try require(repeated.package(example.id)?.digest == example.digest,
                    "Unrelated files and damaged archives hid a valid installed app after restart")
        try require(repeated.packages.count == 2 && repeated.message?.contains("未能载入") == true &&
                    (try Data(contentsOf: packageDirectory.appendingPathComponent("00-note-0.txt"))) == note &&
                    (try Data(contentsOf: packageDirectory.appendingPathComponent("01-corrupt-0.tcapp"))) == invalidArchive,
                    "App inventory removed outside files or suppressed a damaged archive")
        let modelPath = ProcessInfo.processInfo.environment["TURBOCIDER_MINI_APP_TEST_MODEL"]
        if let modelPath { studio.draft.modelPaths[Qwen21Installation.modelID] = modelPath }
        else {
            let fake = directory.appendingPathComponent("metadata-only-qwen")
            for path in ["diffusion_models/qwen_image_2.1_turbo_int8_convrot.safetensors",
                         "text_encoders/qwen3vl_8b_int8_convrot.safetensors", "vae/qwen_image_2.1_vae_bf16.safetensors",
                         "processor/tokenizer.json"] {
                let url = fake.appendingPathComponent(path)
                try FileManager.default.createDirectory(at: url.deletingLastPathComponent(), withIntermediateDirectories: true)
                if path.hasPrefix("text_encoders/") {
                    let source = directory.appendingPathComponent("planning-encoder.safetensors")
                    try Data("planning fixture".utf8).write(to: source)
                    try FileManager.default.createSymbolicLink(at: url, withDestinationURL: source)
                } else {
                    try Data("planning fixture".utf8).write(to: url)
                }
            }
            studio.draft.modelPaths[Qwen21Installation.modelID] = fake.path
            if #available(macOS 26.4, *) {
                try testPeopleStreaming(fake)
            }
        }
        let image = try await runtime.call("media.bundled", payload: ["path": "samples/demo-person.webp"], app: official) as! [String: Any]
        let again = try await runtime.call("media.bundled", payload: ["path": "samples/demo-person.webp"], app: official) as! [String: Any]
        try require(image["id"] as? String == again["id"] as? String, "Bundled material identity is stable")
        try await rejected("mediaNotFound") {
            try await runtime.call("media.get", payload: ["id": image["id"]!], app: example)
        }
        try await rejected("permissionDenied") {
            try await runtime.call("adapters.list", payload: [:], app: example)
        }
        let imageBytes = official.files["samples/demo-person.webp"]!.base64EncodedString()
        let exampleImage = try await runtime.call("media.import", payload: ["data": imageBytes, "name": "Example.webp"], app: example) as! [String: Any]
        try require(exampleImage["id"] as? String != image["id"] as? String, "Imported media has an application-owned identifier")
        _ = try await runtime.call("storage.set", payload: ["key": "test", "value": "official"], app: official)
        let other = try await runtime.call("storage.get", payload: ["key": "test"], app: example)
        try require(other is NSNull, "Storage is scoped")
        try await rejected("invalidRequest") {
            try await runtime.call("storage.get", payload: ["key": "../other"], app: example)
        }
        try await rejected("jobNotFound") {
            try await runtime.call("jobs.get", payload: ["id": UUID().uuidString], app: example)
        }

        let (officialHost, officialView) = try await open(official, runtime)
        let (exampleHost, exampleView) = try await open(example, runtime)
        defer { officialHost.disconnect(officialView); exampleHost.disconnect(exampleView) }
        let bridge = try await officialView.callAsyncJavaScript("""
            const blocked = await fetch('http://127.0.0.1:8765/').then(() => false, () => true);
            await new Promise(resolve => setTimeout(resolve, 25));
            return {
              media: await fetch('samples/demo-person.webp').then(r => r.ok && r.headers.get('Content-Type') === 'image/webp'),
              context: (await TurboCider.call('handshake')).appID,
              preference: TurboCiderStorage.test,
              isolated: await fetch('tcapp://dev.turbocider.image-sample/index.html').then(r => !r.ok, () => true),
              networkBlocked: blocked && miniAppTestErrors.some(error => error.startsWith('connect-src: http://127.0.0.1')),
              ui: !!window.WB && !!window.APP && !!window.HIS,
              scripts: [typeof PeopleStudioNative, typeof PoseWearCatalog, typeof APP, typeof WB, typeof HIS],
              scriptErrors: window.miniAppTestErrors
            };
            """, arguments: [:], in: nil, contentWorld: .page) as? [String: Any] ?? [:]
        try require(bridge["context"] as? String == official.id, "WebKit bridge cannot read the app origin: \(bridge)")
        try require(bridge["media"] as? Bool == true && bridge["ui"] as? Bool == true, "Built-in WebKit assets and UI did not load: \(bridge)")
        try require(bridge["preference"] as? String == "official" && bridge["isolated"] as? Bool == true &&
                    bridge["networkBlocked"] as? Bool == true, "WebKit isolation and storage: \(bridge)")
        try await testStorageAcrossReload(officialView, runtime: runtime, app: official)
        let separate = try await exampleView.callAsyncJavaScript("""
            try { await TurboCider.media.get(id); return 'leaked'; }
            catch (error) { return error.code; }
            """, arguments: ["id": image["id"]!], in: nil, contentWorld: .page)
        try require(separate as? String == "mediaNotFound", "Foreign media must not cross WebView scopes")
        let libraryAccess = try await exampleView.callAsyncJavaScript("""
            try { await TurboCider.media.pickFromLibrary(); return 'leaked'; }
            catch (error) { return error.code; }
            """, arguments: [:], in: nil, contentWorld: .page)
        try require(libraryAccess as? String == "permissionDenied", "Community apps must not open the private media library")
        let flow = try await officialView.callAsyncJavaScript("""
            await Promise.all(PoseWearCatalog.COLLECTIONS.map(tab => APP.load(tab.id)));
            await APP.setTab('studio');
            await WB.setSel({
              portrait: [{k:'r:studio-portrait'}], garment: [{k:'c:studio-costume'}],
              pose: [{k:'p:studio-standing',ai:0}], expr: [],
              extra: []
            });
            const prompt = document.querySelector('#wbPrompt').value;
            return { prompt, assets: [WB._W.persons.length, WB._W.garments.length, WB._W.poses.length],
                     gallery: PoseWearCatalog.COLLECTIONS.length, ready: document.querySelector('#wbGo').disabled === false };
            """, arguments: [:], in: nil, contentWorld: .page) as? [String: Any] ?? [:]
        try require(flow["gallery"] as? Int == 12 && flow["assets"] as? [Int] == [1, 1, 1] &&
                    flow["ready"] as? Bool == true && !(flow["prompt"] as? String ?? "").isEmpty, "Person, outfit and pose should compose: \(flow)")
        if modelPath == nil {
            try await testModelPicker(officialView, runtime: runtime, app: official, example: example,
                                      bundled: root, directory: directory, mediaID: image["id"]!)
        }
        let paired = try await officialView.callAsyncJavaScript("""
            const sketch = APP.ITEMS['p:studio-standing'];
            const match = APP.poseCounterpart(sketch, 1);
            return [match?.item.type, match?.item.angles[match.angle].zh];
            """, arguments: [:], in: nil, contentWorld: .page)
        try require(paired as? [String] == ["depth", "斜侧"], "A pose must pair with the matching depth camera angle")
        try await testMaterials(officialView, exampleView, materials, fixture: fixture, materialRoot: materialRoot, live: liveMaterials)
        let payload: [String: Any] = ["requestID": UUID().uuidString, "workflow": "test.dependency",
            "shots": [
                ["prompt": "Retain the person's identity", "references": [["mediaID": image["id"]!, "role": "person"]]],
                ["prompt": "Change the pose", "references": [["shotIndex": 0, "role": "person"]]]
            ]]
        let stages = try await runtime.call("workflow.plan", payload: payload, app: official) as? [String: Any]
        try require((stages?["jobs"] as? [[String: Any]])?.compactMap { $0["referenceCount"] as? Int } == [1, 1],
                    "Dependent shots must preflight in order")
        let geometry = try await officialView.callAsyncJavaScript("""
            const options = Array.from(document.querySelector('#wbAR').options, option => option.value);
            const plan = await TurboCider.workflow.plan({
              requestID: TurboCider.createRequestID(), workflow: 'test.canvas',
              shots: [{prompt: 'Preserve the original portrait composition', references: [{mediaID,role:'person'}],
                       width: 384, height: 768, referencePixelBudget: 512*512}]
            });
            const shot = plan.jobs[0];
            return {dimensions: [options.includes('1:2'), shot.width, shot.height, shot.referencePixelBudget], residency: shot.residency};
            """, arguments: ["mediaID": image["id"]!], in: nil, contentWorld: .page) as? [String: Any]
        try require((geometry?["dimensions"] as? [NSNumber])?.map(\.intValue) == [1, 384, 768, 512 * 512] &&
                    (modelPath != nil || geometry?["residency"] as? String == "streamed"),
                    "WebKit selection and plan must preserve independent canvas and reference budgets: \(String(describing: geometry))")
        var invalid = payload
        invalid["shots"] = [["prompt": "Forward reference", "references": [["shotIndex": 1, "role": "person"]]]]
        try await rejected("invalidDependency") {
            try await runtime.call("workflow.plan", payload: invalid, app: official)
        }
        if modelPath == nil {
            let queued = UUID(), requestID = UUID()
            let request = NativeRequest(prompt: "queued", output: directory.appendingPathComponent("outputs/queued.png").path)
            try store.enqueueMiniAppJobs([NativeJob(id: queued, createdAt: Date(), request: request, state: "queued", phase: "queued",
                completed: 0, total: 8, elapsed: 0, miniAppOrigin: MiniAppJobOrigin(appID: official.id,
                    appVersion: official.manifest.version, appName: official.manifest.name, workflow: "test.cancel", requestID: requestID,
                    label: nil, references: []))])
            _ = try await runtime.call("jobs.cancel", payload: ["id": queued.uuidString], app: official)
            try require(store.jobs.first?.state == "cancelled", "Cancelling a queued job must persist without invoking the GPU")
        }
        if modelPath == nil {
            let savedDirectory = directory.appendingPathComponent("reopened")
            let output = savedDirectory.appendingPathComponent("outputs/test.png")
            try FileManager.default.createDirectory(at: output.deletingLastPathComponent(), withIntermediateDirectories: true)
            try official.files["samples/expr.png"]!.write(to: output)
            let id = UUID(), requestID = UUID()
            let request = NativeRequest(prompt: "Saved history", output: output.path)
            let job = NativeJob(id: id, createdAt: Date(), request: request, state: "succeeded", phase: "done",
                completed: 8, total: 8, elapsed: 1, miniAppOrigin: MiniAppJobOrigin(appID: official.id,
                    appVersion: official.manifest.version, appName: official.manifest.name, workflow: "test.saved",
                    requestID: requestID, label: "Example", context: #"{"inputs":{"poses":[{}]}}"#, references: []))
            try JSONEncoder().encode([job]).write(to: savedDirectory.appendingPathComponent("jobs.json"))
            let savedStore = NativeJobStore(directory: savedDirectory)
            let reopened = MiniAppRuntime(store: savedStore, studio: studio, builtIn: root)
            let (reopenedHost, reopenedView) = try await open(official, reopened)
            defer { reopenedHost.disconnect(reopenedView) }
            let history = try await historySnapshot(reopenedView)
            try require(history.first?.first as? String == id.uuidString, "Persisted history reload in WebKit: \(history)")
        }
        if modelPath != nil, ProcessInfo.processInfo.environment["TURBOCIDER_MINI_APP_TEST_GPU"] == "1" {
            let staged = ProcessInfo.processInfo.environment["TURBOCIDER_MINI_APP_TEST_STAGED"] == "1"
            let portrait = !staged && ProcessInfo.processInfo.environment["TURBOCIDER_MINI_APP_TEST_PORTRAIT"] == "1"
            if liveMaterials || portrait {
                let selection = try await officialView.callAsyncJavaScript("""
                    await APP.setTab('studio');
                    await WB.setSel({
                      portrait: [{k: live ? 'r:f71f980dde3' : 'r:studio-portrait'}],
                      garment: [{k: live ? 'c:SPR-0001' : 'c:studio-costume'}],
                      pose: [{k: live ? 'p:full_single_P020' : 'p:studio-standing',ai:0}],
                      expr: [], extra: portrait ? [{k: 's:studio-scene'}] : []
                    });
                    return [WB._W.persons.length, WB._W.garments.length, WB._W.poses.length, WB._W.extraRefs.length];
                    """, arguments: ["live": liveMaterials, "portrait": portrait], in: nil, contentWorld: .page)
                try require(selection as? [Int] == [1, 1, 1, portrait ? 1 : 0], "Requested catalog references not selected")
            }
            _ = try await officialView.callAsyncJavaScript("""
                document.querySelector('#wbTwoStage').checked = useStages;
                document.querySelector('#wbAR').value = ratio;
                """, arguments: ["useStages": staged, "ratio": portrait ? "1:2" : "1:1"], in: nil, contentWorld: .page)
            let complete = try await officialView.callAsyncJavaScript("""
                const task = document.querySelector('#wbGo').onclick();
                const review = document.querySelector('#wbStageReview');
                if (useStages) for (const kind of ['wardrobe', 'pose']) {
                    const shown = await Promise.race([task.then(() => false), new Promise(resolve => {
                        const observer = new MutationObserver(() => {
                            if (!review.hidden && review.dataset.kind === kind) { observer.disconnect(); resolve(true); }
                        });
                        observer.observe(review, {attributes:true, attributeFilter:['hidden', 'data-kind']});
                    })]);
                    if (shown) document.querySelector('#wbContinueStage').click();
                }
                const result = await task;
                if (!result.got.length) return {error: result.errs.map(e => e.stack).join('; ')};
                const record = result.got[0];
                const after = await fetch(record.after);
                const image = await createImageBitmap(await after.blob());
                await document.querySelector('#wbUse').onclick();
                return {width: image.width, height: image.height, id: record.tcID, source: WB._W.persons[0].tcMediaID};
                """, arguments: ["useStages": staged], in: nil, contentWorld: .page) as? [String: Any] ?? [:]
            try require(complete["width"] as? Int == (portrait ? 384 : 512) &&
                        complete["height"] as? Int == (portrait ? 768 : 512) &&
                        complete["id"] as? String == complete["source"] as? String, "GPU and reuse in WebKit: \(complete)")
            let job = try unwrap(store.jobs.first, "Missing persisted job")
            try require(job.hasOutput && job.request.steps == 8 &&
                        job.request.inputs?.count == (staged ? 2 : portrait ? 4 : 3) &&
                        job.miniAppOrigin?.workflow == (staged ? "people.outfit-pose.staged" : "people.outfit-pose"),
                        "Expected the requested Turbo workflow")
            if portrait {
                let receipt = try JSONSerialization.jsonObject(with: Data((job.resultJSON ?? "{}").utf8)) as? [String: Any]
                let pixels = receipt?["qwen21_reference_pixels"] as? Int ?? 0
                try require(job.request.qwen21_reference_pixel_budget == 512 * 512 && job.request.qwen21_reference_size == nil &&
                            (1...(512 * 512)).contains(pixels), "Four reference rasters must fit the single pixel budget")
                if job.request.residency == "streamed" {
                    let kv = try unwrap(receipt?["qwen21_reference_kv"] as? [String: Any], "Missing streamed KV receipt")
                    if ProcessInfo.processInfo.environment["TURBOCIDER_QWEN21_STREAM_PREFIX_KV"] == "disk" {
                        try require(kv["mode"] as? String == "disk" && kv["layer_reads"] as? Int == 32 * 7 &&
                                    (kv["active_bytes"] as? Int ?? Int.max) < (kv["total_bytes"] as? Int ?? 0),
                                    "File-backed KV must read one layer at a time during all seven cached steps")
                    }
                    try require(receipt?["qwen_convrot_streaming"] != nil, "Missing streamed weight receipt")
                }
                print("PASS four-reference 384×768 Turbo, \(pixels) encoded reference pixels, \(job.request.residency ?? "unknown")")
            }
            if liveMaterials {
                try require(["full_single_P020", "f71f980dde3", "SPR-0001"].allSatisfy {
                    job.miniAppOrigin?.context?.contains($0) == true
                },
                            "Generation must freeze real online references in the native job")
            }
            if staged {
                let prior = try unwrap(store.jobs.dropFirst().first, "Missing staged parent")
                try require(prior.hasOutput && prior.request.inputs?.count == 2 &&
                            job.miniAppOrigin?.dependencies == [prior.id] && job.request.inputs?.contains(where: { $0.path == prior.request.output }) == true,
                            "The pose stage must consume the confirmed wardrobe output")
            }
            if let artifacts = ProcessInfo.processInfo.environment["TURBOCIDER_MINI_APP_TEST_ARTIFACTS"] {
                let output = URL(fileURLWithPath: artifacts, isDirectory: true)
                try FileManager.default.createDirectory(at: output, withIntermediateDirectories: true)
                let prefix = staged ? "people-studio-staged" : (portrait ? "people-studio-portrait" : "people-studio-single")
                let nativeImage = try Data(contentsOf: URL(fileURLWithPath: job.request.output))
                try nativeImage.write(to: output.appendingPathComponent(prefix + ".png"), options: .atomic)
                try JSONEncoder().encode(store.jobs).write(to: output.appendingPathComponent(prefix + "-jobs.json"), options: .atomic)
            }
            try await rejected("jobNotFound") {
                try await runtime.call("jobs.get", payload: ["id": job.id.uuidString], app: example)
            }
            let savedStore = NativeJobStore(directory: directory)
            try require(savedStore.jobs.first?.id == job.id && savedStore.jobs.first?.hasOutput == true,
                        "Finished job and provenance survive restart")
            let newRuntime = MiniAppRuntime(store: savedStore, studio: studio, builtIn: root)
            let (reopenedHost, reopenedView) = try await open(official, newRuntime)
            defer { reopenedHost.disconnect(reopenedView) }
            let history = try await historySnapshot(reopenedView)
            try require(history.first?.first as? String == job.id.uuidString, "History reload in WebKit: \(history)")
            if liveMaterials {
                let restored = try await reopenedView.callAsyncJavaScript("""
                    const status = await TurboCider.call('materials.status');
                    const record = HIS.getList().find(item => item.tcID === jobID);
                    await APP.setTab('studio');
                    const problems = await WB.restoreRecord(record);
                    const refs = [WB._W.persons[0]?.tcMediaID, APP.ITEMS[WB._W.garments[0]?.k]?.tcMediaID,
                                  APP.ITEMS[WB._W.poses[0]?.k]?.tcMediaID];
                    const inputs = [record.inputs.persons[0].mediaID, record.inputs.garments[0].mediaID, record.inputs.poses[0].mediaID];
                    return !status.online && !problems.length && refs.every((id, i) => id === inputs[i]);
                    """, arguments: ["jobID": job.id.uuidString], in: nil, contentWorld: .page)
                try require(restored as? Bool == true, "History must restore the exact saved real references offline")
                print("PASS live references preserved for offline history re-edit")
            }
            print("PASS WebKit → native GPU → published output → history → reuse (\(staged ? "two stages" : "one pass"))")
        }
        let latestHistory = try await officialView.callAsyncJavaScript("""
            const needKeys = APP.needKeys;
            let entered, release;
            const enteredOlder = new Promise(resolve => { entered = resolve; });
            const waitOlder = new Promise(resolve => { release = resolve; });
            APP.needKeys = async keys => {
              if (keys.includes('p:studio-standing')) { entered(); await waitOlder; }
              return needKeys(keys);
            };
            try {
              const older = WB.restoreRecord({ prompt: 'Older prompt', inputs: { poses: [{ k: 'p:studio-standing' }] } });
              await enteredOlder;
              await WB.restoreRecord({ prompt: 'Newer prompt', inputs: {} });
              release();
              await older;
              return document.querySelector('#wbPrompt').value === 'Newer prompt' && WB._W.poses.length === 0;
            } finally {
              release();
              APP.needKeys = needKeys;
            }
            """, arguments: [:], in: nil, contentWorld: .page)
        try require(latestHistory as? Bool == true, "An older history selection replaced the newer prompt or references")
        try runtime.uninstall(example)
        try await rejected("appChanged") {
            try await runtime.call("handshake", payload: [:], app: example)
        }
        print("PASS WebKit official/community UI, media, typed dependencies, cancellation, history restore ordering, isolation and persisted installation")
    }

    private static func testLibraryPicker(root: URL, directory: URL, example: MiniAppPackage) async throws {
        let outputs = directory.appendingPathComponent("outputs")
        try FileManager.default.createDirectory(at: outputs, withIntermediateDirectories: true)
        let png = try Data(contentsOf: root.appendingPathComponent("samples/expr.png"))
        func result(_ name: String, at time: TimeInterval) -> NativeJob {
            let request = NativeRequest(prompt: name, output: outputs.appendingPathComponent(name).path)
            return NativeJob(id: UUID(), createdAt: Date(timeIntervalSince1970: time), request: request,
                             state: "succeeded", phase: "complete", completed: 4, total: 4, elapsed: 1)
        }
        let image = result("portrait.png", at: 5)
        let retained = result("edit.png", at: 4)
        let video = result("clip.mp4", at: 3)
        let missing = result("missing.png", at: 2)
        var deleted = result("deleted.png", at: 1)
        deleted.outputDeleted = true
        for job in [image, retained, video, deleted] {
            try png.write(to: URL(fileURLWithPath: job.request.output))
        }
        // Exercise the bounded reference copy for an output above the served-image limit.
        let oversized = try FileHandle(forWritingTo: URL(fileURLWithPath: retained.request.output))
        try oversized.truncate(atOffset: 33 * 1024 * 1024)
        try oversized.close()
        try JSONEncoder().encode([image, retained, video, missing, deleted])
            .write(to: directory.appendingPathComponent("jobs.json"))
        let store = NativeJobStore(directory: directory)
        try store.deleteJob(retained.id)
        let studio = StudioState(directory: directory)
        let runtime = MiniAppRuntime(store: store, studio: studio, builtIn: root,
                                     poseStudio: root.deletingLastPathComponent().appendingPathComponent("pose-studio"))
        try runtime.install(example)
        guard let people = runtime.package(MiniAppPackage.officialID), let pose = runtime.package(MiniAppPackage.poseStudioID) else {
            throw Check("Missing built-in studios")
        }
        try require(runtime.libraryImages(app: people).map(\.id) == [image.id, retained.id] &&
                    runtime.libraryImages(app: pose).map(\.id) == [image.id, retained.id],
                    "The two studios should only list readable image results, including retained results")
        try await rejected("permissionDenied") { try runtime.libraryImages(app: example) }
        try await rejected("permissionDenied") { try await runtime.importLibraryImages([image.id], app: example) }
        try await rejected("mediaNotFound") { try await runtime.importLibraryImages([video.id], app: people) }
        try await rejected("invalidRequest") { try await runtime.importLibraryImages([image.id, image.id], app: people) }
        let choice = try await runtime.importLibraryImages([retained.id, image.id], app: people)
        try require(choice.compactMap { $0["name"] as? String } == ["edit.png", "portrait.png"],
                    "Library imports should preserve the selected image order")
        guard let personID = (choice.last?["id"] as? String).flatMap(UUID.init(uuidString:)),
              let largeID = (choice.first?["id"] as? String).flatMap(UUID.init(uuidString:)) else {
            throw Check("Library imports must return scoped media IDs")
        }
        let (file, _) = try runtime.mediaFile(personID, package: people)
        let (normalized, mime) = try runtime.mediaFile(largeID, package: people)
        try require(personID != image.id && file.path != image.request.output && (try Data(contentsOf: file)) == png,
                    "A chosen image must be copied into the app without exposing the source path")
        try require(mime == "image/png" && (try normalized.resourceValues(forKeys: [.fileSizeKey]).fileSize ?? 0) < 16 * 1024 * 1024,
                    "An oversized output should still be available as a bounded image")
        let repeatChoice = try await runtime.importLibraryImages([image.id], app: people)
        let poseChoice = try await runtime.importLibraryImages([image.id], app: pose)
        try require(repeatChoice.first?["id"] as? String == personID.uuidString &&
                    poseChoice.first?["id"] as? String != personID.uuidString,
                    "Repeated selections should reuse their snapshot within a studio and stay isolated across studios")
        try await rejected("mediaNotFound") { try runtime.mediaFile(personID, package: pose) }
        try FileManager.default.removeItem(atPath: image.request.output)
        try await rejected("mediaNotFound") { try await runtime.importLibraryImages([image.id], app: people) }
        let reopened = MiniAppRuntime(store: store, studio: studio, builtIn: root)
        let restored = try await reopened.call("media.get", payload: ["id": personID.uuidString], app: people) as? [String: Any]
        try require(restored?["id"] as? String == personID.uuidString && FileManager.default.isReadableFile(atPath: file.path),
                    "A workspace reference must survive removing the original result")

        let (host, view) = try await open(people, runtime)
        let window = NSWindow(contentRect: NSRect(x: 0, y: 0, width: 820, height: 680), styleMask: [.titled],
                              backing: .buffered, defer: false)
        window.isReleasedWhenClosed = false
        window.contentView = view
        window.orderFront(nil)
        defer { host.disconnect(view); window.close() }
        let picker = Task {
            let value = try await view.callAsyncJavaScript("return await TurboCider.media.pickFromLibrary(2);",
                                                           arguments: [:], in: nil, contentWorld: .page)
            return (value as? [[String: Any]])?.isEmpty == true
        }
        for _ in 0..<80 where window.attachedSheet == nil { try await Task.sleep(for: .milliseconds(50)) }
        guard let sheet = window.attachedSheet else {
            picker.cancel()
            throw Check("The People Studio bridge did not open a native library sheet")
        }
        window.endSheet(sheet, returnCode: .cancel)
        try require(await picker.value, "Cancelling the native picker must return an empty selection")
    }

    private static func testStorageAcrossReload(_ view: WKWebView, runtime: MiniAppRuntime, app: MiniAppPackage) async throws {
        let value = "updated in the embedded app"
        _ = try await view.callAsyncJavaScript("""
            await TurboCider.storage.set('test', saved);
            window.miniAppBeforeReload = true;
            """, arguments: ["saved": value], in: nil, contentWorld: .page)
        try require(runtime.storageSnapshot(app)["test"] == value, "The embedded app's write must reach persistent storage")
        view.reload()
        for _ in 0..<100 {
            try await Task.sleep(for: .milliseconds(100))
            let reloaded = try? await view.evaluateJavaScript("Boolean(window.WB && !window.miniAppBeforeReload && document.readyState === 'complete')")
            if reloaded as? Bool == true {
                let actual = try await view.evaluateJavaScript("window.TurboCiderStorage.test") as? String
                try require(actual == value, "A reloaded mini-app started with an old storage value: \(actual ?? "none")")
                return
            }
        }
        throw Check("The embedded app document did not reload")
    }

    private static func testPeopleStreaming(_ root: URL) throws {
        let m5 = AccelerationHardware(chip: "Apple M5", memoryGiB: 16)
        let others: [AccelerationHardware] = [.m5Pro24, .init(chip: "Apple M5", memoryGiB: 24),
                                              .init(chip: "Apple M4", memoryGiB: 16)]
        var request = NativeRequest(prompt: "test", output: "/output.png")
        request.model = Qwen21Installation.modelID
        request.model_variant = Qwen21Installation.turboID
        request.operation = "image.edit"
        request.residency = "component_staged"
        request.width = 1024
        request.height = 1024
        request.steps = 8
        request.allow_approximation = true
        request.qwen21_reference_pixel_budget = 512 * 512
        request.tiny_vae = NativeTinyVAEConfig(path: "/taeqi2_1.safetensors", decoder: "tiny")
        let inputs = (1...4).map { NativeInput(kind: "image", role: "reference", path: "/ref-\($0).png") }
        func check(_ ids: [String], _ hardware: AccelerationHardware, _ expected: Bool) throws {
            var candidate = request
            let changed = MiniAppRuntime.enablePeopleStreaming(&candidate, installation: root, adapterIDs: ids, hardware: hardware)
            try require(changed == expected && candidate.residency == (expected ? "streamed" : request.residency),
                        "Incorrect People Studio residency for \(hardware.title), \(ids), \(request.inputs?.count ?? 0) inputs")
        }
        for count in 1...4 {
            request.inputs = Array(inputs.prefix(count))
            request.loras = nil
            try check([], m5, count <= 3)
            for other in others { try check([], other, false) }
            for asset in [PoseStudioAssets.Asset.adapter, .adultAdapter] {
                let ids = [asset.libraryID!]
                request.loras = [NativeLoRA(path: root.appendingPathComponent(asset.filename).path)]
                try check(ids, m5, count <= 3)
                for other in others { try check(ids, other, false) }
                try check(["other"], m5, false)
                try check(ids + ids, m5, false)
            }
        }
        request.inputs = Array(inputs.prefix(3))
        request.loras = nil
        let valid = request
        request.qwen21_reference_pixel_budget = nil
        try check([], m5, false)
        request.qwen21_reference_pixel_budget = 1024 * 1024
        try check([], m5, false)
        request = valid
        request.width = 512
        request.height = 512
        try check([], m5, false)
        request = valid
        request.qwen21_stream_weight_budget_bytes = 1 << 30
        try check([], m5, false)
        request = valid
        request.tiny_vae = nil
        try check([], m5, false)
    }

    private static func testCanvasGeometry() throws {
        let asset = StudioAsset(path: "/portrait.png", name: "Portrait", width: 1000, height: 2000)
        let outfit = StudioAsset(path: "/outfit.png", name: "Outfit", width: 512, height: 768)
        let shot = try JSONDecoder().decode(MiniAppShot.self, from: Data(#"""
            {"prompt":"Fit the portrait","matchReferenceAspect":true,"referencePixelBudget":262144,
             "references":[{"role":"garment"},{"role":"person"}]}
            """#.utf8))
        let output = URL(fileURLWithPath: "/output.png")
        let request = try shot.native(model: Qwen21Installation.modelID, variant: Qwen21Installation.turboID,
                                      steps: 8, output: output, assets: [outfit, asset], loras: [], supportsWeightStreaming: true)
        let ratio = Double(request.width) / Double(request.height)
        let pixels = request.width * request.height
        try require(abs(ratio - 0.5) < 0.04 && abs(pixels - 512 * 512) < 16 * 1024 &&
                    request.residency == "streamed" && request.qwen21_reference_pixel_budget == 512 * 512 && request.qwen21_reference_size == nil,
                    "Fitting must preserve the person's aspect and resolve to the shared-pixel weight-streamed path")
        let adapter = NativeLoRA(path: "/adapter.safetensors", strength: 1, role: "transformer")
        let adapted = try shot.native(model: Qwen21Installation.modelID, variant: Qwen21Installation.turboID,
                                      steps: 8, output: output, assets: [outfit, asset], loras: [adapter])
        try require(adapted.width == 512 && adapted.height == 512 && adapted.loras?.count == 1 &&
                    adapted.residency == "component_staged" && adapted.qwen21_reference_pixel_budget == 512 * 512,
                    "Automatic aspect with a Turbo LoRA must use its supported canvas and keep the adapter")
        let tiny = "/taeqi2_1.safetensors"
        let pose = try JSONDecoder().decode(MiniAppShot.self, from: Data(#"""
            {"prompt":"Transfer the pose","width":1024,"height":1024,"referencePixelBudget":262144,
             "references":[{"role":"pose"},{"role":"person"}]}
            """#.utf8))
        let staged = try pose.native(model: Qwen21Installation.modelID, variant: Qwen21Installation.turboID,
                                     steps: 8, output: output, assets: [outfit, asset], loras: [adapter],
                                     supportsWeightStreaming: true, poseCanvas: true, tinyVAEPath: tiny)
        try require(staged.width == 1024 && staged.height == 1024 && staged.residency == "component_staged" &&
                    staged.qwen21_reference_pixel_budget == 512 * 512 && staged.loras?.map(\.path) == [adapter.path] &&
                    staged.tiny_vae == NativeTinyVAEConfig(path: tiny, encoder: "original", decoder: "tiny", preview: false, interval: 2),
                    "A 1024px built-in pose transfer should preserve references, stage the adapter and decode via Tiny VAE by default")
        let tooLarge = try JSONDecoder().decode(MiniAppShot.self, from: Data(#"""
            {"prompt":"Transfer the pose","width":1280,"height":1024,"referencePixelBudget":262144,
             "references":[{"role":"pose"},{"role":"person"}]}
            """#.utf8))
        do {
            _ = try tooLarge.native(model: Qwen21Installation.modelID, variant: Qwen21Installation.turboID,
                                    steps: 8, output: output, assets: [outfit, asset], loras: [adapter], poseCanvas: true)
            throw Check("Pose transfer must enforce the staged canvas limit")
        } catch let failure as MiniAppRuntime.Failure {
            try require(failure.code == "invalidRequest", "Expected a size error for an oversized pose transfer")
        }
        for decode in ["", ",\"fastDecode\":false"] {
            let character = try JSONDecoder().decode(MiniAppShot.self, from: Data("""
                {"prompt":"Generate a portrait","width":1024,"height":1024,"references":[]\(decode)}
                """.utf8))
            let faster = try character.native(model: Qwen21Installation.modelID, variant: Qwen21Installation.turboID,
                                              steps: 8, output: output, assets: [], loras: [], supportsWeightStreaming: true,
                                              peopleCanvas: true, tinyVAEPath: tiny)
            let fallback = try character.native(model: Qwen21Installation.modelID, variant: Qwen21Installation.turboID,
                                                steps: 8, output: output, assets: [], loras: [], supportsWeightStreaming: true,
                                                peopleCanvas: true)
            try require(faster.tiny_vae?.decoder == (decode.isEmpty ? "tiny" : nil) &&
                        faster.residency == (decode.isEmpty ? "streamed" : "component_staged") &&
                        fallback.tiny_vae == nil && fallback.residency == "component_staged",
                        "Large built-in text generation streams with Tiny VAE and stages without it or after an explicit opt-out")
        }
    }

    private static func testMaterials(_ official: WKWebView, _ example: WKWebView, _ materials: PeopleStudioMaterials,
                              fixture: MaterialFixture, materialRoot: URL, live: Bool) async throws {
        let initial = await materials.status()
        let requestCount = await fixture.requests.count
        try require(!initial.online && requestCount == 0 && !FileManager.default.fileExists(atPath: materialRoot.path),
                    "Default gallery must make no remote requests and no library download")
        let demo = try await official.callAsyncJavaScript("""
            await APP.setTab('studio');
            await document.querySelector('#wbExample').onclick();
            document.querySelector('#tcMaterials').click();
            await new Promise(resolve => setTimeout(resolve, 40));
            const result = [WB._W.persons.length, WB._W.garments.length, WB._W.poses.length,
                            document.querySelector('#tcMaterialsOnline').checked];
            document.querySelector('#tcMaterialsClose').click();
            return result;
            """, arguments: [:], in: nil, contentWorld: .page)
        let demoValues = demo as? [NSNumber] ?? []
        try require(demoValues.map(\.intValue) == [1, 1, 1, 0], "Offline Demo and initial materials toggle: \(String(describing: demo))")
        let denied = try await example.callAsyncJavaScript("""
            try { await TurboCider.call('materials.status'); return 'leaked'; }
            catch (error) { return error.code; }
            """, arguments: [:], in: nil, contentWorld: .page)
        try require(denied as? String == "permissionDenied", "Community app must not use the first-party material transport")
        let remote = try await official.callAsyncJavaScript("""
            await document.querySelector('#tcMaterials').onclick();
            const optIn = document.querySelector('#tcMaterialsOnline');
            optIn.checked = true;
            await optIn.onchange();
            document.querySelector('#tcMaterialsClose').click();
            const names = live ? PoseWearCatalog.COLLECTIONS.map(item => item.id) : ['pose','depth','costume','portrait','hair','dyn'];
            const lists = await Promise.all(names.map(name => APP.load(name)));
            const counts = Object.fromEntries(names.map((name, i) => [name, lists[i].filter(it => it.materialID).length]));
            const pose = APP.ITEMS['p:full_single_P020'];
            const match = pose && APP.poseCounterpart(pose, 1);
            const images = await Promise.all(lists.map(async (list, i) => {
              const row = list.find(item => item.materialID && APP.ok(item));
              if (!row) return [names[i], false];
              const response = await fetch(row.t);
              if (!response.ok) return [names[i], false];
              const bitmap = await createImageBitmap(await response.blob());
              const ok = bitmap.width > 0 && bitmap.height > 0;
              bitmap.close();
              return [names[i], ok];
            }));
            const view = pose?.angles?.[1];
            const picked = view && await TurboCider.call('materials.claim', {id:view.materialID});
            const hair = lists[names.indexOf('hair')].find(item => item.materialID);
            const previewOnly = await TurboCider.call('materials.claim',{id:hair.materialID}).then(() => false, () => true);
            return {counts, images, sid:match?.item.id, angle:match?.angle, previewOnly,
                    claimed:picked?.url?.includes('/_media/') || false,
                    copiedURL:PoseWearReferences.reference(pose, 1, location.href).url};
            """, arguments: ["live": live], in: nil, contentWorld: .page) as? [String: Any] ?? [:]
        let counts = remote["counts"] as? [String: Int] ?? [:]
        let images = remote["images"] as? [[Any]] ?? []
        let expected = live ? 12 : 6
        try require(counts.count == expected && counts.values.allSatisfy { $0 > 0 } && images.count == expected &&
                    images.allSatisfy { $0.last as? Bool == true }, "Actual catalog and preview decoding: \(remote)")
        try require(remote["sid"] as? String == "full_single_P020" && remote["angle"] != nil &&
                    remote["claimed"] as? Bool == true && remote["previewOnly"] as? Bool == true &&
                    (remote["copiedURL"] as? String)?.hasPrefix("https://posewear.pages.dev/p/i/") == true,
                    "Online view pairing and claim: \(remote)")
        try require(!FileManager.default.fileExists(atPath: materialRoot.path), "Online browsing and single-image claim downloaded a full pack")
        if live {
            print("PASS live material sources in WKWebView: \(counts.sorted { $0.key < $1.key })")
            if ProcessInfo.processInfo.environment["TURBOCIDER_TEST_LIVE_PEOPLE_PACK"] == "1" {
                await materials.enableOnline(false)
                try await materials.startDownload(.prop)
                let pack = try await watchPack(materials, "installed", collection: .prop, attempts: 3_000)
                let offline = PeopleStudioMaterials(root: materialRoot, reader: { _, _ in throw Check("Offline pack attempted to fetch") })
                let offlineRows = try await offline.rows(.prop)
                let row = try unwrap(offlineRows.first, "Missing installed props")
                let fields = try JSONSerialization.jsonObject(with: row) as? [String: Any]
                let id = try unwrap(fields?["materialID"] as? String, "Missing installed prop image")
                let image = try await offline.sourceImage(id, full: true)
                try require(offlineRows.count == counts["prop"] && image.mime == "image/webp" && pack.completed == pack.total && pack.bytes > 0,
                            "The published props must be available after reopening offline")
                print("PASS live licensed prop pack: \(offlineRows.count) entries, \(pack.completed) views, \(pack.bytes) bytes")
                await materials.enableOnline(true)
            }
            return
        }
        try require(counts["pose"] == 1, "Directory must filter unsuitable series and image paths")
        do {
            try await materials.startDownload(.portrait)
            throw Check("Portrait catalog incorrectly accepted an offline pack")
        } catch PeopleStudioMaterials.Failure.notDownloadable {}
        await materials.enableOnline(false)
        let before = await fixture.requests.count
        let offlineDemo = try await materials.rows(.pose)
        let after = await fixture.requests.count
        try require(offlineDemo.isEmpty && after == before, "Turn-off should hide online rows without network")
        await fixture.failFullImages(true)
        try await materials.startDownload(.dyn)
        try await watchPack(materials, "failed")
        await fixture.failFullImages(false)
        await fixture.delayFullImages(true)
        try await materials.startDownload(.dyn)
        await materials.cancelDownload(.dyn)
        try await watchPack(materials, "cancelled")
        await fixture.delayFullImages(false)
        try await materials.startDownload(.dyn)
        try await watchPack(materials, "installed")
        let offline = PeopleStudioMaterials(root: materialRoot, reader: { _, _ in throw Check("Offline pack attempted to fetch") })
        let reopened = try await offline.rows(.dyn)
        let picked = try await offline.sourceImage("dyn/C001/v1", full: true)
        try require(reopened.count == 1 && picked.mime == "image/webp", "The completed downloaded pack must open in a new offline host")
        print("PASS materials opt-in, source scope, single image claim, download failure/cancel/retry and offline restart")
    }

    @discardableResult
    static func watchPack(_ runtime: PeopleStudioMaterials, _ phase: String, collection: PeopleMaterialCollection = .dyn,
                          attempts: Int = 100) async throws -> PeopleStudioMaterials.CollectionStatus {
        for _ in 0..<attempts {
            if let status = await runtime.status().collections.first(where: { $0.id == collection }) {
                if status.phase == phase { return status }
                if status.phase == "failed" { throw Check("\(collection) download failed: \(status.error ?? "unknown error")") }
            }
            try await Task.sleep(for: .milliseconds(40))
        }
        throw Check("Expected \(collection) download phase \(phase)")
    }

    static func historySnapshot(_ view: WKWebView) async throws -> [[Any]] {
        try await view.callAsyncJavaScript("""
            await APP.setTab('history');
            await HIS.refresh();
            return HIS.getList().map(rec => [rec.tcID, rec.inputs?.poses?.length || 0]);
            """, arguments: [:], in: nil, contentWorld: .page) as? [[Any]] ?? []
    }

    static func testModelPicker(_ view: WKWebView, runtime: MiniAppRuntime, app: MiniAppPackage, example: MiniAppPackage,
                                bundled: URL, directory: URL, mediaID: Any) async throws {
        let original = try unwrap(runtime.studio.draft.modelPaths[Qwen21Installation.modelID], "Missing draft model fixture")
        let bf16 = directory.appendingPathComponent("turbo-bf16")
        let manager = FileManager.default
        try manager.copyItem(at: URL(fileURLWithPath: original), to: bf16)
        // Keep the ConvRot encoder so both metadata-only plans fit 24 GiB hosts.
        let transformer = "diffusion_models/qwen_image_2.1_turbo_int8_convrot.safetensors"
        try manager.moveItem(at: bf16.appendingPathComponent(transformer),
                             to: bf16.appendingPathComponent("diffusion_models/qwen_image_2.1_turbo_bf16.safetensors"))
        let library = try LibraryStore()
        try library.register(modelID: Qwen21Installation.modelID, path: bf16)
        let base = directory.appendingPathComponent("qwen-base")
        try manager.copyItem(at: URL(fileURLWithPath: original), to: base)
        try manager.moveItem(at: base.appendingPathComponent(transformer),
                             to: base.appendingPathComponent("diffusion_models/qwen_image_2.1_bf16.safetensors"))
        try manager.moveItem(at: base.appendingPathComponent("text_encoders/qwen3vl_8b_int8_convrot.safetensors"),
                             to: base.appendingPathComponent("text_encoders/qwen3vl_8b_bf16.safetensors"))
        try library.register(modelID: Qwen21Installation.modelID, path: base)
        let incomplete = directory.appendingPathComponent("incomplete-turbo")
        try manager.createDirectory(at: incomplete.appendingPathComponent("diffusion_models"), withIntermediateDirectories: true)
        try Data("checkpoint fixture".utf8).write(to: incomplete.appendingPathComponent(transformer))
        try library.register(modelID: Qwen21Installation.modelID, path: incomplete)
        let emptyVAE = directory.appendingPathComponent("empty-vae-turbo")
        try manager.copyItem(at: URL(fileURLWithPath: original), to: emptyVAE)
        try Data().write(to: emptyVAE.appendingPathComponent("vae/qwen_image_2.1_vae_bf16.safetensors"))
        try library.register(modelID: Qwen21Installation.modelID, path: emptyVAE)
        let flux = directory.appendingPathComponent("flux")
        let fluxConfigs: [String: [String: Any]] = [
            "tokenizer/tokenizer.json": ["model": ["type": "BPE"]],
            "transformer/config.json": ["attention_head_dim": 128, "in_channels": 128, "num_attention_heads": 24,
                                        "num_layers": 5, "num_single_layers": 20, "joint_attention_dim": 7680],
            "text_encoder/config.json": ["hidden_size": 2560, "num_hidden_layers": 36, "num_attention_heads": 32, "num_key_value_heads": 8],
            "vae/config.json": ["latent_channels": 32]
        ]
        for (relative, config) in fluxConfigs {
            let file = flux.appendingPathComponent(relative)
            try manager.createDirectory(at: file.deletingLastPathComponent(), withIntermediateDirectories: true)
            try JSONSerialization.data(withJSONObject: config).write(to: file)
        }
        let header = try JSONSerialization.data(withJSONObject: ["weight": ["dtype": "BF16", "shape": [1], "data_offsets": [0, 2]]])
        var length = UInt64(header.count).littleEndian
        var tensor = withUnsafeBytes(of: &length) { Data($0) }
        tensor.append(header); tensor.append(contentsOf: [0, 0])
        for component in ["transformer", "text_encoder", "vae"] {
            try tensor.write(to: flux.appendingPathComponent(component + "/model.safetensors"))
        }
        try library.register(modelID: "flux2-klein-4b", path: flux)
        let fixtureAdapter = directory.appendingPathComponent("bf16-only.safetensors")
        try Data("planning adapter fixture".utf8).write(to: fixtureAdapter)
        let adapter = LibraryLoRA(id: "bf16-only", modelID: Qwen21Installation.modelID, path: fixtureAdapter.path, name: "BF16 only",
                                  targets: [.init(modelID: Qwen21Installation.modelID, variants: [Qwen21Installation.turboID], weightFormats: ["bf16"])])
        do {
            let lease = try library.acquireLease()
            defer { withExtendedLifetime(lease) {} }
            var index = try library.read()
            index.loras = [adapter]
            try library.write(index)
        }

        let info = try await runtime.call("models.workbenchChoices", payload: [:], app: app) as? [String: Any]
        let choices = info?["choices"] as? [[String: String]] ?? []
        let initial = try unwrap(info?["selected"] as? String, "Missing selected model")
        let turbo = choices.filter { $0["engine"] == Qwen21Installation.turboID }
        let target = try unwrap(turbo.first { $0["title"]?.contains("BF16") == true }?["id"], "Missing Turbo BF16 choice")
        let baseID = try unwrap(choices.first { $0["engine"] == Qwen21Installation.modelID && $0["title"]?.contains("BF16") == true }?["id"],
                                "Missing original Qwen BF16 choice")
        let fluxID = try unwrap(choices.first { $0["engine"] == "flux2-klein-4b" }?["id"], "Missing FLUX choice")
        let creationDraft = runtime.studio.draft
        var editing = creationDraft
        editing.modelID = Qwen21Installation.modelID
        editing.modelPaths[Qwen21Installation.modelID] = base.path
        editing.operation = "image.edit"
        runtime.studio.draft = editing
        runtime.studio.draft.qwen21DiTCache = "conservative"
        runtime.studio.draft.qwen21ReferenceSize = 512
        runtime.studio.draft.acceleration = StudioAcceleration(policy: "gpu_ane")
        let optimization = try await runtime.call("models.qwenOptimization", payload: ["workbenchInstallationID": baseID], app: app) as? [String: Any]
        let inherited = optimization?["inherited"] as? [String: Any]
        try require(inherited?["ditCache"] as? String == "conservative" && inherited?["referenceSize"] as? Int == 512 &&
                    (inherited?["unavailable"] as? [String])?.contains(where: { $0.contains("ANE") }) == true,
                    "Workbench should inherit the installed Qwen variant's image-edit options")
        runtime.studio.selectInstallation(modelID: Qwen21Installation.modelID, path: bf16.path)
        let turboOptimization = try await runtime.call("models.qwenOptimization", payload: ["workbenchInstallationID": target], app: app) as? [String: Any]
        try require(turboOptimization?["inherited"] is NSNull && runtime.studio.draft.qwen21ReferenceSize == 1024,
                    "Passing through a Turbo install must display its own default editor settings")
        runtime.studio.changeOperation("image.generate")
        runtime.studio.draft.qwen21WeightCacheBudget = "gib2"
        runtime.studio.changeOperation("image.edit")
        try require(runtime.studio.qwenEditOptimization(for: bf16.path)?.weightCacheMiB == 2048,
                    "The Turbo streaming budget set through its model-loading controls should follow the same installation")
        runtime.studio.selectInstallation(modelID: Qwen21Installation.modelID, path: base.path)
        try require(runtime.studio.draft.qwen21ReferenceSize == 512 && runtime.studio.draft.qwen21DiTCache == "conservative",
                    "Switching back to the ordinary installation should display its saved preferences in Creation")
        runtime.studio.changeModel("flux2-klein-4b")
        runtime.studio.changeModel(Qwen21Installation.modelID)
        try require(runtime.studio.draft.operation == "image.edit" && runtime.studio.draft.qwen21ReferenceSize == 512 &&
                    runtime.studio.draft.qwen21DiTCache == "conservative",
                    "Changing model family and returning to Qwen editing should retain its original edit preferences")
        runtime.studio.save()
        runtime.studio.draft = creationDraft
        let savedStudio = StudioState(directory: runtime.store.directory)
        try require(savedStudio.qwenEditOptimization(for: base.path)?.ditCache == "conservative" &&
                    savedStudio.qwenEditOptimization(for: base.path)?.referenceSize == 512 &&
                    savedStudio.qwenEditOptimization(for: bf16.path)?.referenceSize == 1024 &&
                    savedStudio.qwenEditOptimization(for: bf16.path)?.weightCacheMiB == 2048,
                    "Both editor preferences should survive switching variants and reopening")
        let importedDirectory = directory.appendingPathComponent("import-editor-config")
        let importedStudio = StudioState(directory: importedDirectory)
        var imported = StudioDraft()
        imported.modelID = Qwen21Installation.modelID
        imported.modelPaths[imported.modelID] = base.path
        imported.operation = "image.edit"
        imported.steps = 40
        imported.residency = "component_staged"
        imported.qwen21DiTCache = "balanced"
        imported.qwen21ReferenceSize = 512
        imported.assets = [StudioAsset(path: bundled.appendingPathComponent("samples/demo-outfit.webp").path,
                                       name: "Outfit", width: 512, height: 512)]
        let configuration = directory.appendingPathComponent("edit-config.json")
        try JSONEncoder().encode(imported).write(to: configuration)
        try importedStudio.importConfiguration(from: configuration)
        try require(importedStudio.qwenEditOptimization(for: base.path)?.ditCache == "balanced" &&
                    importedStudio.qwenEditOptimization(for: base.path)?.referenceSize == 512,
                    "An imported editing configuration should be available immediately")
        let importedPreferences = StudioState(directory: importedDirectory).qwenEditOptimization(for: base.path)
        try require(importedPreferences?.ditCache == "balanced" && importedPreferences?.referenceSize == 512,
                    "Importing a complete editing configuration from another model should publish both preferences")
        let legacyDirectory = directory.appendingPathComponent("legacy-generator-draft")
        try manager.createDirectory(at: legacyDirectory, withIntermediateDirectories: true)
        imported.operation = "image.generate"
        try JSONEncoder().encode(imported).write(to: legacyDirectory.appendingPathComponent("studio-draft.json"))
        let upgradedStudio = StudioState(directory: legacyDirectory)
        try require(upgradedStudio.qwenEditOptimization(for: base.path)?.referenceSize == 512 &&
                    upgradedStudio.qwenEditOptimization(for: base.path)?.ditCache == "off",
                    "Legacy text-to-image drafts preserve their editing-only encoding, without copying the generation cache")
        upgradedStudio.changeOperation("image.edit")
        try require(upgradedStudio.draft.qwen21ReferenceSize == 512, "Image editing should restore the migrated encoding")
        try require(choices.count == 4 && turbo.count == 2 && turbo.first?["id"] == initial && turbo.first?["title"]?.contains("INT8") == true &&
                    choices.allSatisfy { $0["id"]?.contains("/") == false && !$0.values.contains(original) },
                    "Only complete edit installations with opaque IDs should be shown, with Turbo still preferred")
        try await rejected("permissionDenied") {
            try await runtime.call("models.workbenchChoices", payload: [:], app: app, device: UUID(), managesHost: true)
        }
        try await rejected("permissionDenied") {
            try await runtime.call("models.selectWorkbench", payload: ["id": target], app: example)
        }
        try await rejected("modelMissing") {
            try await runtime.call("models.selectWorkbench", payload: ["id": base.path], app: app)
        }
        try await rejected("permissionDenied") {
            try await runtime.call("adapters.list", payload: ["workbenchInstallationID": target], app: app, device: UUID())
        }
        try await rejected("permissionDenied") {
            try await runtime.call("models.qwenOptimization", payload: ["workbenchInstallationID": baseID], app: app, device: UUID())
        }
        try await rejected("unsupportedModel") {
            try await runtime.call("models.qwenOptimization", payload: ["workbenchInstallationID": fluxID], app: app)
        }

        let selected = try await view.callAsyncJavaScript("""
            await APP.setTab('studio');
            const picker = document.getElementById('wbTurboModel');
            if (!picker || picker.closest('[hidden]')) return null;
            const wait = async ready => {
              for (let i = 0; i < 100 && !ready(); i++) await new Promise(resolve => setTimeout(resolve, 20));
            };
            await wait(() => [...picker.options].some(option => option.value === target));
            if (picker.value !== initial || ![base, flux].every(id => [...picker.options].some(option => option.value === id))
                || ![...picker.options].some(option => option.textContent.includes('目录'))) return null;
            picker.value = target;
            picker.dispatchEvent(new Event('change', { bubbles: true }));
            await wait(() => !picker.disabled);
            return { id: picker.value, error: document.querySelector('#wbTurboModelStatus').textContent };
            """, arguments: ["target": target, "initial": initial, "base": baseID, "flux": fluxID], in: nil, contentWorld: .page) as? [String: String]
        try require(selected?["id"] == target, "Workbench must select BF16: \(String(describing: selected))")
        let dialogChecked = try await view.callAsyncJavaScript("""
            const element = id => document.getElementById(id);
            const picker = element('wbTurboModel'), button = element('wbQwenOptimization');
            const mode = element('tcQwenOptimizationMode'), ref = element('tcQwenReferenceSize');
            const dit = element('tcQwenDiTCache'), done = element('tcSaveQwenOptimization');
            const wait = async ready => {
              for (let i = 0; i < 100 && !ready(); i++) await new Promise(resolve => setTimeout(resolve, 20));
            };
            const choose = async id => {
              picker.value = id; picker.dispatchEvent(new Event('change', { bubbles: true }));
              await wait(() => !picker.disabled);
            };
            const open = async () => { button.click(); await wait(() => !done.disabled); };
            const override = () => { mode.value = 'temporary'; mode.dispatchEvent(new Event('change', { bubbles: true })); };
            await open();
            const turboOK = mode.value === 'follow' && dit.disabled && ref.value === '1024' &&
              element('tcQwenDiTHelp').textContent.includes('八步');
            element('tcCloseQwenOptimization').click();
            await choose(base);
            await open();
            const baseOK = mode.value === 'follow' && dit.value === 'conservative' && ref.value === '512' &&
              element('tcQwenUnavailable').textContent.includes('ANE');
            override(); dit.value = 'off'; ref.value = '1024'; done.click();
            await choose(flux);
            const fluxOK = button.hidden;
            await choose(base);
            await open();
            const temporaryOK = mode.value === 'temporary' && dit.value === 'off' && ref.value === '1024';
            mode.value = 'follow'; mode.dispatchEvent(new Event('change', { bubbles: true })); done.click();
            await open();
            const resetOK = mode.value === 'follow' && dit.value === 'conservative' && ref.value === '512';
            element('tcCloseQwenOptimization').click();
            await choose(turbo);
            return [turboOK, baseOK, fluxOK, temporaryOK, resetOK];
            """, arguments: ["base": baseID, "turbo": target, "flux": fluxID], in: nil, contentWorld: .page) as? [Bool]
        try require(dialogChecked == [true, true, true, true, true],
                    "Qwen configuration must follow same-weight settings, isolate temporary overrides, and reset: \(String(describing: dialogChecked))")
        let reopened = MiniAppRuntime(store: runtime.store, studio: runtime.studio, builtIn: bundled)
        let persisted = try await reopened.call("models.workbenchChoices", payload: [:], app: app) as? [String: Any]
        try require(persisted?["selected"] as? String == target && runtime.studio.draft.modelPaths[Qwen21Installation.modelID] == original,
                    "Workbench choice must survive reopening without altering the Creation draft")
        _ = try await runtime.call("models.selectWorkbench", payload: ["id": baseID], app: app)
        let browserAdapters = try await runtime.call("adapters.list", payload: [:], app: app, device: UUID()) as? [[String: Any]]
        try require(browserAdapters?.first?["id"] as? String == adapter.id, "Choosing ordinary Qwen must preserve the LAN Turbo installation")
        let baseShot = MiniAppShot(prompt: "Keep both subjects", references: [.init(mediaID: nil, shotIndex: nil, role: .person),
                                                                             .init(mediaID: nil, shotIndex: nil, role: .garment)],
                                   width: 512, height: 512, matchReferenceAspect: nil, canvasScale: nil, referencePixelBudget: nil,
                                   seed: nil, adapters: nil, label: nil, context: nil, fastDecode: nil)
        let assets = [StudioAsset(path: "/fixture/person.png", name: "Person", width: 512, height: 512),
                      StudioAsset(path: "/fixture/garment.png", name: "Garment", width: 512, height: 512)]
        let baseRequest = try baseShot.native(model: Qwen21Installation.modelID, variant: Qwen21Installation.modelID, steps: 40,
                                              output: directory.appendingPathComponent("base.png"), assets: assets, loras: [], workbenchModel: true)
        try require(baseRequest.steps == 40 && baseRequest.operation == "image.edit" && baseRequest.allow_approximation == nil &&
                    baseRequest.qwen21_reference_size == 1024 && baseRequest.qwen21_reference_pixel_budget == nil &&
                    baseRequest.inputs?.map(\.path) == assets.map(\.path),
                    "Original BF16 must preserve both references at standard size and use the exact base recipe")
        let basePreference = try unwrap(runtime.studio.qwenEditOptimization(for: base.path), "Missing saved BF16 editor preference")
        var tuned = baseRequest
        let tunedNotes = MiniAppRuntime.applyQwenEditOptimization(basePreference, to: &tuned, installation: base, assets: assets)
        try require(tuned.qwen21_dit_cache == "conservative" && tuned.qwen21_reference_size == 512 &&
                    tuned.allow_approximation == true && tunedNotes.count == 2 && tuned.steps == 40 &&
                    tuned.inputs?.map(\.path) == baseRequest.inputs?.map(\.path),
                    "Qualified BF16 edits should apply inherited settings with the existing sampler and reference order")
        var rectangle = baseRequest
        rectangle.height = 384
        let rectangleNotes = MiniAppRuntime.applyQwenEditOptimization(basePreference, to: &rectangle, installation: base, assets: assets)
        try require((rectangle.qwen21_dit_cache ?? "off") == "off" && rectangle.qwen21_reference_size == 1024 &&
                    rectangle.allow_approximation == nil && rectangleNotes.count == 2 && rectangleNotes.allSatisfy { $0.contains("512×512") },
                    "Incompatible canvas should preserve the standard route and report each reason")
        _ = try await runtime.call("models.selectWorkbench", payload: ["id": fluxID], app: app)
        let outfit = try await runtime.call("media.bundled", payload: ["path": "samples/demo-outfit.webp"], app: app) as! [String: Any]
        let pose = try await runtime.call("media.bundled", payload: ["path": "samples/demo-pose-front.webp"], app: app) as! [String: Any]
        let refs = [["mediaID": mediaID, "role": "person"], ["mediaID": outfit["id"]!, "role": "garment"],
                    ["mediaID": pose["id"]!, "role": "reference"]]
        var fluxRequest: [String: Any] = ["requestID": UUID().uuidString, "workflow": "test.flux", "engine": "flux2-klein-4b",
            "workbenchInstallationID": fluxID, "shots": [["prompt": "Combine the three subjects", "references": refs]]]
        let fluxPlan = try await runtime.call("workflow.plan", payload: fluxRequest, app: app) as? [String: Any]
        let plannedFlux = (fluxPlan?["jobs"] as? [[String: Any]])?.first
        try require(plannedFlux?["steps"] as? Int == 4 && plannedFlux?["referenceCount"] as? Int == 3 &&
                    plannedFlux?["referencePixelBudget"] == nil && plannedFlux?["referenceSize"] == nil,
                    "FLUX must plan three ordered references and four steps using its native resize")
        fluxRequest["engine"] = Qwen21Installation.turboID
        try await rejected("unsupportedModel") {
            try await runtime.call("workflow.plan", payload: fluxRequest, app: app)
        }
        do {
            // A sparse encoder larger than the staged budget remains selectable for the streamed route.
            let encoder = try FileHandle(forWritingTo: directory.appendingPathComponent("planning-encoder.safetensors"))
            defer { try? encoder.close() }
            let originalSize = try encoder.seekToEnd()
            try encoder.truncate(atOffset: ProcessInfo.processInfo.physicalMemory)
            _ = try await runtime.call("models.selectWorkbench", payload: ["id": initial], app: app)
            try encoder.truncate(atOffset: originalSize)
        }
        let unapproved: [String: Any] = ["requestID": UUID().uuidString, "workflow": "test.model",
            "engine": Qwen21Installation.turboID, "workbenchInstallationID": target,
            "shots": [["prompt": "Keep this portrait", "references": [["mediaID": mediaID, "role": "person"]],
                       "referencePixelBudget": 512 * 512, "adapters": [["id": adapter.id]]]]]
        try await rejected("invalidAdapter") {
            try await runtime.call("workflow.plan", payload: unapproved, app: app)
        }
        let request: [String: Any] = ["requestID": UUID().uuidString, "workflow": "test.model",
            "engine": Qwen21Installation.turboID, "workbenchInstallationID": target,
            "shots": [["prompt": "Keep this portrait", "references": [["mediaID": mediaID, "role": "person"]]]]]
        let plan = try await runtime.call("workflow.plan", payload: request, app: app) as? [String: Any]
        let plannedDefault = (plan?["jobs"] as? [[String: Any]])?.first
        try require(plannedDefault?["residency"] as? String == "component_staged" && plannedDefault?["referenceSize"] as? Int == 1024,
                    "The explicit BF16 choice should retain its full-sized reference path without a streaming budget")
        var stagedOverride = request
        stagedOverride["qwenOptimizationOverride"] = ["referenceSize": 512]
        let stagedPlan = try await runtime.call("workflow.plan", payload: stagedOverride, app: app) as? [String: Any]
        let stagedJob = (stagedPlan?["jobs"] as? [[String: Any]])?.first
        try require(stagedJob?["referenceSize"] as? Int == 512 && stagedJob?["referencePixelBudget"] == nil &&
                    stagedJob?["steps"] as? Int == 8 && runtime.studio.qwenEditOptimization(for: bf16.path)?.referenceSize == 1024,
                    "A staged Turbo override should change only the planned reference encoding")
        var stagedHistoryRequest = baseRequest
        stagedHistoryRequest.model_variant = Qwen21Installation.turboID
        stagedHistoryRequest.steps = 8
        let history = NativeJob(id: UUID(), createdAt: Date(), request: stagedHistoryRequest, state: "succeeded", phase: "complete",
                                completed: 8, total: 8, elapsed: 1, modelPath: bf16.path)
        try require(runtime.studio.reuse(history, preservingCurrentDraft: false) &&
                    runtime.studio.qwenEditOptimization(for: bf16.path)?.weightCacheMiB == 2048,
                    "Reusing a staged edit should preserve the same Turbo installation's separate streaming budget")
        var streamedHistoryRequest = stagedHistoryRequest
        streamedHistoryRequest.operation = "image.generate"
        streamedHistoryRequest.inputs = nil
        streamedHistoryRequest.residency = "streamed"
        streamedHistoryRequest.qwen21_stream_weight_budget_bytes = 1024 << 20
        let streamedHistory = NativeJob(id: UUID(), createdAt: Date(), request: streamedHistoryRequest,
                                       state: "succeeded", phase: "complete", completed: 8, total: 8, elapsed: 1,
                                       modelPath: bf16.path)
        try require(runtime.studio.reuse(streamedHistory, preservingCurrentDraft: false) &&
                    runtime.studio.qwenEditOptimization(for: bf16.path)?.weightCacheMiB == 1024,
                    "Reusing a streamed history with a budget should sync that budget without replacing the edit preferences")
        runtime.studio.draft = creationDraft
        var streamedOverride: [String: Any] = ["requestID": UUID().uuidString, "workflow": "test.optimize",
            "engine": Qwen21Installation.turboID, "workbenchInstallationID": initial,
            "qwenOptimizationOverride": ["referenceSize": 512, "weightCacheMiB": 1024, "ditCache": "fast"],
            "shots": [["prompt": "Keep this portrait", "references": [["mediaID": mediaID, "role": "person"]],
                       "referencePixelBudget": 512 * 512]]]
        let streamedPlan = try await runtime.call("workflow.plan", payload: streamedOverride, app: app) as? [String: Any]
        let streamedJob = (streamedPlan?["jobs"] as? [[String: Any]])?.first
        let streamedNotes = streamedJob?["optimizationNotes"] as? [String] ?? []
        try require(streamedJob?["steps"] as? Int == 8 && streamedJob?["residency"] as? String == "streamed" &&
                    streamedJob?["referencePixelBudget"] as? Int == 512 * 512 &&
                    streamedNotes.contains(where: { $0.contains("共享参考图预算") }) &&
                    streamedNotes.contains(where: { $0.contains("八步权重不支持") }) &&
                    streamedNotes.contains(where: { $0.contains("1024 MiB") }) &&
                    streamedNotes.contains(where: { $0.contains("原版 VAE") }),
                    "Streamed Turbo should retain its shared budget and explain incompatible overrides and Tiny VAE fallback")
        streamedOverride.removeValue(forKey: "workbenchInstallationID")
        try await rejected("permissionDenied") {
            try await runtime.call("workflow.plan", payload: streamedOverride, app: app, device: UUID(), managesHost: true)
        }
        try await rejected("permissionDenied") {
            try await runtime.call("workflow.plan", payload: request, app: app, device: UUID(), managesHost: true)
        }
        _ = try await runtime.call("models.selectWorkbench", payload: ["id": target], app: app)
        try manager.removeItem(at: bf16)
        try await rejected("modelMissing") {
            try await runtime.call("workflow.plan", payload: request, app: app)
        }
        let fallback = try await runtime.call("models.workbenchChoices", payload: [:], app: app) as? [String: Any]
        try require(fallback?["selected"] as? String == initial && (fallback?["choices"] as? [[String: String]])?.count == 3,
                    "A removed weight must fall back to an available Turbo installation")
    }

    static func unwrap<Value>(_ value: Value?, _ message: String) throws -> Value {
        guard let value else { throw Check(message) }
        return value
    }

    static func open(_ package: MiniAppPackage, _ runtime: MiniAppRuntime) async throws -> (MiniAppWebHost, WKWebView) {
        let host = MiniAppWebHost(package: package, runtime: runtime)
        let view = host.makeView()
        view.configuration.userContentController.addUserScript(WKUserScript(source: """
            window.miniAppTestErrors = [];
            window.addEventListener('error', e => miniAppTestErrors.push(e.message || e.target.src || e.target.href || 'load error'), true);
            window.addEventListener('securitypolicyviolation', e => miniAppTestErrors.push(e.violatedDirective + ': ' + e.blockedURI));
            """, injectionTime: .atDocumentStart, forMainFrameOnly: true))
        for _ in 0..<100 {
            try await Task.sleep(for: .milliseconds(100))
            if (try? await view.evaluateJavaScript("Boolean(window.TurboCider && document.readyState === 'complete')")) as? Bool == true {
                return (host, view)
            }
        }
        throw Check("WKWebView did not load \(package.id): \(String(describing: view.url)), \(runtime.message ?? "")")
    }
}
