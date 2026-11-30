import Foundation

enum StudioMediaKind: String {
    case image, video

    init(path: String) {
        self = ["mp4", "mov", "m4v", "avi", "webm", "mkv"].contains(
            URL(fileURLWithPath: path).pathExtension.lowercased()) ? .video : .image
    }

    var title: String { self == .video ? "视频" : "图片" }
    var symbol: String { self == .video ? "film" : "photo" }
}

enum HistoryTaskStatus: String, CaseIterable {
    case all = "全部状态", active = "进行中", succeeded = "已完成", stopped = "已停止"

    func includes(_ job: NativeJob) -> Bool {
        switch self {
        case .all: true
        case .active: !job.isTerminal
        case .succeeded: job.state == "succeeded"
        case .stopped: job.isTerminal && job.state != "succeeded"
        }
    }
}

enum HistoryTaskSource: String, CaseIterable {
    case all = "全部来源", desktop = "Mac", browser = "网页", api = "API", miniApp = "应用"

    init(job: NativeJob) {
        if job.automationRequestJSON != nil { self = .api }
        else if job.webOrigin != nil || job.miniAppOrigin?.deviceID != nil { self = .browser }
        else if job.miniAppOrigin != nil { self = .miniApp }
        else { self = .desktop }
    }

    func includes(_ job: NativeJob) -> Bool { self == .all || self == Self(job: job) }
}

struct HistoryTaskQueue {
    let active: [NativeJob]
    let waiting: [NativeJob]
    let history: [NativeJob]

    init(jobs: [NativeJob]) {
        active = jobs.filter { !$0.isTerminal && $0.state != "queued" }
        // JobStore inserts new batches at the front and drains from the back.
        waiting = jobs.reversed().filter { $0.state == "queued" }
        history = jobs.filter(\.isTerminal)
    }

    static func canCancel(_ job: NativeJob, activeJobID: UUID?) -> Bool {
        job.state == "queued" || (job.id == activeJobID && ["preparing", "running"].contains(job.state))
    }

    static func latestWorkspaceJob(in jobs: [NativeJob], model: String, operation: String) -> NativeJob? {
        jobs.first {
            HistoryTaskSource(job: $0) == .desktop && $0.workflowID == nil &&
                $0.request.model == model && ($0.request.operation ?? "image.generate") == operation
        }
    }
}

enum HistoryMediaFilter: String, CaseIterable {
    case all = "全部媒体", image = "图片", video = "视频"

    func includes(_ job: NativeJob, matching query: String) -> Bool {
        guard self == .all || (self == .image ? job.outputMediaKind == .image : job.outputMediaKind == .video) else { return false }
        return query.isEmpty || job.request.prompt.localizedStandardContains(query)
    }
}

/// Selection follows the displayed order, keeping a stable anchor while Shift
/// extends or shrinks a range. Control/Command toggles individual items.
struct HistorySelection {
    private(set) var ids: Set<UUID> = []
    private(set) var anchor: UUID?

    mutating func select(_ id: UUID, orderedIDs: [UUID], toggle: Bool = false, range: Bool = false) {
        guard let end = orderedIDs.firstIndex(of: id) else { return }
        retain(Set(orderedIDs))
        if range, let anchor, let start = orderedIDs.firstIndex(of: anchor) {
            let interval = Set(orderedIDs[min(start, end)...max(start, end)])
            ids = toggle ? ids.union(interval) : interval
        } else {
            if toggle {
                if !ids.insert(id).inserted { ids.remove(id) }
            } else { ids = [id] }
            anchor = id
        }
    }

    mutating func selectAll(_ orderedIDs: [UUID]) {
        ids = Set(orderedIDs)
        anchor = orderedIDs.first
    }

    mutating func clear() { ids = []; anchor = nil }

    mutating func retain(_ available: Set<UUID>) {
        ids.formIntersection(available)
        if let anchor, !available.contains(anchor) { self.anchor = nil }
    }
}
