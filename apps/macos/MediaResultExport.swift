import Foundation
import Darwin

enum MediaResultExport {
    static func copy(from source: URL, to destination: URL) throws {
        let input = source.resolvingSymlinksInPath()
        guard try input.resourceValues(forKeys: [.isRegularFileKey]).isRegularFile == true else {
            throw CocoaError(.fileReadUnknown, userInfo: [NSURLErrorKey: source])
        }
        let fileManager = FileManager.default
        // Stage beside the destination so a failed copy leaves any existing export intact.
        let staging = destination.deletingLastPathComponent()
            .appendingPathComponent(".tc-export-\(UUID())", isDirectory: true)
        try fileManager.createDirectory(at: staging, withIntermediateDirectories: false,
                                        attributes: [.posixPermissions: 0o700])
        defer { try? fileManager.removeItem(at: staging) }
        let copy = staging.appendingPathComponent(destination.lastPathComponent)
        try fileManager.copyItem(at: input, to: copy)
        guard rename(copy.path, destination.path) == 0 else {
            throw POSIXError(POSIXErrorCode(rawValue: errno) ?? .EIO)
        }
    }
}

@MainActor final class MediaResultExports {
    private var pending: [UUID: Task<Bool, Never>] = [:]
    private var termination: Task<Bool, Never>?
    var isFinishing: Bool { termination != nil }

    func start(_ export: @escaping @MainActor () async -> Bool) {
        guard !isFinishing else { return }
        let id = UUID()
        pending[id] = Task {
            defer { pending.removeValue(forKey: id) }
            return await export()
        }
    }

    func finishForTermination() -> Task<Bool, Never>? {
        if let termination { return termination }
        let exports = Array(pending.values)
        guard !exports.isEmpty else { return nil }
        let completion = Task {
            defer { termination = nil }
            var succeeded = true
            for export in exports {
                if !(await export.value) { succeeded = false }
            }
            return succeeded
        }
        termination = completion
        return completion
    }
}
