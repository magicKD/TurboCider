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
