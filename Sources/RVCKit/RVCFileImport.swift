import Foundation

/// Copies a file or directory selected through the iOS document picker into app-owned storage.
/// Security-scoped access and file coordination remain active for the entire copy operation.
public enum RVCFileImport {
    private final class ErrorBox: @unchecked Sendable {
        private let lock = NSLock()
        private var stored: Error?

        func set(_ error: Error) {
            lock.lock()
            stored = error
            lock.unlock()
        }

        func get() -> Error? {
            lock.lock()
            defer { lock.unlock() }
            return stored
        }
    }

    public static func copy(from source: URL, to destination: URL) throws {
        guard source.isFileURL, destination.isFileURL,
              source.standardizedFileURL != destination.standardizedFileURL else {
            throw RVCError.invalidConfiguration("Import source and destination must be different local file URLs.")
        }

        let didStartAccess = source.startAccessingSecurityScopedResource()
        defer {
            if didStartAccess { source.stopAccessingSecurityScopedResource() }
        }

        let fileManager = FileManager.default
        let parent = destination.deletingLastPathComponent()
        try fileManager.createDirectory(at: parent, withIntermediateDirectories: true)

        // Stage the copy first so a failed import never destroys the previously imported model.
        let staging = parent.appendingPathComponent(".rvc-import-\(UUID().uuidString)")
        defer { try? fileManager.removeItem(at: staging) }

        let coordinator = NSFileCoordinator(filePresenter: nil)
        let coordinationFailure = ErrorBox()
        var coordinationError: NSError?
        coordinator.coordinate(readingItemAt: source, options: [], error: &coordinationError) { readableURL in
            do {
                try FileManager.default.copyItem(at: readableURL, to: staging)
            } catch {
                coordinationFailure.set(error)
            }
        }

        if let coordinationError { throw coordinationError }
        if let copyError = coordinationFailure.get() { throw copyError }

        if fileManager.fileExists(atPath: destination.path) {
            try fileManager.removeItem(at: destination)
        }
        try fileManager.moveItem(at: staging, to: destination)
    }
}
