import XCTest
@testable import RVCKit

final class RVCFileImportTests: XCTestCase {
    func testCopiesDirectoryAndNestedFiles() throws {
        let root = FileManager.default.temporaryDirectory
            .appendingPathComponent("RVCFileImportTests-\(UUID().uuidString)", isDirectory: true)
        let source = root.appendingPathComponent("source", isDirectory: true)
        let destination = root.appendingPathComponent("destination", isDirectory: true)
        defer { try? FileManager.default.removeItem(at: root) }

        let nested = source.appendingPathComponent("nested", isDirectory: true)
        try FileManager.default.createDirectory(at: nested, withIntermediateDirectories: true)
        let payload = Data("model-data".utf8)
        try payload.write(to: nested.appendingPathComponent("weights.bin"))

        try RVCFileImport.copy(from: source, to: destination)

        let copied = try Data(contentsOf: destination.appendingPathComponent("nested/weights.bin"))
        XCTAssertEqual(copied, payload)
    }

    func testFailedImportPreservesExistingDestination() throws {
        let root = FileManager.default.temporaryDirectory
            .appendingPathComponent("RVCFileImportTests-\(UUID().uuidString)", isDirectory: true)
        let source = root.appendingPathComponent("missing")
        let destination = root.appendingPathComponent("destination")
        defer { try? FileManager.default.removeItem(at: root) }
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
        try Data("old".utf8).write(to: destination)

        XCTAssertThrowsError(try RVCFileImport.copy(from: source, to: destination))
        XCTAssertEqual(try Data(contentsOf: destination), Data("old".utf8))
    }
}
