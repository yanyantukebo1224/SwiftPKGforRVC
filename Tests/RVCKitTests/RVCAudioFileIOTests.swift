import XCTest
import AVFoundation
@testable import RVCKit

final class RVCAudioFileIOTests: XCTestCase {
    func testWritesAndReadsMonoFloatWAV() throws {
        let root = FileManager.default.temporaryDirectory
            .appendingPathComponent(UUID().uuidString, isDirectory: true)
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: root) }

        let expected = try RVCAudioChunk(
            samples: (0..<4_800).map { Float(sin(Double($0) * 0.04) * 0.2) },
            sampleRate: 48_000
        )
        let url = root.appendingPathComponent("roundtrip.wav")
        try RVCAudioFileIO.writeWAV(expected, to: url)
        let actual = try RVCAudioFileIO.readMono(from: url)

        XCTAssertEqual(actual.sampleRate, expected.sampleRate)
        XCTAssertEqual(actual.samples.count, expected.samples.count)
        for index in expected.samples.indices {
            XCTAssertEqual(actual.samples[index], expected.samples[index], accuracy: 0.0001)
        }
    }
}
