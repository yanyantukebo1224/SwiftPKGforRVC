import XCTest
@testable import RVCKit

final class RVCKitTests: XCTestCase {
    func testDefaultConfiguration() {
        let configuration = RVCConfiguration()
        XCTAssertEqual(configuration.version, .v2)
        XCTAssertEqual(configuration.sampleRate, 40_000)
        XCTAssertEqual(configuration.featureDimension, 768)
        XCTAssertTrue(configuration.usesF0)
    }

    func testAudioChunkDuration() throws {
        let chunk = try RVCAudioChunk(
            samples: Array(repeating: 0, count: 4_800),
            sampleRate: 48_000
        )
        XCTAssertEqual(chunk.duration, 0.1, accuracy: 0.0001)
    }

    func testMetadataRoundTrip() throws {
        let metadata = RVCModelMetadata()
        let encoded = try JSONEncoder().encode(metadata)
        let decoded = try JSONDecoder().decode(RVCModelMetadata.self, from: encoded)
        XCTAssertEqual(decoded, metadata)
    }
}
