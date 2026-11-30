import XCTest
@testable import RVCKit

final class RVCKitTests: XCTestCase {
    func testDefaultConfiguration() throws {
        let configuration = RVCConfiguration()
        XCTAssertEqual(configuration.version, .v2)
        XCTAssertEqual(configuration.sampleRate, 40_000)
        XCTAssertEqual(configuration.featureDimension, 768)
        XCTAssertTrue(configuration.usesF0)
        XCTAssertNoThrow(try configuration.validate())
    }

    func testConfigurationRejectsInvalidHopLength() {
        XCTAssertThrowsError(try RVCConfiguration(hopLength: 0).validate())
    }

    func testAudioChunkDurationAndPeak() throws {
        let chunk = try RVCAudioChunk(samples: [0, -0.5, 0.25, 1], sampleRate: 40_000)
        XCTAssertEqual(chunk.duration, 0.0001, accuracy: 0.000001)
        XCTAssertEqual(chunk.peakLevel, 1)
    }

    func testAudioChunkRejectsNonFiniteSamples() {
        XCTAssertThrowsError(try RVCAudioChunk(samples: [0, .nan], sampleRate: 48_000))
        XCTAssertThrowsError(try RVCAudioChunk(samples: [0, .infinity], sampleRate: 48_000))
    }

    func testMetadataRoundTripAndValidation() throws {
        let metadata = RVCModelMetadata()
        let encoded = try JSONEncoder().encode(metadata)
        let decoded = try JSONDecoder().decode(RVCModelMetadata.self, from: encoded)
        XCTAssertEqual(decoded, metadata)
        XCTAssertNoThrow(try decoded.validate())
    }

    func testMetadataRejectsDuplicateInputNames() {
        let metadata = RVCModelMetadata(generatorInputNames: ["phone", "phone"])
        XCTAssertThrowsError(try metadata.validate())
    }
}
