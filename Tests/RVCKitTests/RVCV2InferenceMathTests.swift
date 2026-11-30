import XCTest
@testable import RVCKit

final class RVCV2InferenceMathTests: XCTestCase {
    func testHuBERTUpsamplingMatchesRVCNearestTwoTimesAlignment() throws {
        let values = (0..<(2 * 768)).map { Float($0) }
        let input = try RVCTensor(shape: [1, 2, 768], values: values)
        let output = try RVCV2FeatureAlignment.upsampleHuBERT2x(input)

        XCTAssertEqual(output.shape, [1, 4, 768])
        XCTAssertEqual(output.values[0], input.values[0], accuracy: 0.0001)
        XCTAssertEqual(output.values[768], input.values[0], accuracy: 0.0001)
        XCTAssertEqual(output.values[2 * 768], input.values[768], accuracy: 0.0001)
        XCTAssertEqual(output.values[3 * 768], input.values[768], accuracy: 0.0001)
    }

    func testRVCV2PitchUsesOfficialMelCoarseBinsAndPitchShift() throws {
        let track = try RVCV2PitchTrack(frequencies: [0, 220, 0], semitoneShift: 12)
        XCTAssertEqual(track.continuous.count, 3)
        XCTAssertEqual(track.continuous[0], 440, accuracy: 0.001)
        XCTAssertEqual(track.continuous[1], 440, accuracy: 0.001)
        XCTAssertEqual(track.continuous[2], 440, accuracy: 0.001)
        XCTAssertTrue(track.coarse.allSatisfy { (1...255).contains($0) })
    }

    func testUnvoicedPitchMapsToZeroContinuousAndMinimumCoarseBin() throws {
        let track = try RVCV2PitchTrack(frequencies: [0, 0, 0])
        XCTAssertEqual(track.continuous, [0, 0, 0])
        XCTAssertEqual(track.coarse, [1, 1, 1])
    }

    func testPitchRejectsInvalidValues() {
        XCTAssertThrowsError(try RVCV2PitchTrack(frequencies: [120, .nan]))
    }
}
