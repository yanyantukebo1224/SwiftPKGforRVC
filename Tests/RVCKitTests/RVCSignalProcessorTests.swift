import XCTest
@testable import RVCKit

final class RVCSignalProcessorTests: XCTestCase {
    func testResampleOutputLength() throws {
        let input = (0..<480).map { Float($0) / 480 }
        let output = try RVCSignalProcessor.resample(input, from: 48_000, to: 24_000)
        XCTAssertEqual(output.count, 240)
    }

    func testBandLimitedResamplingPreservesPassbandAndSuppressesAliasing() throws {
        let inputRate = 48_000
        let duration = 0.1
        let passband = (0..<Int(Double(inputRate) * duration)).map { index in
            sin(2 * Float.pi * 1_000 * Float(index) / Float(inputRate))
        }
        let stopband = (0..<Int(Double(inputRate) * duration)).map { index in
            sin(2 * Float.pi * 12_000 * Float(index) / Float(inputRate))
        }
        let passOutput = try RVCSignalProcessor.resample(passband, from: inputRate, to: 16_000)
        let stopOutput = try RVCSignalProcessor.resample(stopband, from: inputRate, to: 16_000)
        let passRMS = sqrt(passOutput.reduce(0.0) { $0 + Double($1 * $1) } / Double(passOutput.count))
        let stopRMS = sqrt(stopOutput.reduce(0.0) { $0 + Double($1 * $1) } / Double(stopOutput.count))
        XCTAssertGreaterThan(passRMS, 0.6)
        XCTAssertLessThan(stopRMS, 0.08)
    }

    func testNormalizeRemovesDCOffset() throws {
        let output = try RVCSignalProcessor.normalize([2, 2, 2])
        XCTAssertTrue(output.allSatisfy { abs($0) < 1e-6 })
    }

    func testFramesPadsFinalFrame() throws {
        let frames = try RVCSignalProcessor.frames([1, 2, 3, 4, 5], frameLength: 4, hopLength: 3)
        XCTAssertEqual(frames.count, 2)
        XCTAssertEqual(frames[1], [4, 5, 0, 0])
    }

    func testYINEstimatesSineFrequency() throws {
        let sampleRate = 16_000
        let frequency: Float = 220
        let samples = (0..<2_048).map { index in
            sin(2 * Float.pi * frequency * Float(index) / Float(sampleRate))
        }
        let estimate = try RVCYINF0Estimator().estimate(samples, sampleRate: sampleRate)
        XCTAssertNotNil(estimate)
        XCTAssertEqual(estimate!, frequency, accuracy: 8)
    }

    func testRealtimeBufferDropsOldestSamplesOnOverflow() throws {
        let buffer = try RVCRealtimeBuffer(capacity: 5)
        try buffer.append([1, 2, 3, 4])
        try buffer.append([5, 6, 7])
        XCTAssertEqual(try buffer.read(maximumCount: 5), [3, 4, 5, 6, 7])
    }
}
