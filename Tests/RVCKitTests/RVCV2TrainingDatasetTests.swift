import XCTest
@testable import RVCKit

final class RVCV2TrainingDatasetTests: XCTestCase {
    func testCompactDatasetRoundTrip() throws {
        let directory = FileManager.default.temporaryDirectory
            .appendingPathComponent("rvc-v2-dataset-\(UUID().uuidString)", isDirectory: true)
        defer { try? FileManager.default.removeItem(at: directory) }

        let batch = try RVCV2TrainingBatch(
            phone: Array(repeating: 0.25, count: 768),
            pitch: [128],
            pitchF: [180],
            spectrogram: Array(repeating: 0.125, count: 4),
            waveform: [0.5, -0.5],
            latentNoise: Array(repeating: 0, count: 3),
            frames: 1,
            spectrogramChannels: 4,
            latentChannels: 3,
            segmentSamples: 2
        )
        let writer = try RVCV2TrainingDatasetWriter(
            directory: directory,
            frames: 1,
            spectrogramChannels: 4,
            segmentSamples: 2,
            latentChannels: 3
        )
        XCTAssertEqual(try writer.append(batch), 0)
        try writer.finish()

        let dataset = try RVCV2TrainingDataset(directory: directory)
        XCTAssertEqual(dataset.count, 1)
        let restored = try dataset.loadBatch(at: 0)
        XCTAssertEqual(restored.phone[0], 0.25, accuracy: 0.001)
        XCTAssertEqual(restored.pitch, [128])
        XCTAssertEqual(restored.pitchF[0], 180, accuracy: 0.1)
        XCTAssertEqual(restored.spectrogram[0], 0.125, accuracy: 0.001)
        XCTAssertEqual(restored.waveform[0], 0.5, accuracy: 0.001)
        XCTAssertEqual(restored.waveform[1], -0.5, accuracy: 0.001)
        XCTAssertEqual(restored.latentNoise.count, 3)
    }

    func testRejectsIncorrectFeatureShape() {
        XCTAssertThrowsError(try RVCV2TrainingBatch(
            phone: [0],
            pitch: [1],
            pitchF: [180],
            spectrogram: [0],
            waveform: [0],
            latentNoise: [0],
            frames: 1,
            spectrogramChannels: 1,
            latentChannels: 1,
            segmentSamples: 1
        ))
    }
}
