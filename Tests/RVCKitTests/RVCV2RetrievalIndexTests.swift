import XCTest
@testable import RVCKit

final class RVCV2RetrievalIndexTests: XCTestCase {
    func testBuildAndBlendCompactIndex() throws {
        let directory = FileManager.default.temporaryDirectory
            .appendingPathComponent("rvc-v2-index-\(UUID().uuidString)", isDirectory: true)
        defer { try? FileManager.default.removeItem(at: directory) }
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)

        let datasetDirectory = directory.appendingPathComponent("dataset", isDirectory: true)
        let batch = try RVCV2TrainingBatch(
            phone: Array(repeating: 0.25, count: 768),
            pitch: [120],
            pitchF: [220],
            spectrogram: [0.1, 0.2],
            waveform: [0.1, 0.2],
            latentNoise: Array(repeating: 0, count: 3),
            frames: 1,
            spectrogramChannels: 2,
            latentChannels: 3,
            segmentSamples: 2
        )
        let writer = try RVCV2TrainingDatasetWriter(
            directory: datasetDirectory,
            frames: 1,
            spectrogramChannels: 2,
            segmentSamples: 2,
            latentChannels: 3
        )
        _ = try writer.append(batch)
        try writer.finish()
        let dataset = try RVCV2TrainingDataset(directory: datasetDirectory)

        let indexURL = directory.appendingPathComponent("retrieval_index.rvcidx")
        XCTAssertEqual(try RVCV2RetrievalIndexBuilder.build(
            from: dataset,
            to: indexURL,
            maximumVectors: 8
        ), 1)

        let index = try RVCV2RetrievalIndex(url: indexURL)
        let query = try RVCTensor(shape: [1, 1, 768], values: Array(repeating: 0, count: 768))
        let blended = try index.blend(query, indexRate: 1)
        XCTAssertEqual(blended.shape, [1, 1, 768])
        XCTAssertEqual(blended.values[0], 0.25, accuracy: 0.001)
        XCTAssertEqual(index.vectorCount, 1)
    }
}
