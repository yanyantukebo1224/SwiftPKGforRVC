import XCTest
@testable import RVCKit

final class RVCSpeakerFeatureAdapterTrainerTests: XCTestCase {
    func testTrainingReducesAlignedFeatureLossAndPersistsAdapter() throws {
        let sourceValues = (0..<4 * 768).map { Float($0 % 7) / 7 }
        let targetValues = sourceValues.map { $0 * 1.4 + 0.2 }
        let source = try RVCTensor(shape: [1, 4, 768], values: sourceValues)
        let target = try RVCTensor(shape: [1, 4, 768], values: targetValues)
        let pair = try RVCSpeakerFeatureTrainingPair(source: source, target: target)
        var trainer = try RVCSpeakerFeatureAdapterTrainer()

        let report = try trainer.train(pairs: [pair], epochs: 80, learningRate: 0.02)
        XCTAssertEqual(report.completedSteps, 80)
        XCTAssertLessThan(report.finalLoss, report.initialLoss)

        let checkpoint = FileManager.default.temporaryDirectory
            .appendingPathComponent("rvc-adapter-\(UUID().uuidString).json")
        defer { try? FileManager.default.removeItem(at: checkpoint) }
        try trainer.saveCheckpoint(to: checkpoint)
        let restored = try RVCSpeakerFeatureAdapterTrainer.loadCheckpoint(from: checkpoint)
        let adapted = try restored.adapter.apply(to: source)
        XCTAssertEqual(adapted.shape, source.shape)
        XCTAssertTrue(adapted.values.allSatisfy(\.isFinite))
    }
}
