import XCTest
import MLX
@testable import RVCKit

final class RVCMLXSpeakerFeatureAdapterTrainerTests: XCTestCase {
    func testMLXTrainingUpdatesAndSavesAdapter() throws {
        let sourceValues = (0..<4 * 768).map { Float($0 % 7) / 7 }
        let targetValues = sourceValues.map { $0 * 1.4 + 0.2 }
        let source = try RVCTensor(shape: [1, 4, 768], values: sourceValues)
        let target = try RVCTensor(shape: [1, 4, 768], values: targetValues)
        let pair = try RVCSpeakerFeatureTrainingPair(source: source, target: target)
        var trainer = try RVCMLXSpeakerFeatureAdapterTrainer()

        let report = try trainer.train(pairs: [pair], epochs: 80, learningRate: 0.02)
        XCTAssertEqual(report.completedSteps, 80)
        XCTAssertLessThan(report.finalLoss, report.initialLoss)

        let checkpoint = FileManager.default.temporaryDirectory
            .appendingPathComponent("rvc-mlx-adapter-\(UUID().uuidString).json")
        defer { try? FileManager.default.removeItem(at: checkpoint) }
        try trainer.saveCheckpoint(to: checkpoint)
        let restored = try RVCMLXSpeakerFeatureAdapterTrainer.loadCheckpoint(from: checkpoint)
        let adapted = try restored.makeAdapter().apply(to: source)
        XCTAssertEqual(adapted.shape, source.shape)
        XCTAssertTrue(adapted.values.allSatisfy(\.isFinite))
    }
}
