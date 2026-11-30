import XCTest
@testable import RVCKit

final class RVCSpeakerFeatureAdapterTests: XCTestCase {
    func testTrainingStepReducesFeatureError() throws {
        var adapter = try RVCSpeakerFeatureAdapter(featureDimension: 2)
        let input = try RVCTensor(shape: [2, 2], values: [1, 2, 3, 4])
        let target = try RVCTensor(shape: [2, 2], values: [2, 4, 6, 8])
        let before = try adapter.apply(to: input)
        let initialLoss = zip(before.values, target.values).reduce(Float.zero) {
            $0 + ($1.0 - $1.1) * ($1.0 - $1.1)
        }
        for _ in 0..<100 {
            _ = try adapter.trainStep(input: input, target: target, learningRate: 0.01)
        }
        let after = try adapter.apply(to: input)
        let finalLoss = zip(after.values, target.values).reduce(Float.zero) {
            $0 + ($1.0 - $1.1) * ($1.0 - $1.1)
        }
        XCTAssertLessThan(finalLoss, initialLoss)
    }

    func testAdapterRejectsMismatchedFeatureDimension() throws {
        let adapter = try RVCSpeakerFeatureAdapter(featureDimension: 3)
        let tensor = try RVCTensor(shape: [1, 2], values: [1, 2])
        XCTAssertThrowsError(try adapter.apply(to: tensor))
    }
}
