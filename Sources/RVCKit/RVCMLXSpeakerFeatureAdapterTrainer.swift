import Foundation
import MLX

/// MLX-autograd trainer for the lightweight 768-D HuBERT feature adapter.
/// The trained parameters are serialized in the same JSON format consumed by RVCKit inference.
public struct RVCMLXSpeakerFeatureAdapterTrainer: Sendable {
    public private(set) var scale: [Float]
    public private(set) var bias: [Float]

    public var featureDimension: Int { scale.count }

    public init(featureDimension: Int = 768) throws {
        guard featureDimension > 0 else {
            throw RVCError.invalidConfiguration("Feature dimension must be positive.")
        }
        self.scale = Array(repeating: 1, count: featureDimension)
        self.bias = Array(repeating: 0, count: featureDimension)
    }

    public init(adapter: RVCSpeakerFeatureAdapter) {
        self.scale = adapter.scale
        self.bias = adapter.bias
    }

    @discardableResult
    public mutating func trainStep(
        source: RVCTensor,
        target: RVCTensor,
        learningRate: Float
    ) throws -> Float {
        guard source.shape == target.shape,
              source.shape.last == featureDimension,
              learningRate.isFinite, learningRate > 0,
              source.values.allSatisfy { $0.isFinite },
              target.values.allSatisfy(\.isFinite) else {
            throw RVCError.invalidConfiguration("MLX feature-adaptation batch dimensions or values are invalid.")
        }

        let dimension = featureDimension
        let sourceArray = MLXArray(converting: source.values.map(Double.init), source.shape)
        let targetArray = MLXArray(converting: target.values.map(Double.init), target.shape)
        let parameters = MLXArray(converting: (scale + bias).map(Double.init), [dimension * 2])

        let lossFunction: (MLXArray) -> MLXArray = { parameters in
            let currentScale = parameters[0..<dimension]
            let currentBias = parameters[dimension...]
            let prediction = sourceArray * currentScale + currentBias
            return MLX.mean((prediction - targetArray).square())
        }

        let loss = lossFunction(parameters).item(Float.self)
        let gradients = grad(lossFunction)(parameters)
        let updated = parameters - gradients * learningRate
        MLX.eval(updated)
        let values = updated.asArray(Float.self)
        guard values.count == dimension * 2, values.allSatisfy(\.isFinite), loss.isFinite else {
            throw RVCError.inferenceFailed("MLX speaker-adaptation update produced invalid parameters.")
        }
        self.scale = Array(values.prefix(dimension))
        self.bias = Array(values.suffix(dimension))
        return loss
    }

    public mutating func train(
        pairs: [RVCSpeakerFeatureTrainingPair],
        epochs: Int = 1,
        learningRate: Float = 1e-4,
        progress: (@Sendable (Int, Int, Float) -> Void)? = nil
    ) throws -> RVCSpeakerFeatureTrainingReport {
        guard !pairs.isEmpty, epochs > 0, learningRate.isFinite, learningRate > 0 else {
            throw RVCError.invalidConfiguration("MLX training requires aligned feature pairs, positive epochs, and a finite learning rate.")
        }
        let totalSteps = pairs.count * epochs
        var initialLoss: Float?
        var finalLoss: Float = .infinity
        var step = 0
        for _ in 0..<epochs {
            for pair in pairs {
                let loss = try trainStep(source: pair.source, target: pair.target, learningRate: learningRate)
                if initialLoss == nil { initialLoss = loss }
                finalLoss = loss
                step += 1
                progress?(step, totalSteps, loss)
            }
        }
        return RVCSpeakerFeatureTrainingReport(
            completedSteps: step,
            initialLoss: initialLoss ?? finalLoss,
            finalLoss: finalLoss
        )
    }

    public func makeAdapter() throws -> RVCSpeakerFeatureAdapter {
        try RVCSpeakerFeatureAdapter(scale: scale, bias: bias)
    }

    public func saveCheckpoint(to url: URL) throws {
        try makeAdapter().save(to: url)
    }

    public static func loadCheckpoint(from url: URL) throws -> RVCMLXSpeakerFeatureAdapterTrainer {
        RVCMLXSpeakerFeatureAdapterTrainer(adapter: try RVCSpeakerFeatureAdapter.load(from: url))
    }
}
