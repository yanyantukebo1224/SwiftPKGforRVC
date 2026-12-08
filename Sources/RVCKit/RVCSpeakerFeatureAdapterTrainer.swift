import Foundation

/// One aligned HuBERT feature pair for lightweight speaker-feature adaptation.
/// Source and target clips should contain the same spoken content and have matching tensor shapes.
public struct RVCSpeakerFeatureTrainingPair: Sendable {
    public let source: RVCTensor
    public let target: RVCTensor

    public init(source: RVCTensor, target: RVCTensor) throws {
        guard source.shape == target.shape, source.shape.count >= 2,
              source.shape.last == 768 else {
            throw RVCError.invalidConfiguration("Speaker adaptation requires aligned 768-D feature tensors.")
        }
        self.source = source
        self.target = target
    }
}

public struct RVCSpeakerFeatureTrainingReport: Sendable, Equatable {
    public let completedSteps: Int
    public let initialLoss: Float
    public let finalLoss: Float
}

/// CPU-friendly on-device trainer for the small affine HuBERT feature adapter.
/// This is lightweight adaptation, not full RVC generator/discriminator GAN training.
public struct RVCSpeakerFeatureAdapterTrainer: Sendable {
    public private(set) var adapter: RVCSpeakerFeatureAdapter

    public init(adapter: RVCSpeakerFeatureAdapter) {
        self.adapter = adapter
    }

    public init() throws {
        self.adapter = try RVCSpeakerFeatureAdapter(featureDimension: 768)
    }

    public mutating func train(
        pairs: [RVCSpeakerFeatureTrainingPair],
        epochs: Int = 1,
        learningRate: Float = 1e-4,
        progress: (@Sendable (Int, Int, Float) -> Void)? = nil
    ) throws -> RVCSpeakerFeatureTrainingReport {
        guard !pairs.isEmpty, epochs > 0, learningRate.isFinite, learningRate > 0 else {
            throw RVCError.invalidConfiguration("Training requires aligned feature pairs, positive epochs, and a finite learning rate.")
        }
        let totalSteps = pairs.count * epochs
        var initialLoss: Float?
        var finalLoss: Float = .infinity
        var step = 0
        for _ in 0..<epochs {
            for pair in pairs {
                let loss = try adapter.trainStep(
                    input: pair.source,
                    target: pair.target,
                    learningRate: learningRate
                )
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

    public func saveCheckpoint(to url: URL) throws {
        try adapter.save(to: url)
    }

    public static func loadCheckpoint(from url: URL) throws -> RVCSpeakerFeatureAdapterTrainer {
        RVCSpeakerFeatureAdapterTrainer(adapter: try RVCSpeakerFeatureAdapter.load(from: url))
    }
}
