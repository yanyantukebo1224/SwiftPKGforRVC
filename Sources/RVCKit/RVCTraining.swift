import Foundation

public struct RVCTrainingConfiguration: Sendable, Equatable {
    public var learningRate: Float
    public var batchSize: Int
    public var epochs: Int
    public var checkpointInterval: Int

    public init(learningRate: Float = 1e-4, batchSize: Int = 2, epochs: Int = 1, checkpointInterval: Int = 100) {
        self.learningRate = learningRate
        self.batchSize = batchSize
        self.epochs = epochs
        self.checkpointInterval = checkpointInterval
    }

    public func validate() throws {
        guard learningRate.isFinite, learningRate > 0,
              batchSize > 0, epochs > 0, checkpointInterval > 0 else {
            throw RVCError.invalidConfiguration("Training parameters must be positive and finite.")
        }
    }
}

/// A training example stores paths/metadata rather than retaining large waveforms in RAM.
public struct RVCTrainingExample: Codable, Sendable, Equatable {
    public let audioFileName: String
    public let speakerID: Int
    public init(audioFileName: String, speakerID: Int) throws {
        guard !audioFileName.isEmpty, speakerID >= 0 else {
            throw RVCError.invalidConfiguration("Training example needs a filename and non-negative speaker ID.")
        }
        self.audioFileName = audioFileName
        self.speakerID = speakerID
    }
}

public struct RVCTrainingProgress: Sendable, Equatable {
    public let epoch: Int
    public let step: Int
    public let loss: Float
}

/// The backend owns gradients and optimizer state. ONNX inference sessions cannot train by themselves.
public protocol RVCOnDeviceTrainingBackend: Sendable {
    func train(examples: [RVCTrainingExample],
               configuration: RVCTrainingConfiguration,
               progress: @escaping @Sendable (RVCTrainingProgress) -> Void) async throws
    func saveCheckpoint(to url: URL) async throws
    func loadCheckpoint(from url: URL) async throws
}

/// Coordinates a training run without tying RVCKit to a specific training runtime.
public struct RVCTrainer: Sendable {
    private let backend: any RVCOnDeviceTrainingBackend
    public init(backend: any RVCOnDeviceTrainingBackend) { self.backend = backend }

    public func train(examples: [RVCTrainingExample],
                      configuration: RVCTrainingConfiguration,
                      progress: @escaping @Sendable (RVCTrainingProgress) -> Void = { _ in }) async throws {
        try configuration.validate()
        guard !examples.isEmpty else {
            throw RVCError.invalidConfiguration("At least one training example is required.")
        }
        try await backend.train(examples: examples, configuration: configuration, progress: progress)
    }

    public func saveCheckpoint(to url: URL) async throws {
        guard url.isFileURL else { throw RVCError.invalidConfiguration("Checkpoint URL must be local.") }
        try await backend.saveCheckpoint(to: url)
    }

    public func loadCheckpoint(from url: URL) async throws {
        guard url.isFileURL else { throw RVCError.invalidConfiguration("Checkpoint URL must be local.") }
        try await backend.loadCheckpoint(from: url)
    }
}
