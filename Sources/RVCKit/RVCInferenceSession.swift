import Foundation

/// Runtime-independent session facade. A concrete ONNX Runtime adapter is supplied by the app.
public struct RVCInferenceSession: Sendable {
    public let modelURL: URL
    public let metadata: RVCModelMetadata
    private let backend: any RVCInferenceBackend

    public init(modelURL: URL, metadata: RVCModelMetadata,
                backend: any RVCInferenceBackend) throws {
        try metadata.validate()
        guard modelURL.isFileURL else {
            throw RVCError.unsupportedModel("The model URL must point to a local file.")
        }
        self.modelURL = modelURL
        self.metadata = metadata
        self.backend = backend
    }

    /// Runs a generator graph with caller-prepared named tensors.
    public func runGenerator(inputs: [String: RVCTensor]) async throws -> [String: RVCTensor] {
        guard !inputs.isEmpty else {
            throw RVCError.invalidConfiguration("At least one generator input is required.")
        }
        let missing = Set(metadata.generatorInputNames).subtracting(Set(inputs.keys)).sorted()
        guard missing.isEmpty else {
            throw RVCError.invalidConfiguration("Missing generator inputs: \(missing.joined(separator: ", ")).")
        }
        let outputs = try await backend.run(modelURL: modelURL, inputs: inputs)
        let missingOutputs = Set(metadata.generatorOutputNames).subtracting(Set(outputs.keys))
        guard missingOutputs.isEmpty else {
            throw RVCError.inferenceFailed("Backend omitted declared outputs: \(missingOutputs.sorted().joined(separator: ", ")).")
        }
        return outputs
    }
}
