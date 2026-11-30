import Foundation

/// Backend abstraction so the public RVC pipeline is independent of the
/// concrete ONNX Runtime packaging used by Swift Playgrounds.
public protocol RVCInferenceBackend: Sendable {
    func run(
        modelURL: URL,
        inputs: [String: RVCTensor]
    ) async throws -> [String: RVCTensor]
}
