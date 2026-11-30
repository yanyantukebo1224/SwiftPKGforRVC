import Foundation

public enum RVCError: Error, LocalizedError, Sendable {
    case invalidConfiguration(String)
    case unsupportedModel(String)
    case runtimeUnavailable
    case invalidAudioBuffer
    case inferenceFailed(String)

    public var errorDescription: String? {
        switch self {
        case .invalidConfiguration(let message):
            return "Invalid RVC configuration: \(message)"
        case .unsupportedModel(let message):
            return "Unsupported RVC model: \(message)"
        case .runtimeUnavailable:
            return "The ONNX Runtime backend is not configured."
        case .invalidAudioBuffer:
            return "The audio buffer is empty or invalid."
        case .inferenceFailed(let message):
            return "RVC inference failed: \(message)"
        }
    }
}
