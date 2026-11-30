import Foundation

/// Content encoders such as HuBERT must be supplied as compatible local models.
public protocol RVCContentEncoding: Sendable {
    func encodeContent(_ audio: RVCAudioChunk) async throws -> RVCTensor
}

/// Generator execution is separate from content and pitch extraction.
public protocol RVCGeneratorRunning: Sendable {
    func generate(content: RVCTensor, f0: [Float]?, speakerID: Int) async throws -> RVCTensor
}

/// Explicit stages make it possible to swap HuBERT/RMVPE/ONNX implementations independently.
public struct RVCConversionStages: Sendable {
    public let contentEncoder: any RVCContentEncoding
    public let pitchEstimator: any RVCF0Estimating
    public let generator: any RVCGeneratorRunning

    public init(contentEncoder: any RVCContentEncoding,
                pitchEstimator: any RVCF0Estimating,
                generator: any RVCGeneratorRunning) {
        self.contentEncoder = contentEncoder
        self.pitchEstimator = pitchEstimator
        self.generator = generator
    }

    public func convert(_ audio: RVCAudioChunk, speakerID: Int, useF0: Bool = true) async throws -> RVCTensor {
        guard speakerID >= 0 else {
            throw RVCError.invalidConfiguration("Speaker ID cannot be negative.")
        }
        let content = try await contentEncoder.encodeContent(audio)
        let pitch = useF0 ? try estimateFramePitch(audio) : nil
        return try await generator.generate(content: content, f0: pitch, speakerID: speakerID)
    }

    private func estimateFramePitch(_ audio: RVCAudioChunk) throws -> [Float] {
        let frameLength = max(256, audio.sampleRate / 25)
        let hopLength = max(80, audio.sampleRate / 100)
        let frames = try RVCSignalProcessor.frames(audio.samples, frameLength: frameLength, hopLength: hopLength)
        return try frames.map { try pitchEstimator.estimate($0, sampleRate: audio.sampleRate) ?? 0 }
    }
}
