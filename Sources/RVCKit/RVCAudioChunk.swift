import Foundation

/// A mono floating-point audio chunk with an explicit sample rate.
public struct RVCAudioChunk: Sendable, Equatable {
    public let samples: [Float]
    public let sampleRate: Int

    public init(samples: [Float], sampleRate: Int) throws {
        guard !samples.isEmpty, sampleRate > 0 else {
            throw RVCError.invalidAudioBuffer
        }
        self.samples = samples
        self.sampleRate = sampleRate
    }

    public var duration: TimeInterval {
        Double(samples.count) / Double(sampleRate)
    }
}
