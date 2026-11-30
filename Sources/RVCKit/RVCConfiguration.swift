import Foundation

public struct RVCConfiguration: Sendable, Equatable {
    public enum Version: String, Sendable { case v1, v2 }
    public var version: Version
    public var sampleRate: Int
    public var hopLength: Int
    public var featureDimension: Int
    public var usesF0: Bool

    public init(version: Version = .v2, sampleRate: Int = 40_000,
                hopLength: Int = 160, featureDimension: Int = 768,
                usesF0: Bool = true) {
        self.version = version
        self.sampleRate = sampleRate
        self.hopLength = hopLength
        self.featureDimension = featureDimension
        self.usesF0 = usesF0
    }

    public func validate() throws {
        guard [32_000, 40_000, 48_000].contains(sampleRate) else {
            throw RVCError.invalidConfiguration("Unsupported sample rate: \(sampleRate).")
        }
        guard hopLength > 0, featureDimension > 0 else {
            throw RVCError.invalidConfiguration("Hop length and feature dimension must be positive.")
        }
    }
}
