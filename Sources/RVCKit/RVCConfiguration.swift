import Foundation

/// Configuration shared by the RVC inference and audio pipeline.
public struct RVCConfiguration: Sendable, Equatable {
    public enum Version: String, Sendable {
        case v1
        case v2
    }

    public var version: Version
    public var sampleRate: Int
    public var hopLength: Int
    public var featureDimension: Int
    public var usesF0: Bool

    public init(
        version: Version = .v2,
        sampleRate: Int = 40_000,
        hopLength: Int = 160,
        featureDimension: Int = 768,
        usesF0: Bool = true
    ) {
        self.version = version
        self.sampleRate = sampleRate
        self.hopLength = hopLength
        self.featureDimension = featureDimension
        self.usesF0 = usesF0
    }
}
