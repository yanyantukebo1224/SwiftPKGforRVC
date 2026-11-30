import Foundation

/// Describes the tensors and runtime contract expected by an exported RVC model.
/// This is metadata only; it does not attempt to interpret arbitrary PyTorch pickle data.
public struct RVCModelMetadata: Codable, Sendable, Equatable {
    public var formatVersion: Int
    public var modelVersion: String
    public var sampleRate: Int
    public var featureDimension: Int
    public var usesF0: Bool
    public var generatorInputNames: [String]
    public var generatorOutputNames: [String]

    public init(
        formatVersion: Int = 1,
        modelVersion: String = "v2",
        sampleRate: Int = 40_000,
        featureDimension: Int = 768,
        usesF0: Bool = true,
        generatorInputNames: [String] = ["phone", "phone_lengths", "pitch", "pitchf", "sid"],
        generatorOutputNames: [String] = ["audio"]
    ) {
        self.formatVersion = formatVersion
        self.modelVersion = modelVersion
        self.sampleRate = sampleRate
        self.featureDimension = featureDimension
        self.usesF0 = usesF0
        self.generatorInputNames = generatorInputNames
        self.generatorOutputNames = generatorOutputNames
    }
}
