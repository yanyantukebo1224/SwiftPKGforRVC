import Foundation

/// Describes the tensors and runtime contract expected by an exported RVC model.
public struct RVCModelMetadata: Codable, Sendable, Equatable {
    public var formatVersion: Int
    public var modelVersion: String
    public var sampleRate: Int
    public var featureDimension: Int
    public var usesF0: Bool
    public var generatorInputNames: [String]
    public var generatorOutputNames: [String]

    public init(formatVersion: Int = 1, modelVersion: String = "v2",
                sampleRate: Int = 40_000, featureDimension: Int = 768,
                usesF0: Bool = true,
                generatorInputNames: [String] = ["phone", "phone_lengths", "pitch", "pitchf", "sid"],
                generatorOutputNames: [String] = ["audio"]) {
        self.formatVersion = formatVersion
        self.modelVersion = modelVersion
        self.sampleRate = sampleRate
        self.featureDimension = featureDimension
        self.usesF0 = usesF0
        self.generatorInputNames = generatorInputNames
        self.generatorOutputNames = generatorOutputNames
    }

    public func validate() throws {
        guard formatVersion == 1 else {
            throw RVCError.unsupportedModel("Unsupported metadata format version: \(formatVersion).")
        }
        guard modelVersion == "v1" || modelVersion == "v2" else {
            throw RVCError.unsupportedModel("RVC model version must be v1 or v2.")
        }
        guard [32_000, 40_000, 48_000].contains(sampleRate), featureDimension > 0 else {
            throw RVCError.invalidConfiguration("Invalid sample rate or feature dimension.")
        }
        guard !generatorInputNames.isEmpty, !generatorOutputNames.isEmpty,
              generatorInputNames.allSatisfy({ !$0.isEmpty }),
              generatorOutputNames.allSatisfy({ !$0.isEmpty }),
              Set(generatorInputNames).count == generatorInputNames.count,
              Set(generatorOutputNames).count == generatorOutputNames.count else {
            throw RVCError.invalidConfiguration("Generator tensor names must be non-empty and unique.")
        }
    }
}
