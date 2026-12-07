import Foundation

/// Shared path validation for both preflight and the runtime-backed bundle loader.
enum RVCV2BundlePathSafety {
    static func isSafeFilename(_ name: String) -> Bool {
        !name.isEmpty &&
        name != "." &&
        name != ".." &&
        !name.contains("/") &&
        !name.contains("\\") &&
        URL(fileURLWithPath: name).lastPathComponent == name
    }
}

/// A preflight result for files dropped into an RVCKit's model-import screen.
/// A standard .pth checkpoint is an export input, not an executable ONNX bundle.
public struct RVCV2ModelImportAssessment: Sendable, Equatable {
    public enum Kind: String, Sendable {
        case ready
        case checkpointRequiresConversion
        case onnxRequiresFeatureBundle
        case legacyIndexRequiresConversion
        case incompleteBundle
        case unsupported
    }

    public let sourceURL: URL
    public let kind: Kind
    public let missingFiles: [String]
    public let message: String

    public var canLoadForInference: Bool { kind == .ready }

    private init(sourceURL: URL, kind: Kind, missingFiles: [String] = [], message: String) {
        self.sourceURL = sourceURL
        self.kind = kind
        self.missingFiles = missingFiles
        self.message = message
    }

    /// Inspects the bundle manifest and every model path it references.
    /// Only flat filenames are accepted; bundle metadata cannot escape its directory.
    public static func inspect(_ url: URL) -> RVCV2ModelImportAssessment {
        let fm = FileManager.default
        var isDirectory: ObjCBool = false
        guard url.isFileURL, fm.fileExists(atPath: url.path, isDirectory: &isDirectory) else {
            return .init(
                sourceURL: url,
                kind: .unsupported,
                message: "The selected local file or directory does not exist."
            )
        }

        if isDirectory.boolValue {
            let manifestURL = url.appendingPathComponent("bundle.json")
            guard let data = try? Data(contentsOf: manifestURL),
                  let manifest = try? JSONSerialization.jsonObject(with: data) as? [String: Any] else {
                return .init(
                    sourceURL: url,
                    kind: .incompleteBundle,
                    missingFiles: ["valid bundle.json"],
                    message: "The selected folder does not contain a readable RVCKit bundle manifest."
                )
            }

            guard manifest["format"] as? String == "SwiftPKGforRVC.RVCv2SpeakerAdaptation",
                  (manifest["format_version"] as? NSNumber)?.intValue == 1 else {
                return .init(
                    sourceURL: url,
                    kind: .unsupported,
                    message: "The bundle manifest format or version is not supported."
                )
            }

            let sampleRate = (manifest["sample_rate"] as? NSNumber)?.intValue ?? 0
            let hopLength = (manifest["hop_length"] as? NSNumber)?.intValue ?? 0
            let featureDimension = (manifest["feature_dimension"] as? NSNumber)?.intValue ?? 0
            let speakerDimension = (manifest["speaker_embedding_dimension"] as? NSNumber)?.intValue ?? 0
            let latentChannels = (manifest["latent_channels"] as? NSNumber)?.intValue ?? 0
            let spectrogramChannels = (manifest["spectrogram_channels"] as? NSNumber)?.intValue ?? 0
            let segmentSamples = (manifest["segment_samples"] as? NSNumber)?.intValue ?? 0
            guard sampleRate > 0, hopLength > 0, featureDimension == 768,
                  speakerDimension > 0, latentChannels > 0, spectrogramChannels > 0,
                  segmentSamples > 0, segmentSamples.isMultiple(of: hopLength) else {
                return .init(
                    sourceURL: url,
                    kind: .incompleteBundle,
                    missingFiles: ["valid bundle metadata"],
                    message: "The bundle manifest is missing required dimensions or contains invalid audio metadata."
                )
            }

            guard let inference = manifest["inference_model"] as? String,
                  let embedding = manifest["speaker_embedding_initial"] as? String,
                  let features = manifest["feature_models"] as? [String: String],
                  ["hubert", "rmvpe_mel", "rmvpe_network", "spectrogram"].allSatisfy({ features[$0] != nil }) else {
                return .init(
                    sourceURL: url,
                    kind: .incompleteBundle,
                    missingFiles: ["valid model paths in bundle.json"],
                    message: "The bundle manifest is missing required model entries."
                )
            }

            let required = [inference, embedding] + [
                features["hubert"]!,
                features["rmvpe_mel"]!,
                features["rmvpe_network"]!,
                features["spectrogram"]!
            ]
            let unsafePaths = required.filter {
                !RVCV2BundlePathSafety.isSafeFilename($0)
            }
            guard unsafePaths.isEmpty else {
                return .init(
                    sourceURL: url,
                    kind: .unsupported,
                    message: "The bundle manifest contains an invalid model path."
                )
            }

            let missing = Array(Set(required.filter {
                !fm.fileExists(atPath: url.appendingPathComponent($0).path)
            })).sorted()
            guard missing.isEmpty else {
                return .init(
                    sourceURL: url,
                    kind: .incompleteBundle,
                    missingFiles: missing,
                    message: "This folder is missing one or more model files referenced by bundle.json."
                )
            }

            // Presence alone is not enough: reject empty model files and malformed
            // speaker vectors before the UI marks an import as ready.
            let emptyFiles = required.filter { name in
                let fileURL = url.appendingPathComponent(name)
                guard let attributes = try? fm.attributesOfItem(atPath: fileURL.path),
                      attributes[.type] as? FileAttributeType == .typeRegular,
                      let size = attributes[.size] as? NSNumber else { return true }
                return size.int64Value <= 0
            }
            guard emptyFiles.isEmpty else {
                return .init(
                    sourceURL: url,
                    kind: .incompleteBundle,
                    missingFiles: emptyFiles.sorted(),
                    message: "One or more model files are empty or unreadable."
                )
            }

            let embeddingURL = url.appendingPathComponent(embedding)
            let (expectedEmbeddingBytes, embeddingSizeOverflow) =
                speakerDimension.multipliedReportingOverflow(by: MemoryLayout<Float>.stride)
            let embeddingAttributes = try? fm.attributesOfItem(atPath: embeddingURL.path)
            let embeddingBytes = embeddingAttributes?[.size] as? NSNumber
            guard !embeddingSizeOverflow,
                  embeddingAttributes?[.type] as? FileAttributeType == .typeRegular,
                  let embeddingBytes,
                  embeddingBytes.intValue == expectedEmbeddingBytes else {
                return .init(
                    sourceURL: url,
                    kind: .incompleteBundle,
                    missingFiles: [embedding],
                    message: "The initial speaker embedding has an invalid byte length for the declared dimension."
                )
            }

            return .init(
                sourceURL: url,
                kind: .ready,
                message: "All model files are present and non-empty, and the speaker embedding size is valid. ONNX graph and runtime compatibility are checked when the bundle is loaded."
            )
        }

        switch url.pathExtension.lowercased() {
        case "pth":
            return .init(
                sourceURL: url,
                kind: .checkpointRequiresConversion,
                message: "Standard RVC .pth checkpoints are recognized, but are not executable by ONNX Runtime. Convert a v2 F0 checkpoint with Tools/RVCV2Training/export_rvc_v2_checkpoint.py on a Python-capable Mac, PC, or CI runner, then import the resulting RVCKit bundle. On-device .pth-to-ONNX conversion is not supported yet."
            )
        case "onnx":
            return .init(
                sourceURL: url,
                kind: .onnxRequiresFeatureBundle,
                message: "A generator ONNX file alone is insufficient. Import the complete bundle containing HuBERT, RMVPE, the spectrogram frontend, metadata, and speaker embedding."
            )
        case "index":
            return .init(
                sourceURL: url,
                kind: .legacyIndexRequiresConversion,
                message: "Legacy FAISS .index files are not read directly. Build or convert the compact retrieval_index.rvcidx format before enabling retrieval."
            )
        case "rvcidx":
            return .init(
                sourceURL: url,
                kind: .unsupported,
                message: "This is a retrieval index, not a voice model. Place it beside a complete RVCKit inference bundle as retrieval_index.rvcidx."
            )
        default:
            return .init(
                sourceURL: url,
                kind: .unsupported,
                message: "Unsupported model input. Select an extracted RVCKit bundle or a standard RVC v2 .pth checkpoint."
            )
        }
    }
}
