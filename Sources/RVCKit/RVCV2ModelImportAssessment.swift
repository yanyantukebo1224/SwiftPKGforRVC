import Foundation

/// A preflight result for files dropped into an RVCKit model-import screen.
/// This deliberately distinguishes a portable RVC checkpoint from an executable
/// RVCKit bundle: a .pth file is not an ONNX model and cannot be run by ORT directly.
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

    /// Inspects a local file or extracted model directory without loading model weights.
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
            let required = [
                "bundle.json",
                "rvc_v2_inference.onnx",
                "hubert_v2_int8.onnx",
                "rmvpe_mel.onnx",
                "rmvpe_e2e.onnx",
                "rvc_spectrogram.onnx",
                "speaker_embedding_initial.f32"
            ]
            let missing = required.filter {
                !fm.fileExists(atPath: url.appendingPathComponent($0).path)
            }
            guard missing.isEmpty else {
                return .init(
                    sourceURL: url,
                    kind: .incompleteBundle,
                    missingFiles: missing,
                    message: "This folder is not a complete RVCKit inference bundle. Add the missing files or import the complete inference artifact."
                )
            }
            return .init(
                sourceURL: url,
                kind: .ready,
                message: "The required RVCKit inference files are present. Runtime availability and model compatibility are checked when the bundle is loaded."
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
