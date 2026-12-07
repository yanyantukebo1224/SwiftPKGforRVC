import XCTest
@testable import RVCKit

final class RVCV2ModelImportTests: XCTestCase {
    private func writeBundleManifest(to root: URL) throws {
        let manifest: [String: Any] = [
            "format": "SwiftPKGforRVC.RVCv2SpeakerAdaptation",
            "format_version": 1,
            "sample_rate": 40_000,
            "hop_length": 400,
            "feature_dimension": 768,
            "speaker_embedding_dimension": 256,
            "latent_channels": 192,
            "spectrogram_channels": 1025,
            "segment_samples": 12_800,
            "inference_model": "rvc_v2_inference.onnx",
            "speaker_embedding_initial": "speaker_embedding_initial.f32",
            "feature_models": [
                "hubert": "hubert_v2_int8.onnx",
                "rmvpe_mel": "rmvpe_mel.onnx",
                "rmvpe_network": "rmvpe_e2e.onnx",
                "spectrogram": "rvc_spectrogram.onnx"
            ]
        ]
        let data = try JSONSerialization.data(withJSONObject: manifest)
        try data.write(to: root.appendingPathComponent("bundle.json"))
    }

    func testBundlePathSafetyRejectsTraversalAndSeparators() {
        XCTAssertFalse(RVCV2BundlePathSafety.isSafeFilename("../outside.onnx"))
        XCTAssertFalse(RVCV2BundlePathSafety.isSafeFilename("nested/model.onnx"))
        XCTAssertFalse(RVCV2BundlePathSafety.isSafeFilename("nested\\model.onnx"))
        XCTAssertTrue(RVCV2BundlePathSafety.isSafeFilename("rvc_v2_inference.onnx"))
    }

    func testPitchTrackAlignmentTruncatesExcessTail() throws {
        let aligned = try RVCV2FeatureAlignment.alignPitchTrack([100, 120, 140, 160], to: 3)
        XCTAssertEqual(aligned, [100, 120, 140])
    }

    func testPitchTrackAlignmentExtendsWithLastEstimate() throws {
        let aligned = try RVCV2FeatureAlignment.alignPitchTrack([100, 120, 140], to: 5)
        XCTAssertEqual(aligned, [100, 120, 140, 140, 140])
    }

    func testPitchTrackAlignmentRejectsEmptyOrInvalidInput() {
        XCTAssertThrowsError(try RVCV2FeatureAlignment.alignPitchTrack([], to: 4))
        XCTAssertThrowsError(try RVCV2FeatureAlignment.alignPitchTrack([100, .nan], to: 2))
        XCTAssertThrowsError(try RVCV2FeatureAlignment.alignPitchTrack([100], to: 0))
    }

    func testRecognizesStandardPTHAsConversionInputNotRunnableModel() throws {
        let root = FileManager.default.temporaryDirectory
            .appendingPathComponent(UUID().uuidString, isDirectory: true)
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: root) }
        let checkpoint = root.appendingPathComponent("voice.pth")
        try Data([0, 1, 2]).write(to: checkpoint)

        let result = RVCV2ModelImportAssessment.inspect(checkpoint)
        XCTAssertEqual(result.kind, .checkpointRequiresConversion)
        XCTAssertFalse(result.canLoadForInference)
        XCTAssertTrue(result.message.contains("On-device .pth-to-ONNX conversion is not supported yet"))
    }

    func testDetectsIncompleteBundleFromManifestReferences() throws {
        let root = FileManager.default.temporaryDirectory
            .appendingPathComponent(UUID().uuidString, isDirectory: true)
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: root) }
        try writeBundleManifest(to: root)

        let result = RVCV2ModelImportAssessment.inspect(root)
        XCTAssertEqual(result.kind, .incompleteBundle)
        XCTAssertTrue(result.missingFiles.contains("rvc_v2_inference.onnx"))
        XCTAssertFalse(result.canLoadForInference)
    }

    func testAcceptsCompleteBundleLayout() throws {
        let root = FileManager.default.temporaryDirectory
            .appendingPathComponent(UUID().uuidString, isDirectory: true)
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: root) }
        try writeBundleManifest(to: root)
        let files = [
            "rvc_v2_inference.onnx", "hubert_v2_int8.onnx",
            "rmvpe_mel.onnx", "rmvpe_e2e.onnx", "rvc_spectrogram.onnx",
            "speaker_embedding_initial.f32"
        ]
        for name in files {
            let bytes = name == "speaker_embedding_initial.f32"
                ? Data(repeating: 0, count: 256 * MemoryLayout<Float>.stride)
                : Data([0])
            try bytes.write(to: root.appendingPathComponent(name))
        }

        let result = RVCV2ModelImportAssessment.inspect(root)
        XCTAssertEqual(result.kind, .ready)
        XCTAssertTrue(result.canLoadForInference)
        XCTAssertTrue(result.missingFiles.isEmpty)
    }

    func testRejectsEmptyModelFilesBeforeMarkingBundleReady() throws {
        let root = FileManager.default.temporaryDirectory
            .appendingPathComponent(UUID().uuidString, isDirectory: true)
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: root) }
        try writeBundleManifest(to: root)
        let files = [
            "rvc_v2_inference.onnx", "hubert_v2_int8.onnx",
            "rmvpe_mel.onnx", "rmvpe_e2e.onnx", "rvc_spectrogram.onnx"
        ]
        for name in files {
            try Data([0]).write(to: root.appendingPathComponent(name))
        }
        try Data(repeating: 0, count: 256 * MemoryLayout<Float>.stride)
            .write(to: root.appendingPathComponent("speaker_embedding_initial.f32"))
        try Data().write(to: root.appendingPathComponent("hubert_v2_int8.onnx"))

        let result = RVCV2ModelImportAssessment.inspect(root)
        XCTAssertEqual(result.kind, .incompleteBundle)
        XCTAssertTrue(result.missingFiles.contains("hubert_v2_int8.onnx"))
    }

    func testRejectsIncorrectSpeakerEmbeddingByteLength() throws {
        let root = FileManager.default.temporaryDirectory
            .appendingPathComponent(UUID().uuidString, isDirectory: true)
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: root) }
        try writeBundleManifest(to: root)
        let files = [
            "rvc_v2_inference.onnx", "hubert_v2_int8.onnx",
            "rmvpe_mel.onnx", "rmvpe_e2e.onnx", "rvc_spectrogram.onnx"
        ]
        for name in files {
            try Data([0]).write(to: root.appendingPathComponent(name))
        }
        try Data(repeating: 0, count: 12)
            .write(to: root.appendingPathComponent("speaker_embedding_initial.f32"))

        let result = RVCV2ModelImportAssessment.inspect(root)
        XCTAssertEqual(result.kind, .incompleteBundle)
        XCTAssertTrue(result.missingFiles.contains("speaker_embedding_initial.f32"))
    }

    func testRejectsInvalidAudioMetadataBeforeMarkingBundleReady() throws {
        let root = FileManager.default.temporaryDirectory
            .appendingPathComponent(UUID().uuidString, isDirectory: true)
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: root) }
        try writeBundleManifest(to: root)
        let manifestURL = root.appendingPathComponent("bundle.json")
        var manifest = try XCTUnwrap(
            JSONSerialization.jsonObject(with: Data(contentsOf: manifestURL)) as? [String: Any]
        )
        manifest["segment_samples"] = 12_801
        try JSONSerialization.data(withJSONObject: manifest)
            .write(to: manifestURL)

        let result = RVCV2ModelImportAssessment.inspect(root)
        XCTAssertEqual(result.kind, .incompleteBundle)
        XCTAssertFalse(result.canLoadForInference)
    }

    func testRejectsManifestPathTraversal() throws {
        let root = FileManager.default.temporaryDirectory
            .appendingPathComponent(UUID().uuidString, isDirectory: true)
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: root) }
        let manifest: [String: Any] = [
            "format": "SwiftPKGforRVC.RVCv2SpeakerAdaptation",
            "format_version": 1,
            "sample_rate": 40_000,
            "hop_length": 400,
            "feature_dimension": 768,
            "speaker_embedding_dimension": 256,
            "latent_channels": 192,
            "spectrogram_channels": 1025,
            "segment_samples": 12_800,
            "inference_model": "../outside.onnx",
            "speaker_embedding_initial": "speaker_embedding_initial.f32",
            "feature_models": [
                "hubert": "hubert_v2_int8.onnx",
                "rmvpe_mel": "rmvpe_mel.onnx",
                "rmvpe_network": "rmvpe_e2e.onnx",
                "spectrogram": "rvc_spectrogram.onnx"
            ]
        ]
        try JSONSerialization.data(withJSONObject: manifest)
            .write(to: root.appendingPathComponent("bundle.json"))

        let result = RVCV2ModelImportAssessment.inspect(root)
        XCTAssertEqual(result.kind, .unsupported)
    }
}
