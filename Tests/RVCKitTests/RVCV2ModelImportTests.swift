import XCTest
@testable import RVCKit

final class RVCV2ModelImportTests: XCTestCase {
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

    func testDetectsIncompleteBundleAndListsMissingFiles() throws {
        let root = FileManager.default.temporaryDirectory
            .appendingPathComponent(UUID().uuidString, isDirectory: true)
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: root) }
        try Data("{}".utf8).write(to: root.appendingPathComponent("bundle.json"))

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
        let files = [
            "bundle.json", "rvc_v2_inference.onnx", "hubert_v2_int8.onnx",
            "rmvpe_mel.onnx", "rmvpe_e2e.onnx", "rvc_spectrogram.onnx",
            "speaker_embedding_initial.f32"
        ]
        for name in files {
            try Data([0]).write(to: root.appendingPathComponent(name))
        }

        let result = RVCV2ModelImportAssessment.inspect(root)
        XCTAssertEqual(result.kind, .ready)
        XCTAssertTrue(result.canLoadForInference)
        XCTAssertTrue(result.missingFiles.isEmpty)
    }
}
