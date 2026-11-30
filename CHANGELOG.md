# Changelog

## [0.1.0-alpha.12] - Unreleased

### Changed
- FP16 ONNX conversion now falls back to a valid FP32 generator graph if conversion is unsupported.
- CoreML provider attachment is best-effort; ONNX Runtime falls back to CPU when CoreML cannot be enabled.

## [0.1.0-alpha.11] - Unreleased

### Added
- FP16 conversion for RVC v2 generator weights while preserving FP32 ONNX inputs and outputs.
- Separate inference-only and full training artifacts to avoid distributing optimizer/checkpoint data when only conversion is needed.
- FP16 inference conversion for imported conventional RVC v2 checkpoints.

## [0.1.0-alpha.10] - Unreleased

### Fixed
- Corrected HuBERT 50 Hz to 100 Hz alignment to match upstream RVC's default PyTorch nearest-neighbor interpolation rather than linear interpolation.
- Applied the official generator weight-normalization removal step when importing standard v2 F0 checkpoints.

### Tests
- Updated HuBERT alignment tests to assert repeated adjacent frames, matching the official pipeline.

## [0.1.0-alpha.9] - Unreleased

### Added
- End-to-end Swift usage guide for bundle loading, conversion, training-data preparation, speaker adaptation, retrieval-index generation, and checkpoint import.
- CI validation for Python exporter syntax and GitHub Actions workflow YAML.

### Changed
- ONNX Runtime Python training artifact generation is pinned to 1.24.2 to match the iOS runtime build.
- Training checkpoints are saved to and resumed from a dedicated checkpoint directory.

## [0.1.0-alpha.8] - Unreleased

### Added
- Importer for conventional RVC v2 F0 .pth checkpoints, exporting a selected speaker into the RVCKit ONNX inference bundle.
- Compact Float16 RVC v2 retrieval index with bounded 8,192-vector reservoir sampling.
- Exact top-8 nearest-neighbor search and inverse-distance-squared blending at configurable index rate.
- Automatic optional retrieval-index loading from an RVC v2 model bundle.

### Changed
- Training dataset segment generation now defaults to non-overlapping windows to avoid duplicate retrieval vectors.

## [0.1.0-alpha.7] - Unreleased

### Added
- Dynamic-length RVC v2 ONNX generator inference session.
- Official HuBERT v2 INT8 export and Swift feature encoder.
- Official RMVPE mel frontend and E2E network ONNX exports with Swift pitch decoder.
- Model-matched RVC linear spectrogram ONNX frontend.
- RVC v2 model bundle validation, speaker-vector loading, and conversion-pipeline factory.
- Training sample builder that creates windows from audio with HuBERT, RMVPE, and RVC spectrogram features.
- SwiftPM runtime packaging workflow that publishes training-enabled ONNX Runtime XCFramework archives and updates binary target checksums.
- RVC v2 pitch encoding and HuBERT alignment tests.

### Limitations
- Full official RVC GAN training and retrieval-index search/blending are not implemented.
- Real-time microphone-to-output streaming is not implemented.
- Arbitrary v1/non-F0 .pth import and exporting adapted parameters back to a standard .pth are not implemented.
- The ONNX Runtime SwiftPM binary targets become available only after the manual runtime workflow completes successfully.

## [0.1.0-alpha.6] - Unreleased

### Added
- GitHub Actions workflow to build the ONNX Runtime 1.24.2 iOS arm64 framework with training APIs enabled.
- Build settings for the official ONNX Runtime iOS training API.

### Limitations
- The produced Objective-C training pod archive is not yet wrapped as a SwiftPM binary target.

## [0.1.0-alpha.5] - Unreleased

### Added
- RVC v2 speaker-adaptation ONNX exporter based on the official SynthesizerTrnMs768NSFsid architecture.
- GitHub Actions workflow to export 40 kHz and 48 kHz RVC v2 training bundles.
- Conditional Swift ONNX Runtime TrainingSession implementation with AdamW steps, scheduler, checkpoint saving, and speaker-vector export.
- Fixed-window RVC v2 training batch type with validation and latent-noise generation.
- Disk-backed dataset format using Float16 features/spectrograms, UInt8 coarse F0, and PCM16 audio.
- Dataset round-trip and shape-validation tests.
- Documentation describing the official RVC training path and the reduced iPad adaptation mode.

### Limitations
- The full RVC multi-period-discriminator GAN objective is not included in the lightweight adaptation mode.
- The training-enabled ONNX Runtime iOS framework is not yet bundled into SwiftPM.
- HuBERT/RMVPE feature extraction and standard .pth checkpoint export remain unimplemented.

## [0.1.0-alpha.4] - Unreleased

### Added
- Experimental per-channel speaker-feature adapter with pure Swift SGD updates.
- JSON checkpoint save/load for the trainable adapter.
- Unit tests verifying that training reduces feature reconstruction error.

## [0.1.0-alpha.3] - Unreleased

### Added
- Audio resampling, normalization, and overlapping frame extraction.
- Baseline YIN fundamental-frequency estimator.
- Content encoder and generator stage contracts.
- iOS microphone capture adapter and bounded realtime FIFO.
- On-device training configuration, dataset-example metadata, backend protocol, progress reporting, and checkpoint API.
- iPad training architecture and runtime limitations documentation.
- Signal processing, F0, and realtime buffer tests.

## [0.1.0-alpha.2] - Unreleased

### Added
- Validation for RVC configuration and model metadata.
- Runtime-independent inference session facade with declared input/output checks.
- Audio chunk finite-sample validation and peak-level utility.
- Tests for invalid configuration, metadata, and audio values.

## [0.1.0-alpha.1] - Unreleased

### Added
- Initial Swift Package Manager package exposing the RVCKit product.
- RVC configuration and model metadata types.
- Dense Float32 tensor boundary type with shape validation.
- Mono audio chunk type.
- Inference backend protocol abstraction.
- Unit tests and macOS Swift Package CI workflow.
