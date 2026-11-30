# Changelog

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

All notable changes to SwiftPKGforRVC are documented here.

## [0.1.0-alpha.3] - Unreleased

### Added
- Audio resampling, normalization, and overlapping frame extraction.
- Baseline YIN fundamental-frequency estimator.
- Content encoder and generator stage contracts.
- iOS microphone capture adapter and bounded realtime FIFO.
- On-device training configuration, dataset-example metadata, backend protocol, progress reporting, and checkpoint API.
- iPad training architecture and runtime limitations documentation.
- Signal processing, F0, and realtime buffer tests.

### Not yet implemented
- Concrete ONNX Runtime iOS adapter and packaged runtime.
- HuBERT-compatible feature model and production F0 model such as RMVPE.
- RVC generator graph mapping and full waveform conversion.
- Realtime inference worker and audio output scheduler.
- Concrete on-device optimizer/training backend and full RVC GAN training.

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
- Project goals, current limitations, and versioning documentation.
