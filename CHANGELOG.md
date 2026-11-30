# Changelog

All notable changes to SwiftPKGforRVC are documented here.

## [0.1.0-alpha.2] - Unreleased

### Added
- Validation for RVC configuration and model metadata.
- Runtime-independent inference session facade with declared input/output checks.
- Audio chunk finite-sample validation and peak-level utility.
- Tests for invalid configuration, metadata, and audio values.

### Not yet implemented
- ONNX Runtime adapter and bundled iOS framework.
- RVC content encoder, F0 estimator, retrieval, and complete conversion orchestration.
- On-device model training and real-time microphone engine.

## [0.1.0-alpha.1] - Unreleased

### Added
- Initial Swift Package Manager package exposing the RVCKit product.
- RVC configuration and model metadata types.
- Dense Float32 tensor boundary type with shape validation.
- Mono audio chunk type.
- Inference backend protocol abstraction.
- Unit tests and macOS Swift Package CI workflow.
- Project goals, current limitations, and versioning documentation.
