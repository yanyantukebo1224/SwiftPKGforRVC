# SwiftPKGforRVC

An iPad-first, native Swift implementation of the RVC voice-conversion pipeline.

The target is to run locally on iPad (starting with iPad Air M2) using Swift Playgrounds:
- Load and run supported RVC ONNX models.
- Perform offline voice conversion.
- Train or fine-tune compatible RVC models on-device.
- Stream microphone audio through a real-time conversion pipeline.

## Current status

**Scaffolding stage.** The repository is being structured before integrating the ONNX Runtime iOS binary.

No Python interpreter, remote inference server, or Mac is required at runtime. Development/build tooling may use GitHub Actions to prepare and validate distributable Swift packages.

## Architecture

- `RVCKit`: public Swift API and pipeline orchestration.
- `RVCModel`: model metadata and tensor contracts.
- `RVCAudio`: audio buffers, resampling, and chunking.
- `RVCTraining`: on-device training components (planned).
- ONNX Runtime: inference backend, to be integrated as an iOS-compatible Swift package.

## Important scope notes

ONNX Runtime is an inference runtime; it does not automatically provide RVC training. Training requires differentiable operators and optimizer support, so it will be a separate implementation track.

A standard RVC checkpoint may contain weights and configuration but not a complete executable graph. Each RVC submodel (content encoder, F0 estimator, generator, and optional retrieval index) needs a compatible implementation or exported ONNX graph.

## Requirements

- iPadOS 17+
- Swift 6
- Swift Playgrounds app project
- iPad with Apple Silicon recommended

## License

To be selected before distributing model conversion or training code. Third-party components retain their own licenses.
