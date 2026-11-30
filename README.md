# SwiftPKGforRVC

**Version:** 0.1.0-alpha.1  
**Status:** Early development — API may change.

An iPad-first Swift package for building a fully on-device RVC (Retrieval-based Voice Conversion) workflow.

Repository: https://github.com/yanyantukebo1224/SwiftPKGforRVC

## Goals

- Run exported RVC ONNX models locally on iPad.
- Convert audio files offline.
- Train/fine-tune compatible RVC models on-device.
- Stream microphone audio through a low-latency conversion pipeline.
- Be consumable from Swift Playgrounds without requiring a Mac at runtime.

## Current release contents

This first alpha is a package foundation, not a working RVC converter yet.

Included:
- Swift Package Manager manifest (RVCKit product).
- RVC configuration and model metadata types.
- Validated Float32 tensor container.
- Audio chunk value type.
- Inference backend protocol boundary.
- Unit tests and GitHub Actions CI.

Not included yet:
- ONNX Runtime binary/framework.
- RVC generator implementation.
- HuBERT/content encoder or F0 estimator.
- Model training/autograd/optimizer.
- Microphone streaming engine.

## Add to Swift Playgrounds

1. Open an App playground.
2. Open the project navigator and choose Add Document → Swift Package.
3. Enter:

   https://github.com/yanyantukebo1224/SwiftPKGforRVC

4. Select the RVCKit product and add it to the project.
5. Import it in Swift: import RVCKit

For a reproducible version, select the release tag once one is published. During alpha development, the default branch may change frequently.

## Requirements

- iPadOS 17 or later (package deployment target).
- Swift 6 toolchain.
- Swift Playgrounds App playground.
- Apple Silicon iPad recommended.

## Architecture plan

| Layer | Responsibility | Status |
|---|---|---|
| RVCKit | Public API and orchestration | Foundation |
| Model metadata | RVC model contract | Initial |
| Tensor boundary | Dense Float32 tensors | Initial |
| ONNX backend | ONNX Runtime session and tensor bridge | Planned |
| Audio | Resampling, buffering, chunking | Initial |
| RVC inference | Content features, F0, generator | Planned |
| Training | Differentiable ops, optimizer, checkpoints | Planned |
| Streaming | AVAudioEngine input/output | Planned |

## Important technical notes

ONNX Runtime is an inference runtime; it does not automatically train an RVC model. On-device training needs a separate differentiable execution path and optimizer.

A typical RVC checkpoint does not necessarily contain a complete executable graph. The content encoder, pitch estimator, generator, and optional retrieval index need compatible implementations or exported model files.

A .pth checkpoint is not directly executable by Swift. The initial inference route is to export compatible submodels to ONNX before loading them on-device.

## Development

Run tests on a Mac with Swift 6:

    swift build
    swift test

GitHub Actions runs the same package checks on pushes and pull requests.

## Versioning

This project uses Semantic Versioning. While the API is experimental, releases use pre-release identifiers such as 0.1.0-alpha.1.

See CHANGELOG.md.

## License

No project-wide license has been selected yet. Until a license is added, do not assume this repository grants permission to redistribute or reuse its code. Third-party components retain their own licenses.
