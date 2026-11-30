# SwiftPKGforRVC

**Version:** 0.1.0-alpha.2  
**Status:** Early development — API may change.

An iPad-first Swift package for building a fully on-device RVC (Retrieval-based Voice Conversion) workflow.

Repository: https://github.com/yanyantukebo1224/SwiftPKGforRVC

## Current status

This alpha provides a validated Swift API foundation. It is **not yet a working voice converter** because the ONNX Runtime adapter and RVC feature-extraction stages are not included.

Included:
- Swift Package Manager library product: RVCKit.
- RVC configuration and metadata validation.
- Dense Float32 tensor container with shape checks.
- Mono audio chunks with finite-sample validation and peak-level utility.
- Runtime-independent inference backend protocol.
- Inference session facade that validates declared model inputs and outputs.
- Unit tests and GitHub Actions CI.

Not included:
- ONNX Runtime iOS framework / Swift adapter.
- HuBERT/content encoder, F0 estimator, retrieval index integration.
- Complete RVC generator input preparation and audio post-processing.
- On-device training/autograd/optimizer.
- Microphone streaming engine.

## Add to Swift Playgrounds

1. Open an App playground.
2. Open the project navigator and choose Add Document → Swift Package.
3. Enter this repository URL: https://github.com/yanyantukebo1224/SwiftPKGforRVC
4. Select the RVCKit product.
5. Use `import RVCKit`.

Until a tagged release is published, select the default branch to use the latest development code.

## Requirements

- iPadOS 17 or later.
- Swift 6 toolchain.
- Swift Playgrounds App playground.
- Apple Silicon iPad recommended.

## Architecture

| Layer | Responsibility | Status |
|---|---|---|
| RVCKit | Public API and orchestration | Foundation |
| Metadata/configuration | RVC contract and validation | Implemented |
| Tensor boundary | Dense Float32 tensors | Implemented |
| Audio boundary | Mono chunk validation | Implemented |
| ONNX backend | ONNX Runtime session and tensor bridge | Planned |
| Feature extraction | Content encoder and F0 estimator | Planned |
| RVC generator | Named tensor execution | API facade only |
| Training | Differentiable ops, optimizer, checkpoints | Planned |
| Streaming | AVAudioEngine input/output | Planned |

## Technical notes

ONNX Runtime is an inference runtime; it does not automatically train an RVC model. On-device training needs a separate differentiable execution path and optimizer.

A typical RVC checkpoint is not necessarily a complete executable graph. Content encoder, pitch estimator, generator, and optional retrieval index must be provided in compatible exported formats or implemented separately.

A `.pth` checkpoint is not directly executable by Swift. The initial inference route is to export compatible submodels to ONNX.

## Development

Run on a Mac with Swift 6:

    swift build
    swift test

GitHub Actions runs these checks on pushes and pull requests.

## Versioning and releases

The project uses Semantic Versioning with alpha prereleases. Push a tag such as `v0.1.0-alpha.2` after the matching code is ready; CI tests the package and publishes a GitHub Release only if tests pass.

See CHANGELOG.md.

## License

No project-wide license has been selected. Until a license is added, do not assume this repository grants permission to redistribute or reuse its code. Third-party components retain their own licenses.
