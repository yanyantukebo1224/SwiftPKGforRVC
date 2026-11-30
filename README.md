# SwiftPKGforRVC

**Version:** 0.1.0-alpha.4  
**Status:** Early development — API may change.

An iPad-first Swift package for building a fully on-device RVC (Retrieval-based Voice Conversion) workflow.

Repository: https://github.com/yanyantukebo1224/SwiftPKGforRVC

## Current status

This alpha adds audio preprocessing, a baseline YIN F0 estimator, microphone capture, a bounded realtime audio buffer, conversion-stage contracts, and on-device training contracts. It is **not yet a complete RVC converter or trainer**: concrete ONNX Runtime adapters, pretrained feature/pitch models, the RVC generator graph, and a training optimizer backend are still required.

Included:
- Swift Package Manager library product: RVCKit.
- RVC configuration and metadata validation.
- Dense Float32 tensor container with shape checks.
- Mono audio chunks with finite-sample validation.
- Linear resampling, DC removal/peak normalization, and frame splitting.
- Baseline YIN F0 estimation (not RMVPE).
- Content encoder / generator stage protocols.
- Local inference session facade and backend protocol.
- iOS microphone capture adapter and bounded realtime FIFO.
- Training configuration, dataset manifest entry, backend protocol, progress, checkpoint API, and experimental trainable speaker-feature adapter.
- Unit tests and GitHub Actions CI.

Not included yet:
- ONNX Runtime iOS framework and concrete Swift adapter.
- HuBERT-compatible content encoder model and inference implementation.
- RMVPE or another production-quality F0 model.
- RVC generator ONNX graph adapter and complete tensor mapping.
- Full waveform synthesis/post-processing and streaming scheduler.
- Concrete on-device optimizer/training runtime.

## Add to Swift Playgrounds

1. Open an App playground.
2. Open the project navigator and choose Add Document → Swift Package.
3. Enter: https://github.com/yanyantukebo1224/SwiftPKGforRVC
4. Select the RVCKit product.
5. Use `import RVCKit`.

Select the default branch during alpha development. A tagged release will be published after the CI checks pass.

## Audio utilities

The current signal processor includes linear interpolation resampling, DC removal/peak normalization, and overlapping frame extraction. Linear interpolation is a correctness-first baseline; production conversion needs a band-limited resampler and model-matched preprocessing.

The included YIN estimator is a lightweight baseline for F0 experimentation. It is not a drop-in replacement for RMVPE and should not be used to claim RVC model parity.

## Realtime audio

RVCMicrophoneInput captures microphone samples and forwards them to a callback. RVCRealtimeBuffer provides bounded buffering and discards the oldest samples on overflow to prevent unbounded latency growth.

The actual inference worker, output scheduling, audio-session configuration, and underrun handling are not yet implemented. Do not run model inference directly in the microphone callback.

## On-device training

See Docs/ON_DEVICE_TRAINING.md.

RVCKit includes a small pure-Swift speaker-feature adapter that can update per-channel scale/bias parameters with SGD and save/reload its checkpoint. This is an experimental adaptation primitive, not a complete RVC model trainer. The package still has no concrete RVC generator training backend. ONNX Runtime inference does not train weights. Full RVC training requires forward/backward graphs, optimizer state, discriminator and feature losses, and checkpoint conversion. The practical first milestone is limited speaker adaptation with a small trainable parameter set.

## Requirements

- iPadOS 17 or later.
- Swift 6 toolchain.
- Swift Playgrounds App playground.
- Apple Silicon iPad recommended.

## Architecture

| Layer | Responsibility | Status |
|---|---|---|
| Metadata/configuration | RVC contract and validation | Implemented |
| Tensor/audio boundary | Dense tensors and mono audio | Implemented |
| Signal processing | Resampling, normalization, framing | Baseline |
| F0 | YIN estimator | Baseline |
| Content encoder | HuBERT-compatible features | Protocol only |
| Generator | RVC generator execution | Protocol/session boundary |
| ONNX Runtime | iOS runtime and Swift bridge | Planned |
| Microphone | AVAudioEngine capture | Capture only |
| Realtime conversion | Worker, scheduling, output | Planned |
| Training | Dataset and backend contracts | API only |
| Full RVC training | GAN and optimizer graph | Planned |

## Development

Run on a Mac with Swift 6:

    swift build
    swift test

GitHub Actions runs these checks on pushes and pull requests.

## Versioning and releases

Semantic Versioning with alpha prereleases is used. The tag-triggered workflow tests the package and publishes a GitHub Release only if tests pass.

See CHANGELOG.md.

## License

No project-wide license has been selected. Until a license is added, do not assume this repository grants permission to redistribute or reuse its code. Third-party components retain their own licenses.
