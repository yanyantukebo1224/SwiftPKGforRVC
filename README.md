# SwiftPKGforRVC

**Version:** 0.1.0-alpha.6  
**Status:** Early development — API may change.

An iPad-first Swift package for building a fully on-device RVC (Retrieval-based Voice Conversion) workflow.

Repository: https://github.com/yanyantukebo1224/SwiftPKGforRVC

## Current status

This alpha adds a concrete RVC v2 speaker-adaptation path based on the official RVC v2 generator architecture. The exporter creates ONNX Runtime training artifacts and a matching inference graph. Swift now includes a streaming ONNX Runtime training-session implementation (activated when the training-enabled Objective-C runtime is linked) and a compact, disk-backed dataset format.

This is **not yet the complete official RVC GAN trainer** and the training-enabled iOS runtime is not yet bundled in the SwiftPM package.

Included:
- Swift Package Manager library product: RVCKit.
- RVC configuration and metadata validation.
- Dense Float32 tensor container with shape checks.
- Mono audio chunks with finite-sample validation.
- Linear resampling, DC removal/peak normalization, and frame splitting.
- Baseline YIN F0 estimator (not RMVPE).
- Content encoder / generator stage contracts.
- Local inference session facade and backend protocol.
- iOS microphone capture adapter and bounded realtime FIFO.
- RVC v2 speaker-adaptation ONNX exporter using the official SynthesizerTrnMs768NSFsid architecture.
- GitHub Actions workflow to export 40 kHz or 48 kHz RVC v2 training bundles.
- Swift ONNX Runtime TrainingSession backend, conditional on the training-enabled runtime module.
- Disk-backed RVC v2 dataset storage (Float16 features/spectrogram, UInt8 coarse F0, PCM16 waveform).
- Unit tests and GitHub Actions CI.

Not included yet:
- Training-enabled ONNX Runtime iOS framework linked into SwiftPM / Swift Playgrounds (a GitHub Actions build workflow now produces the framework artifact).
- HuBERT feature extraction and RMVPE on iPad.
- Full official RVC generator + multi-period-discriminator GAN training.
- Standard RVC .pth checkpoint export from the trained speaker vector.
- Complete RVC inference graph integration, streaming scheduler, and realtime audio output.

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

See [RVC v2 lightweight training](Docs/RVC_V2_LIGHTWEIGHT_TRAINING.md) and [the general training architecture](Docs/ON_DEVICE_TRAINING.md).

The first iPad target freezes pretrained RVC v2 generator weights and trains only one 256-dimensional speaker-conditioning vector. It uses the official posterior encoder, flow, NSF decoder, and KL term, plus waveform reconstruction loss. The discriminator, adversarial loss, feature-matching loss, and mel loss are omitted to keep the training footprint small. This is speaker adaptation, not full official GAN training; the resulting voice similarity may be lower than a full RVC training run.

The compact dataset stores features and spectrograms as Float16, coarse F0 as UInt8, and audio as PCM16. A memory-mapped reader expands only one training window at a time.

The GitHub Actions workflow **Build RVC v2 on-device training bundle** exports the fixed-shape ONNX training graph, optimizer/checkpoint artifacts, and matching inference graph. The runtime backend uses ONNX Runtime's actual TrainingSession API when a training-enabled iOS runtime is linked. A second GitHub Actions workflow now builds the training-enabled iOS arm64 framework, but that artifact is not yet linked into SwiftPM; the trainer is not active in a plain Swift Playgrounds import yet.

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
| Content encoder | HuBERT-compatible features | Not implemented |
| Generator | RVC generator execution | Existing protocol boundary |
| RVC v2 training graph | Frozen generator + trainable speaker vector | Exporter implemented |
| ONNX Runtime training | Swift TrainingSession backend | Conditional; runtime not bundled |
| Dataset storage | Memory-mapped compact windows | Implemented |
| Microphone | AVAudioEngine capture | Capture only |
| Realtime conversion | Worker, scheduling, output | Planned |
| Full RVC training | GAN + discriminator + all official losses | Not implemented |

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
