# SwiftPKGforRVC

**Version:** 0.1.0-alpha.14  
**Status:** iPad runtime packaging and end-to-end validation in progress.

An iPad-first Swift package for offline RVC v2 inference, with an upstream full-training path and a separate low-memory on-device adaptation path.

Repository: https://github.com/yanyantukebo1224/SwiftPKGforRVC

## What is implemented

- Official RVC v2 SynthesizerTrnMs768NSFsid generator export.
- Dynamic-length ONNX inference graph with speaker embedding and latent noise inputs.
- Official HuBERT v2 export, dynamically quantized to INT8 for smaller storage.
- Official RMVPE export split into ONNX mel frontend and pitch network.
- RVC-compatible spectrogram frontend export.
- Swift ONNX Runtime inference adapters for HuBERT, RMVPE, spectrogram, and the RVC v2 generator.
- RVC's 768-D HuBERT alignment with upstream nearest-neighbor 2x frame repeat, F0 semitone shift, and 1...255 coarse-F0 mel encoding.
- RVCV2ModelBundle validation and a factory for a complete conversion pipeline.
- AVFoundation audio-file import to mono Float32 and 32-bit PCM WAV export.
- Security-scoped, coordinated iPad Files import for model folders and audio files, using one shared file-picker presentation.
- Microphone-to-converter-to-speaker realtime session API with bounded input buffering and overlapping conversion windows.
- MLX-autograd training for a lightweight 768-D HuBERT feature adapter, with checkpoint persistence and automatic loading by the RVC v2 conversion pipeline.
- A Swift Playgrounds iPad demo for model-folder import, audio selection, offline conversion, playback, and sharing.
- Import preflight API distinguishing ready RVCKit bundles, standard .pth checkpoints requiring conversion, standalone ONNX files, and legacy FAISS .index files.
- Existing standard RVC v2 F0 .pth checkpoint conversion utility.
- Full-training runner delegating preprocessing, RMVPE, HuBERT, generator/discriminator GAN training, and index construction to the official RVC implementation.
- Separate low-memory ONNX Runtime speaker-conditioning adaptation path with disk-backed datasets and checkpoints.
- iOS ONNX Runtime packaging workflow that builds the native C and Objective-C frameworks with training APIs and CoreML, publishes immutable XCFramework archives, and updates Package.swift with checksums.

## Training modes

### Full RVC v2 training

Use `Tools/RVCV2Training/run_full_rvc_v2_training.py` to invoke the upstream RVC pipeline. It trains the full generator and multi-period discriminator using adversarial, feature-matching, mel, and KL losses, then builds the retrieval index. This is the quality-oriented training path and requires a Python environment with the upstream RVC dependencies; CUDA is recommended. It is not an iPad-native training mode.

See [Full RVC v2 training](Docs/RVC_V2_FULL_TRAINING.md).

### On-device adaptation

The separate ONNX Runtime training graph is a low-memory speaker-conditioning adaptation mode. It is not full RVC GAN training. It updates a 256-dimensional speaker-conditioning vector, and requires the training-enabled iOS runtime build. Physical-device validation is still required.

## Activate the iPad runtime

The source package deliberately does not bundle a guessed or placeholder ONNX Runtime binary. To create the actual iOS XCFrameworks and wire them into SwiftPM:

1. Open the repository's **Actions** tab.
2. Run **Build ONNX Runtime iOS training framework**.
3. Wait for the build and release step to complete.
4. Refresh Swift Playgrounds' package dependencies.

That workflow builds ONNX Runtime 1.24.2 for iOS arm64 with training APIs and CoreML enabled, publishes the C and Objective-C XCFramework archives to an immutable GitHub Release, computes checksums, and updates `Package.swift` to use those exact archives. Until it succeeds and its manifest commit appears, the Swift package can be added but its ONNX-backed inference/training runtime is not activated.

## iPad quick start app

A ready-to-copy Swift Playgrounds demo is included at [Examples/SwiftPlaygrounds/ContentView.swift](Examples/SwiftPlaygrounds/ContentView.swift). It imports an extracted model bundle and an audio file, converts offline, and lets you play or share the WAV result. Follow [Docs/IPAD_QUICK_START.md](Docs/IPAD_QUICK_START.md) for setup and the first-device test.

## Add RVCKit to Swift Playgrounds

1. Open a Swift Playgrounds App project.
2. Add package: https://github.com/yanyantukebo1224/SwiftPKGforRVC
3. Select product `RVCKit`.
4. Import `RVCKit` in the app.

iPadOS 17 or later is required. Apple Silicon is recommended.

## Import an existing RVC v2 model

Use Tools/RVCV2Training/export_rvc_v2_checkpoint.py to convert a standard RVC v2 F0 .pth checkpoint into an RVCKit ONNX bundle. The conversion runs in a Python-capable Mac/PC/CI environment, not directly on iPad. The iPad imports the resulting complete bundle directory. The current importer does not support v1 or non-F0 checkpoints. Legacy FAISS .index files are not read directly; use the compact retrieval_index.rvcidx format.

Use `RVCV2ModelImportAssessment.inspect(url)` to preflight a selected model or bundle.

## Build an inference model bundle

Open the repository's Actions tab and run **Build RVC v2 on-device training bundle**. Choose 40 kHz or 48 kHz. The workflow downloads official RVC v2 generator, HuBERT, and RMVPE assets, exports the ONNX models, validates them, and uploads inference/training artifacts.

The workflow publishes:
- `rvc-v2-inference-<sample_rate>`: inference-only files.
- `rvc-v2-training-<sample_rate>`: inference files plus the low-memory ONNX training artifacts.

The generator is converted to FP16 weights with FP32 I/O where supported, with FP32 fallback. HuBERT is dynamically quantized to INT8. No personal voice recording is uploaded by this model-export workflow.

## Realtime conversion and lightweight adaptation

The Swift Playgrounds demo now exposes microphone conversion and feature-adaptation controls. Realtime conversion uses `RVCRealtimeSession`, `RVCRealtimeConversionBackend`, and `RVCRealtimeConverterAdapter`. A backend receives short windows with overlap; the session trims the repeated context before scheduling output. `RVCV2ConversionPipeline.makeRealtimeBackend()` provides an ONNX-backed adapter when the ONNX runtime is linked. A native MLX backend is a separate pending integration milestone.

For lightweight adaptation, record the source and target with the same spoken content, import both files, and run **話者適応を学習**. The trained `speaker_feature_adapter.json` is saved in the imported model folder and is picked up by subsequent conversions. This feature transforms 768-D content features; it does not retrain the RVC generator or discriminator.

See [Realtime conversion](Docs/RVC_REALTIME.md) and [On-device training](Docs/ON_DEVICE_TRAINING.md).

## Offline inference

    let model = try RVCV2ModelBundle(directory: bundleDirectory)
    let converter = try model.makeConversionPipeline()
    let source = try RVCAudioChunk(samples: monoSamples, sampleRate: inputSampleRate)
    let converted = try await converter.convert(source, semitoneShift: 0)

HuBERT input is 16 kHz mono. Its 768-dimensional output is aligned to RVC's 100 Hz frame grid. RMVPE estimates continuous F0, and the generator returns audio at the model sample rate. An optional compact retrieval index stores up to 8,192 768-D vectors as Float16 (about 12 MiB).

## Current limitations

- The iOS runtime workflow has not yet completed successfully and its generated binary archives are not yet present in Package.swift.
- The generated ONNX graphs and runtime still require end-to-end validation on a physical iPad.
- Direct .pth-to-ONNX conversion on iPad is not implemented.
- Full RVC GAN training is delegated to upstream RVC on a suitable Mac/PC environment; it is not performed on iPad.
- The iPad's separate low-memory adaptation mode is not full GAN training.
- The realtime coordinator and iPad controls are implemented, but actual realtime use still depends on a working conversion backend. The included adapter currently wraps the ONNX pipeline; it does not yet wrap an MLX-native RVC model.
- The iPad feature-adaptation trainer updates a small 768-D affine HuBERT feature adapter. It is not full RVC GAN training and is distinct from the existing 256-D ONNX speaker-embedding trainer.
- Full MLX-native RVC inference and full generator/discriminator GAN training are not yet integrated. MLX is now used for the lightweight feature-adapter autograd trainer. The MLX reference fork's iOS package currently depends on a local Vendor/mlx-swift path absent from its repository tree, and the fork has no project license file; its RVC implementation therefore needs a clean, license-compatible integration rather than blind source copying.
- The standard portable .pth export path for the low-memory adapted speaker vector is not implemented.

## Development

On macOS 14 or later with Swift 6.3 or later:

    swift build
    swift test

GitHub Actions runs Swift package checks and Python syntax checks.

## License

No project-wide license has been selected. Until one is added, do not assume this repository grants permission to redistribute or reuse its code. Third-party components retain their own licenses.
