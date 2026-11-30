# SwiftPKGforRVC

**Version:** 0.1.0-alpha.14  
**Status:** iPad inference package integration in progress; physical-device and generated-model validation are still required.

An iPad-first Swift package for offline RVC v2 inference, with an upstream full-training path and a separate low-memory on-device adaptation path.

Repository: https://github.com/yanyantukebo1224/SwiftPKGforRVC

## What is implemented

- Official RVC v2 SynthesizerTrnMs768NSFsid generator export.
- Dynamic-length ONNX inference graph with speaker embedding and latent noise inputs.
- Official HuBERT v2 export, dynamically quantized to INT8 for smaller storage.
- Official RMVPE export split into ONNX mel frontend and pitch network.
- RVC-compatible spectrogram frontend export.
- Swift ONNX Runtime inference adapters for HuBERT, RMVPE, spectrogram, and the RVC v2 generator.
- Official ONNX Runtime Swift Package Manager dependency (1.24.2) for iOS inference, including CPU/CoreML-capable runtime bindings.
- RVC's 768-D HuBERT alignment with upstream nearest-neighbor 2x frame repeat, F0 semitone shift, and 1...255 coarse-F0 mel encoding.
- RVCV2ModelBundle validation and a factory for a complete conversion pipeline.
- Import preflight API distinguishing ready RVCKit bundles, standard .pth checkpoints requiring conversion, standalone ONNX files, and legacy FAISS .index files.
- Existing standard RVC v2 F0 .pth checkpoint conversion utility.
- Full-training runner delegating preprocessing, RMVPE, HuBERT, generator/discriminator GAN training, and index construction to the official RVC implementation.
- Separate low-memory ONNX Runtime speaker-conditioning adaptation path with disk-backed datasets and checkpoints.

## Training modes

### Full RVC v2 training

Use `Tools/RVCV2Training/run_full_rvc_v2_training.py` to invoke the upstream RVC pipeline. It trains the full generator and multi-period discriminator using adversarial, feature-matching, mel, and KL losses, then builds the retrieval index. This is the quality-oriented training path and requires a Python environment with the upstream RVC dependencies; CUDA is recommended. It is not an iPad-native training mode.

See [Full RVC v2 training](Docs/RVC_V2_FULL_TRAINING.md).

### On-device adaptation

The current ONNX Runtime training graph freezes the pretrained generator and updates a small 256-dimensional speaker-conditioning vector. This is a low-memory personalization mode, not full RVC GAN training. It requires the separate training-enabled iOS runtime build and has not yet been validated on a physical iPad.

## Inference and existing model compatibility

The iOS inference code now depends on Microsoft's official ONNX Runtime Swift Package Manager package. Add RVCKit to a Swift Playgrounds App project as a package dependency:

1. Open a Swift Playgrounds App project.
2. Add package: https://github.com/yanyantukebo1224/SwiftPKGforRVC
3. Select product `RVCKit`.
4. Import `RVCKit` in the app.

The package resolves ONNX Runtime 1.24.2 through Swift Package Manager. The official SPM package provides the Objective-C bindings and native iOS runtime used by RVCKit's inference implementation. It excludes ONNX Runtime's training-specific Objective-C classes, so this dependency enables inference, not the on-device training session.

Use Tools/RVCV2Training/export_rvc_v2_checkpoint.py to convert a standard RVC v2 F0 .pth checkpoint into an RVCKit ONNX bundle. The conversion runs in a Python-capable Mac/PC/CI environment, not directly on iPad. The iPad imports the resulting complete bundle directory. The current importer does not support v1 or non-F0 checkpoints. Legacy FAISS .index files are not read directly; use the compact retrieval_index.rvcidx format.

Use `RVCV2ModelImportAssessment.inspect(url)` to preflight a selected model or bundle before import.

## Build an inference model bundle

Open the repository's Actions tab and run **Build RVC v2 on-device training bundle**. Choose 40 kHz or 48 kHz. The workflow downloads official RVC v2 generator, HuBERT, and RMVPE assets, exports the ONNX models, validates them, and uploads inference/training artifacts.

The workflow publishes:
- `rvc-v2-inference-<sample_rate>`: inference-only files.
- `rvc-v2-training-<sample_rate>`: inference files plus the low-memory ONNX training artifacts.

The generator is converted to FP16 weights with FP32 I/O where supported, with FP32 fallback. HuBERT is dynamically quantized to INT8. No personal voice recording is uploaded by this model-export workflow.

## Offline inference

    let model = try RVCV2ModelBundle(directory: bundleDirectory)
    let converter = try model.makeConversionPipeline()
    let source = try RVCAudioChunk(samples: monoSamples, sampleRate: inputSampleRate)
    let converted = try await converter.convert(source, semitoneShift: 0)

HuBERT input is 16 kHz mono. Its 768-dimensional output is aligned to RVC's 100 Hz frame grid. RMVPE estimates continuous F0, and the generator returns audio at the model sample rate. An optional compact retrieval index stores up to 8,192 768-D vectors as Float16 (about 12 MiB).

## Current limitations

- The generated ONNX graphs and the SPM-linked runtime still require end-to-end validation on a physical iPad.
- Direct .pth-to-ONNX conversion on iPad is not implemented.
- Full RVC GAN training is delegated to upstream RVC on a suitable Mac/PC environment; it is not performed on iPad.
- The iPad's separate low-memory adaptation mode is not full GAN training and requires the training-enabled runtime.
- Real-time microphone-to-speaker streaming and output scheduling are not implemented yet.
- The standard portable .pth export path for the low-memory adapted speaker vector is not implemented.

## Development

On a Mac with Swift 6:

    swift build
    swift test

GitHub Actions runs Swift package checks and Python syntax checks.

## License

No project-wide license has been selected. Until one is added, do not assume this repository grants permission to redistribute or reuse its code. Third-party components retain their own licenses.
