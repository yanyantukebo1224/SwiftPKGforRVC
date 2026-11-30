# SwiftPKGforRVC

**Version:** 0.1.0-alpha.13  
**Status:** Release-candidate preparation — inference import preflight and compatibility checks are being hardened; physical-device validation is still required.

An iPad-first Swift package for offline RVC v2 inference and lightweight on-device speaker adaptation.

Repository: https://github.com/yanyantukebo1224/SwiftPKGforRVC

## What is implemented

- Official RVC v2 SynthesizerTrnMs768NSFsid generator export.
- Dynamic-length ONNX inference graph with speaker embedding and latent noise inputs.
- Official HuBERT v2 export, dynamically quantized to INT8 for smaller storage.
- Official RMVPE export split into ONNX mel frontend and pitch network.
- RVC-compatible linear spectrogram frontend export for training.
- Swift ONNX Runtime inference adapters for HuBERT, RMVPE, spectrogram, and the RVC v2 generator.
- RVC's 768-D HuBERT alignment with the upstream nearest-neighbor 2x frame repeat, F0 semitone shift, and 1...255 coarse-F0 mel encoding.
- RVCV2ModelBundle validation and a factory for a complete conversion pipeline.
- Import preflight API that distinguishes ready RVCKit bundles, standard .pth checkpoints requiring conversion, standalone ONNX files, and legacy FAISS .index files.
- RVCV2TrainingSampleBuilder that builds actual training windows from audio using HuBERT, RMVPE, and the model-matched spectrogram.
- Lightweight training graph: frozen pretrained generator with a trainable 256-D speaker-conditioning vector.
- ONNX Runtime TrainingSession backend with AdamW, scheduler, checkpoint saving, and speaker-vector export.
- Disk-backed dataset using Float16 features/spectrograms, UInt8 coarse F0, and PCM16 audio.
- GitHub Actions workflows to export the model bundle and build/publish training-enabled iOS XCFrameworks for SwiftPM.

## Important limitations

This is **not the full official RVC GAN trainer**. The lightweight training mode omits the multi-period discriminator, adversarial loss, feature-matching loss, and mel loss. It is speaker-conditioning adaptation; quality may be lower than a complete RVC training run.

The complete inference pipeline is batch/offline conversion. An optional compact retrieval index is supported: it stores up to 8,192 768-D vectors as Float16 and applies RVC's top-8 inverse-distance feature blend. Real-time microphone-to-speaker streaming, output scheduling, and underrun handling are not implemented yet.

Standard RVC v2 F0 .pth checkpoints can be imported through the included Python exporter, but **the .pth-to-ONNX conversion currently runs on a Python-capable Mac, PC, or CI runner—not directly on the iPad**. The iPad can load the resulting RVCKit bundle. Legacy FAISS .index files are not directly compatible; use the compact retrieval_index.rvcidx format. Exporting the lightweight adapted embedding back into a standard portable .pth checkpoint is not implemented.

## Build the model bundle

Open the repository's Actions tab and run **Build RVC v2 on-device training bundle**. Choose 40 kHz or 48 kHz. The workflow downloads the official RVC v2 generator, HuBERT, and RMVPE assets, exports the ONNX models, and uploads the complete bundle as a 30-day artifact.

The workflow publishes two artifacts:
- rvc-v2-inference-<sample_rate>: inference-only files, without optimizer/checkpoint data.
- rvc-v2-training-<sample_rate>: the full inference bundle plus ONNX Runtime training graphs, optimizer, and checkpoint.

The exporter converts generator weights to FP16 while preserving FP32 inputs/outputs when supported, and records a safe FP32 fallback if conversion is unsupported. HuBERT is dynamically quantized to INT8. The compact inference artifact avoids carrying optimizer/checkpoint state used only for training.

The full training bundle contains:
- rvc_v2_inference.onnx (FP16 weights with FP32 I/O when conversion is supported; otherwise FP32)
- hubert_v2_int8.onnx
- rmvpe_mel.onnx
- rmvpe_e2e.onnx
- rvc_spectrogram.onnx
- speaker_embedding_initial.f32
- bundle.json
- ort_training/ with the training model, optimizer, and checkpoint
- optional retrieval_index.rvcidx, generated from the on-device training dataset

No personal voice recording is uploaded by the workflow. Training data stays on the device when using the Swift sample builder.

## Import an existing RVC v2 model

Use Tools/RVCV2Training/export_rvc_v2_checkpoint.py with an official RVC source checkout, a v2 F0 .pth checkpoint, its matching config JSON, and a generated RVCKit feature bundle. The script exports the selected speaker ID into the same dynamic ONNX generator interface used by the on-device pipeline. Only v2 + F0 checkpoints are accepted.

Use `RVCV2ModelImportAssessment.inspect(url)` before presenting an import action. It reports whether the selected input is a complete RVCKit bundle, a checkpoint that needs conversion, a standalone ONNX graph, or an unsupported legacy index. It does not claim that a .pth file can run directly.

## Build and activate the iOS runtime

Run **Build ONNX Runtime iOS training framework** in Actions. It builds ONNX Runtime 1.24.2 for iOS arm64 with training APIs and CoreML enabled, publishes the C and Objective-C XCFramework archives to an immutable GitHub Release, then updates Package.swift with their checksums and binary URLs.

After that workflow succeeds, refresh the Swift package in Swift Playgrounds. Before the runtime build is published and the manifest is updated, the ONNX-backed APIs remain unavailable in a plain package import.

## Swift Playgrounds

1. Open an App playground.
2. Add the package: https://github.com/yanyantukebo1224/SwiftPKGforRVC
3. Select the RVCKit product.
4. Use import RVCKit.

iPadOS 17 or later is required. Apple Silicon is recommended.

## Detailed inference and training usage

See [RVC v2 inference and on-device adaptation](Docs/RVC_V2_INFERENCE.md) for Swift examples covering model loading, offline conversion, dataset preparation, training, retrieval-index generation, and importing an existing v2 F0 checkpoint.

## Audio and inference notes

HuBERT input is 16 kHz mono. Its v2 768-dimensional output is aligned by repeating each 50 Hz frame twice, matching the official RVC 100 Hz nearest-neighbor path. RMVPE is exported with the official 16 kHz / 1024 FFT / 160 hop frontend and local-average-cents decoder. The RVC spectrogram export matches the training configuration's FFT and hop size.

The YIN estimator remains available as a lightweight fallback, but RMVPE is the recommended pitch path for RVC v2 conversion. Build an optional retrieval index from the compact dataset with RVCV2RetrievalIndexBuilder; RVCV2ModelBundle automatically loads retrieval_index.rvcidx when present.

## Realtime status

The existing microphone adapter captures audio, but does not yet feed a streaming inference worker or schedule converted audio output. Do not run ONNX inference inside the microphone callback.

## Development

On a Mac with Swift 6:

    swift build
    swift test

GitHub Actions runs the Swift package checks. The ONNX model export and iOS runtime build are separate manually triggered workflows.

## License

No project-wide license has been selected. Until one is added, do not assume this repository grants permission to redistribute or reuse its code. Third-party components retain their own licenses.
