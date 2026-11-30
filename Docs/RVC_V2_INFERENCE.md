# RVC v2 inference and model import

## 1. Add RVCKit to Swift Playgrounds

1. Open an App project in Swift Playgrounds.
2. Add package: https://github.com/yanyantukebo1224/SwiftPKGforRVC
3. Select product `RVCKit`.
4. Import `RVCKit`.

RVCKit depends on Microsoft's ONNX Runtime Swift Package Manager package 1.24.2. The official package exposes the `OnnxRuntimeBindings` module used by RVCKit. It supplies the iOS inference runtime; it does not include ORT's training-specific Objective-C APIs.

## 2. Prepare a model bundle

A complete inference bundle requires:
- `bundle.json`
- `rvc_v2_inference.onnx`
- `hubert_v2_int8.onnx`
- `rmvpe_mel.onnx`
- `rmvpe_e2e.onnx`
- `rvc_spectrogram.onnx`
- `speaker_embedding_initial.f32`

Run **Build RVC v2 on-device training bundle** in GitHub Actions and download the inference artifact, or convert a standard RVC v2 F0 checkpoint using the Python exporter on a Mac/PC/CI runner. Extract the bundle into the app's local Documents directory.

## 3. Import preflight

Before presenting an import action:

    let assessment = RVCV2ModelImportAssessment.inspect(selectedURL)
    guard assessment.canLoadForInference else {
        print(assessment.message)
        print(assessment.missingFiles)
        return
    }

The preflight checks expected file presence. Actual ONNX graph signatures and runtime compatibility are checked when the model loads.

### Existing model compatibility

| Input | Current behavior |
|---|---|
| Standard RVC v2 F0 .pth | Convert using the included Python exporter on a Mac/PC/CI runner |
| RVC v1 or non-F0 .pth | Not supported by current exporter |
| Standalone generator .onnx | Insufficient without feature models and metadata |
| Legacy FAISS .index | Not read directly; build/convert compact .rvcidx |
| Complete RVCKit bundle | Ready for runtime loading |

The iPad runs the resulting ONNX bundle. It does not run PyTorch or the Python exporter, so direct .pth-to-ONNX conversion on iPad is not supported yet.

## 4. Offline inference

    let model = try RVCV2ModelBundle(directory: bundleDirectory)
    let converter = try model.makeConversionPipeline()
    let source = try RVCAudioChunk(samples: monoSamples, sampleRate: inputSampleRate)
    let converted = try await converter.convert(source, semitoneShift: 0)

Input audio is resampled to 16 kHz for HuBERT and RMVPE. HuBERT v2 produces 768-D features aligned to RVC's 100 Hz frame grid. RMVPE returns continuous F0; RVCKit computes coarse-F0 mel bins and the generator outputs audio at the bundle sample rate.

If the bundle contains `retrieval_index.rvcidx`, the factory loads it and enables retrieval blending. The compact index stores up to 8,192 768-D Float16 vectors (about 12 MiB).

## 5. Training choices

For quality-oriented training, use the upstream full RVC v2 trainer described in [RVC_V2_FULL_TRAINING.md](RVC_V2_FULL_TRAINING.md), then convert its trained v2 F0 checkpoint into an RVCKit bundle.

The ONNX Runtime on-device training path is a separate low-memory speaker-conditioning adaptation mode. It is not the full official RVC GAN trainer. It needs the training-enabled iOS runtime, training graph, optimizer graph, and checkpoint artifacts. The standard ONNX Runtime SPM package used for inference excludes training Objective-C APIs.

## Current status

- ONNX inference code is wired to the official ONNX Runtime SPM package.
- Model bundle validation and import preflight are implemented.
- Existing v2 F0 checkpoint conversion is available on a Python-capable computer/CI runner.
- Physical iPad model load and real-audio conversion are still unverified.
- Real-time microphone streaming and output scheduling are not implemented.
