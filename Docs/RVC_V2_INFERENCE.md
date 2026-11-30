# RVC v2 inference and on-device adaptation

## 1. Import preflight

Before starting an import, inspect the selected file or extracted directory:

    let assessment = RVCV2ModelImportAssessment.inspect(selectedURL)
    guard assessment.canLoadForInference else {
        print(assessment.message)
        print(assessment.missingFiles)
        return
    }

A complete inference bundle requires bundle.json, the RVC v2 generator, HuBERT, both RMVPE components, the matching spectrogram frontend, and the initial speaker embedding. The preflight checks file presence; the actual ONNX graph signatures and runtime provider are validated during model loading.

### Existing model compatibility

| Input | Current behavior |
|---|---|
| Standard RVC v2 F0 .pth | Recognized; convert to an RVCKit bundle with the included Python exporter on a Mac/PC/CI runner |
| RVC v1 or non-F0 .pth | Not supported by the current exporter |
| Standalone generator .onnx | Not enough; the feature models and metadata are also required |
| Legacy FAISS .index | Not read directly; convert/build the compact .rvcidx index |
| Complete RVCKit bundle | Ready for runtime loading |

The .pth importer uses the selected speaker ID and requires a matching config and feature bundle at the same sample rate. Direct .pth-to-ONNX conversion on iPad is not implemented: RVCKit's iOS runtime executes ONNX graphs but does not contain PyTorch or the Python exporter. The conversion tool is in Tools/RVCV2Training/export_rvc_v2_checkpoint.py.

## 2. Generate a model bundle

Run the GitHub Actions workflow **Build RVC v2 on-device training bundle** and choose 40 kHz or 48 kHz. It publishes two artifacts. For conversion, download rvc-v2-inference-<sample_rate>; for on-device training, download rvc-v2-training-<sample_rate>. Extract the chosen artifact into the app's local Documents directory.

The inference artifact includes the RVC v2 generator, INT8 HuBERT v2, RMVPE frontend/network, matching linear spectrogram frontend, initial speaker embedding, and metadata. Generator weights are converted to FP16 with FP32 inputs/outputs when supported; the exporter records a safe FP32 fallback if conversion is unavailable. The training artifact contains those same files plus ONNX Runtime training graphs, optimizer, and checkpoint.

## 3. Activate the iOS runtime

Run **Build ONNX Runtime iOS training framework**. On success it publishes the iOS arm64 C and Objective-C XCFrameworks, computes SwiftPM checksums, and updates Package.swift. Refresh the Swift package in Swift Playgrounds after the workflow's commit appears.

The inference and training APIs are only available when the training-enabled Objective-C runtime is linked. The source deliberately reports runtime availability as false rather than substituting a fake backend.

## 4. Offline inference

The model bundle factory wires together the content encoder, RMVPE, optional retrieval index, and generator. CoreML is attempted for the generator; if the provider cannot be attached, ONNX Runtime continues with CPU execution:

    let model = try RVCV2ModelBundle(directory: bundleDirectory)
    let converter = try model.makeConversionPipeline()
    let source = try RVCAudioChunk(samples: monoSamples, sampleRate: inputSampleRate)
    let converted = try await converter.convert(source, semitoneShift: 0)

Input audio is resampled to 16 kHz for HuBERT and RMVPE. HuBERT produces 768-dimensional features, aligned to RVC's 100 Hz frame grid. RMVPE returns continuous F0; RVCKit interpolates unvoiced gaps, applies the semitone shift, and computes the official 1...255 coarse-F0 mel bins. The dynamic RVC v2 ONNX generator produces audio at the model's sample rate.

If the bundle folder contains retrieval_index.rvcidx, the factory loads it and enables the default 0.75 index blend. Pass a different index rate to makeConversionPipeline to adjust it.

## 5. Prepare on-device training data

Use the same feature models for training-window creation:

    let model = try RVCV2ModelBundle(directory: bundleDirectory)
    let writer = try RVCV2TrainingDatasetWriter(
        directory: datasetDirectory,
        frames: model.segmentSamples / model.hopLength,
        spectrogramChannels: model.spectrogramChannels,
        segmentSamples: model.segmentSamples,
        latentChannels: model.latentChannels
    )
    let builder = try model.makeTrainingSampleBuilder()
    let written = try await builder.appendAllSegments(from: source, to: writer)
    let dataset = try RVCV2TrainingDataset(directory: datasetDirectory)

The builder processes one segment at a time with 0.5 seconds of context around the target window. The dataset stores HuBERT features and spectrograms as Float16, coarse F0 as UInt8, and waveform as PCM16. The reader memory-maps the file and expands one sample at a time.

## 6. Train the lightweight speaker adapter

The current training graph freezes all pretrained generator weights and updates one 256-dimensional speaker-conditioning vector. It uses waveform L1 reconstruction and the RVC KL term. The full multi-period discriminator, adversarial loss, feature-matching loss, and mel loss are intentionally omitted.

    let trainerBundle = try RVCV2TrainingBundle(directory: model.directory)
    let trainer = try RVCV2OnDeviceTrainer(bundle: trainerBundle)
    try await trainer.train(
        sampleCount: dataset.count,
        epochs: 2,
        checkpointEvery: 50,
        batchProvider: { index in try dataset.loadBatch(at: index) }
    )
    _ = try await trainer.exportSpeakerEmbedding()

The exported speaker_embedding.f32 is automatically preferred by RVCV2ModelBundle on the next load. Training is not active until the training-enabled ONNX Runtime framework has been built and linked through SwiftPM.

## 7. Build a compact retrieval index

After preparing the dataset:

    let indexURL = model.directory.appendingPathComponent("retrieval_index.rvcidx")
    let vectorCount = try RVCV2RetrievalIndexBuilder.build(
        from: dataset,
        to: indexURL,
        maximumVectors: 8_192
    )

The index stores at most 8,192 768-D vectors as Float16, roughly 12 MiB. Inference uses top-8 exact L2 neighbors and inverse-distance-squared weighting. Remove the file to disable retrieval.

## Current scope

- Offline/batch conversion and compact retrieval-index search are implemented in the runtime-backed Swift source.
- A file/directory preflight API prevents treating .pth, standalone .onnx, or FAISS .index files as ready-to-run bundles.
- The lightweight speaker-conditioning training graph and disk-backed dataset path are implemented.
- Full official RVC GAN training is not implemented.
- Live microphone-to-speaker streaming and output scheduling are not implemented.
- The ONNX model exporter and iOS runtime build workflows still require manual GitHub Actions runs; the model graphs have not yet been validated on a physical iPad.
