# RVC v2 lightweight on-device speaker adaptation

## What the official RVC v2 trainer does

The official workflow has five main stages:

1. Preprocess and split source recordings.
2. Extract continuous and coarse F0.
3. Extract 768-dimensional HuBERT features for v2.
4. Train the RVC generator and discriminator with adversarial, feature-matching, mel, and KL losses.
5. Build the retrieval index from the training features.

References:
- [Official RVC v2 CLI training workflow](https://github.com/RVC-Project/Retrieval-based-Voice-Conversion-WebUI/blob/main/docs/en/cli.md)
- [Official RVC training implementation](https://github.com/RVC-Project/Retrieval-based-Voice-Conversion-WebUI/blob/main/train/train.py)
- [Official RVC v2 generator architecture](https://github.com/RVC-Project/Retrieval-based-Voice-Conversion-WebUI/blob/main/infer/module/models.py)

## Why the full trainer is not the first iPad target

The official trainer updates both a large generator and a multi-period discriminator. It also retains activations for several loss paths and AdamW state for the trainable networks. Copying that configuration directly to an iPad would waste memory and storage.

The first device mode therefore uses **RVC v2 speaker-conditioning adaptation**:

- Uses the official SynthesizerTrnMs768NSFsid generator architecture and pretrained RVC v2 generator weights.
- Freezes all pretrained generator parameters.
- Adds one trainable 256-dimensional speaker-conditioning vector, initialized from the pretrained speaker table.
- Uses the official posterior encoder, flow, NSF decoder, and KL loss path.
- Uses waveform L1 reconstruction plus the official RVC KL term.
- Runs one short window per optimizer step, with a small AdamW state.

This reduces the trainable parameter count to 256 values. It is a practical adaptation mode, not a claim that the complete official GAN trainer has been reproduced. It omits the discriminator, adversarial loss, feature-matching loss, and mel loss; voice similarity may therefore be lower than a full RVC training run.

The output is a speaker vector used with the bundled RVC inference graph. It is **not** a standard portable RVC .pth checkpoint.

## Storage format

RVCV2TrainingDatasetWriter writes one append-only samples.bin file plus a small JSON manifest. It stores:

| Data | Stored type | Reason |
|---|---|---|
| HuBERT features (768-D) | Float16 | Half the size of Float32 |
| Coarse F0 | UInt8 | RVC coarse pitch is in the 0–255 range |
| Continuous F0 | Float16 | Half the size of Float32 |
| Spectrogram | Float16 | Half the size of Float32 |
| Waveform | PCM16 | Half the size of Float32 |
| Latent noise | Not stored | Generated per training step |

The reader memory-maps the data file and expands only the requested training window to Float32. The training loop accepts a batchProvider closure, so the entire dataset is never loaded into RAM.

## Build the training bundle

Open the repository's **Actions** tab, select **Build RVC v2 on-device training bundle**, choose 40 kHz or 48 kHz, and run the workflow. It:

1. Clones the official RVC implementation at build time.
2. Downloads the matching official pretrained v2 generator.
3. Exports the fixed-window training graph, optimizer/checkpoint artifacts, and a matching inference graph.
4. Validates the generated ONNX files.
5. Uploads the bundle as a 30-day Actions artifact.

The workflow does not upload or process a user's personal voice recordings.

## Build the iOS training runtime

A second manual workflow, **Build ONNX Runtime iOS training framework**, checks out ONNX Runtime 1.24.2 and builds the iOS arm64 framework with the official training API build flag enabled. It stages the official C and Objective-C training pod archives as a GitHub Actions artifact.

This is a build artifact, not yet a SwiftPM dependency. The next packaging step is to turn the training Objective-C framework into a SwiftPM binary target and link it to RVCKit. The current package therefore still reports the training runtime as unavailable until that is completed.

## Runtime status and remaining integration

ONNX Runtime has a separate on-device training API. A training-enabled runtime requires a training graph, optimizer graph, checkpoint state, and optionally an evaluation graph. The iOS Objective-C API exposes trainStep, optimizerStep, lazyResetGrad, and checkpoint saving.

References:
- [ONNX Runtime iOS on-device training tutorial](https://onnxruntime.ai/docs/tutorials/on-device-training/ios-app.html)
- [ORTTrainingSession API](https://onnxruntime.ai/docs/api/objectivec/Classes/ORTTrainingSession.html)
- [Build ONNX Runtime with training APIs](https://onnxruntime.ai/docs/build/training.html)

RVCV2OnDeviceTrainer contains the real Swift training-session path behind canImport(onnxruntime_training_objc). The current SwiftPM package does not yet bundle that training-enabled iOS framework, so RVCV2TrainingRuntimeAvailability.isAvailable remains false in a plain Swift Playgrounds package import. The ONNX artifact exporter and compact dataset store are implemented; packaging and linking the training-enabled iOS runtime into a SwiftPM binary target is the next integration task.

HuBERT/RMVPE feature extraction on iPad, end-to-end audio preprocessing, and conversion of the learned speaker vector into a conventional RVC .pth checkpoint are also not complete.
