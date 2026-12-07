# iPad on-device training plan

## Important distinction

ONNX Runtime inference and ONNX Runtime Training are different runtimes. An inference session cannot calculate gradients or update weights. Official ONNX Runtime iOS documentation lists separate training CocoaPods for C and Objective-C. This repository does not yet bundle either runtime.

## Proposed staged training

### Stage A — dataset preparation on iPad
- Import audio files from Files.
- Decode to mono Float32 and resample to the model target rate.
- Check clipping, silence, duration, and invalid samples.
- Store a JSON manifest with relative file names and speaker IDs.
- Process one short segment at a time; do not retain the full dataset in RAM.

### Stage B — feature cache
- Run the same content encoder and F0 estimator used by inference.
- Cache content features and F0 in chunked files.
- Record model hashes, sample rate, hop length, encoder version, and preprocessing parameters.
- Invalidate cache whenever any of those values change.

### Stage C — practical first training target
- RVCKit includes a per-channel affine speaker-feature adapter with a pure Swift SGD step and JSON checkpoint save/load.
- `RVCSpeakerFeatureAdapterTrainer` now trains the adapter over aligned 768-D HuBERT feature pairs and reports initial/final loss.
- The iPad demo can extract features from source and target recordings, train the adapter, and save `speaker_feature_adapter.json` into the imported model folder.
- The conversion pipeline automatically loads that checkpoint and applies the adapter before retrieval blending.
- Use the same spoken content in both recordings; this lightweight adapter is a limited feature transform, not a 256-D RVC speaker embedding update or full GAN training.
- After that, attempt a limited subset of generator parameters.
- Freeze the large content encoder and most of the generator.
- Use small batches, gradient accumulation, periodic checkpoints, and cancellation.
- Validate the resulting adapter against held-out clips before exporting it.

This is a real on-device optimization task, but it is not equivalent to training a complete RVC GAN from scratch.

### Stage D — MLX migration and expanded RVC training
The MLX-native training backend is not yet connected to RVCKit. The current lightweight feature adapter is a functional on-device learning path but is not implemented with MLX. The next MLX step is to integrate the official mlx-swift runtime and implement a compatible differentiable RVC feature/speaker adaptation module, then validate it on a physical iPad.


A full RVC training path additionally needs compatible forward and backward training graphs, optimizer state, discriminator and feature losses, and checkpoint conversion. Generator, posterior encoder, flow, and discriminator must have matching tensor contracts. This is a later milestone after a small training run can be saved and resumed reliably.

## Runtime strategy

- Inference: ONNX Runtime iOS, preferably with CoreML execution provider where supported.
- Training: evaluate ONNX Runtime Training iOS separately; package availability and Swift Playgrounds compatibility must be verified.
- If Training cannot be consumed as a Swift package in Playgrounds, keep the public RVCKit training API stable and provide a separately built iOS XCFramework through reproducible CI.
- Do not assume MLX Swift is a drop-in RVC training backend: the model graph and required operators need an explicit port.

## Memory and thermal policy

- Stream audio from disk instead of loading the full dataset.
- Use short crops and batch size 1 initially.
- Checkpoint frequently and support pause/cancel.
- Keep training and microphone conversion mutually exclusive in the first release.
- Report memory pressure and thermal throttling rather than silently increasing batch size.

## Current implementation status

RVCKit currently defines training configuration, dataset-example metadata, a backend protocol, progress reporting, and checkpoint APIs. A concrete optimizer/runtime backend is not included yet.
