# ONNX Runtime iOS runtime status

## Verified on 2026-12-07

- The Swift Package CI passed on commit `203956831b672ba05895bf87a03615d5c3d86b0c`: 29 tests passed.
- The ONNX Runtime iOS Training runtime build did not reach compilation. Its source checkout failed because `https://api.github.com/repos/microsoft/onnxruntime` returned HTTP 404.
- This is an upstream availability blocker, not a failure in the Swift package build. See the upstream status reports linked below.
- The runtime workflow is manual-only and checks upstream availability before attempting a long build. It does not silently switch to an unofficial source mirror.

## What remains blocked

1. Build the official iOS arm64 ONNX Runtime Training XCFramework with CoreML enabled.
2. Package the matching Objective-C Training bindings.
3. Link both into RVCKit and compile the ORT-backed inference and speaker-adaptation branches.
4. Run the ONNX model smoke test and verify a real audio conversion on iPad.

## What can continue independently

- Swift API and model-import validation.
- Audio file import/export and offline conversion UI.
- ONNX model bundle validation and exporter correctness tests.
- Full RVC v2 GAN training on a Mac/PC. This is separate from iPad on-device speaker adaptation.

## Source availability

Microsoft's ONNX Runtime repository has been returning 404 since November 2026. The package registries may continue to serve prebuilt artifacts, but the iOS Training source build requires the Objective-C bindings and a compatible iOS framework. RVCKit will not consume an unverified binary or source mirror just to make CI green.

References:
- https://github.com/onnx/onnx/issues/8842
- https://onnxruntime.ai/docs/install/
- https://onnxruntime.ai/docs/api/objectivec/Classes/ORTTrainingSession.html
