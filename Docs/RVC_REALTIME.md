# Realtime conversion

## API

- `RVCRealtimeConversionBackend` defines the model-side chunk conversion contract.
- `RVCRealtimeConverterAdapter` adapts an async conversion closure.
- `RVCRealtimeSession` captures microphone audio, normalizes it to the backend input rate, assembles overlapping windows, calls the backend sequentially, trims repeated context, and schedules output through AVAudioEngine.
- `RVCV2ConversionPipeline.makeRealtimeBackend()` creates an ONNX-backed adapter when the ONNX Runtime binding is present.

## Basic use

```swift
let bundle = try RVCV2ModelBundle(directory: modelDirectory)
let pipeline = try bundle.makeConversionPipeline()
let backend = try pipeline.makeRealtimeBackend()
let session = try RVCRealtimeSession(backend: backend)
try await session.start()

// Later:
await session.stop()
```

The session is single-use; create a new instance to restart. The app must include an `NSMicrophoneUsageDescription` entry and obtain microphone permission.

## Audio behavior

- Default conversion window: 1.0 seconds.
- Default overlap: 0.2 seconds.
- Input is converted to the backend's declared sample rate.
- The worker processes windows sequentially.
- A bounded input stream drops old frames if inference cannot keep up, then resets the partial window to prevent mixing discontinuous audio.
- Output chunks are queued to an AVAudioPlayerNode.

The overlap reduces boundary artifacts but does not provide full streaming-state continuity. Each window is independently passed through the backend. Expect latency of at least one window plus inference time, and possible artifacts at boundaries. Tune window/overlap values only after measuring the target device and model.

## MLX integration

The session is backend-agnostic. An MLX implementation can conform to `RVCRealtimeConversionBackend` without changing microphone capture or output scheduling. The current built-in convenience adapter wraps the ONNX pipeline only; it is not an MLX backend.
