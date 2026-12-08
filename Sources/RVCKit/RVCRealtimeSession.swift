import Foundation
#if canImport(AVFAudio)
import AVFAudio

/// A backend that converts one bounded audio window. Implementations may wrap an MLX or ONNX pipeline.
public protocol RVCRealtimeConversionBackend: Sendable {
    var inputSampleRate: Int { get }
    var outputSampleRate: Int { get }
    func convert(_ audio: RVCAudioChunk) async throws -> RVCAudioChunk
}

/// Closure adapter so an existing conversion pipeline can be connected without coupling RVCKit to its runtime.
public struct RVCRealtimeConverterAdapter: RVCRealtimeConversionBackend, Sendable {
    public let inputSampleRate: Int
    public let outputSampleRate: Int
    private let operation: @Sendable (RVCAudioChunk) async throws -> RVCAudioChunk

    public init(
        inputSampleRate: Int,
        outputSampleRate: Int,
        convert: @escaping @Sendable (RVCAudioChunk) async throws -> RVCAudioChunk
    ) throws {
        guard inputSampleRate > 0, outputSampleRate > 0 else {
            throw RVCError.invalidConfiguration("Realtime sample rates must be positive.")
        }
        self.inputSampleRate = inputSampleRate
        self.outputSampleRate = outputSampleRate
        self.operation = convert
    }

    public func convert(_ audio: RVCAudioChunk) async throws -> RVCAudioChunk {
        try await operation(audio)
    }
}

/// Plays converted mono Float32 chunks through a dedicated AVAudioEngine output node.
public final class RVCRealtimeAudioOutput: @unchecked Sendable {
    private let lock = NSLock()
    private let engine = AVAudioEngine()
    private let player = AVAudioPlayerNode()
    private var format: AVAudioFormat?
    private var started = false

    public init() {}

    public func start(sampleRate: Int) throws {
        lock.lock()
        defer { lock.unlock() }
        guard sampleRate > 0 else { throw RVCError.invalidConfiguration("Output sample rate must be positive.") }
        guard !started else { return }
        guard let format = AVAudioFormat(
            commonFormat: .pcmFormatFloat32,
            sampleRate: Double(sampleRate),
            channels: 1,
            interleaved: false
        ) else {
            throw RVCError.inferenceFailed("Could not create realtime output format.")
        }
        self.format = format
        engine.attach(player)
        engine.connect(player, to: engine.mainMixerNode, format: format)
        try engine.start()
        player.play()
        started = true
    }

    public func enqueue(_ audio: RVCAudioChunk) throws {
        lock.lock()
        defer { lock.unlock() }
        guard started, let format, Int(format.sampleRate.rounded()) == audio.sampleRate,
              !audio.samples.isEmpty,
              let buffer = AVAudioPCMBuffer(
                pcmFormat: format,
                frameCapacity: AVAudioFrameCount(audio.samples.count)
              ),
              let destination = buffer.floatChannelData?[0] else {
            throw RVCError.invalidAudioBuffer
        }
        buffer.frameLength = AVAudioFrameCount(audio.samples.count)
        for index in audio.samples.indices { destination[index] = audio.samples[index] }
        player.scheduleBuffer(buffer, completionHandler: nil)
    }

    public func stop() {
        lock.lock()
        defer { lock.unlock() }
        guard started else { return }
        player.stop()
        engine.stop()
        engine.detach(player)
        format = nil
        started = false
    }

    deinit { stop() }
}

/// Microphone-to-converter-to-speaker streaming coordinator.
/// Windows overlap by a small amount to reduce audible discontinuities at chunk boundaries.
public actor RVCRealtimeSession {
    private struct InputFrame: Sendable {
        let samples: [Float]
        let sampleRate: Int
    }

    private let backend: any RVCRealtimeConversionBackend
    private let microphone: RVCMicrophoneInput
    private let output: RVCRealtimeAudioOutput
    private let stream: AsyncStream<InputFrame>
    private let continuation: AsyncStream<InputFrame>.Continuation
    private let chunkSamples: Int
    private let overlapSamples: Int
    private var pending: [Float] = []
    private var worker: Task<Void, Never>?
    private var running = false
    private var hasStarted = false
    private var emittedFirstWindow = false
    private let onError: (@Sendable (String) -> Void)?

    public init(
        backend: any RVCRealtimeConversionBackend,
        chunkDuration: TimeInterval = 1.0,
        overlapDuration: TimeInterval = 0.2,
        onError: (@Sendable (String) -> Void)? = nil
    ) throws {
        guard backend.inputSampleRate > 0, backend.outputSampleRate > 0,
              chunkDuration.isFinite, overlapDuration.isFinite,
              chunkDuration >= 0.25, overlapDuration >= 0.05,
              overlapDuration < chunkDuration else {
            throw RVCError.invalidConfiguration("Realtime chunk/overlap durations are invalid.")
        }
        self.backend = backend
        self.microphone = RVCMicrophoneInput()
        self.output = RVCRealtimeAudioOutput()
        self.chunkSamples = Int((Double(backend.inputSampleRate) * chunkDuration).rounded())
        self.overlapSamples = Int((Double(backend.inputSampleRate) * overlapDuration).rounded())
        self.onError = onError
        let pair = AsyncStream<InputFrame>.makeStream(
            bufferingPolicy: .bufferingNewest(8)
        )
        self.stream = pair.stream
        self.continuation = pair.continuation
    }

    public func start() throws {
        guard !running else { return }
        guard !hasStarted else {
            throw RVCError.invalidConfiguration("A realtime session can only be started once. Create a new session to restart.")
        }
        hasStarted = true
        #if os(iOS)
        let session = AVAudioSession.sharedInstance()
        try session.setCategory(.playAndRecord, mode: .voiceChat, options: [.defaultToSpeaker, .allowBluetooth])
        try session.setActive(true)
        #endif
        try output.start(sampleRate: backend.outputSampleRate)
        worker = Task { [weak self, stream] in
            for await frame in stream {
                guard !Task.isCancelled else { break }
                await self?.process(frame)
            }
        }
        do {
            try microphone.start { [weak self, continuation] samples, sampleRate in
                let result = continuation.yield(InputFrame(samples: samples, sampleRate: sampleRate))
                if case .dropped = result {
                    Task { await self?.resetAfterInputDrop() }
                }
            }
            running = true
        } catch {
            worker?.cancel()
            worker = nil
            output.stop()
            throw error
        }
    }

    public func stop() {
        guard running else { return }
        running = false
        microphone.stop()
        continuation.finish()
        worker?.cancel()
        worker = nil
        pending.removeAll(keepingCapacity: false)
        output.stop()
        #if os(iOS)
        try? AVAudioSession.sharedInstance().setActive(false, options: .notifyOthersOnDeactivation)
        #endif
    }

    private func process(_ frame: InputFrame) async {
        guard running, frame.sampleRate > 0 else { return }
        do {
            let normalized = frame.sampleRate == backend.inputSampleRate
                ? frame.samples
                : try RVCSignalProcessor.resample(frame.samples, from: frame.sampleRate, to: backend.inputSampleRate)
            pending.append(contentsOf: normalized)
            let windowCount = chunkSamples + overlapSamples
            while pending.count >= windowCount {
                let window = Array(pending.prefix(windowCount))
                pending.removeFirst(chunkSamples)
                let input = try RVCAudioChunk(samples: window, sampleRate: backend.inputSampleRate)
                let converted = try await backend.convert(input)
                guard converted.sampleRate == backend.outputSampleRate else {
                    throw RVCError.inferenceFailed("Realtime backend returned an unexpected sample rate.")
                }
                let overlapOut = Int((Double(overlapSamples) * Double(backend.outputSampleRate) / Double(backend.inputSampleRate)).rounded())
                let chunkOut = Int((Double(chunkSamples) * Double(backend.outputSampleRate) / Double(backend.inputSampleRate)).rounded())
                let start = emittedFirstWindow ? overlapOut : 0
                let end = min(converted.samples.count, start + chunkOut)
                guard end > start else { throw RVCError.inferenceFailed("Realtime backend returned an empty audio window.") }
                let outputSamples = Array(converted.samples[start..<end])
                let outputChunk = try RVCAudioChunk(samples: outputSamples, sampleRate: backend.outputSampleRate)
                try output.enqueue(outputChunk)
                emittedFirstWindow = true
            }
        } catch {
            onError?(error.localizedDescription)
        }
    }

    private func resetAfterInputDrop() {
        pending.removeAll(keepingCapacity: true)
        emittedFirstWindow = false
    }

    deinit {
        worker?.cancel()
        microphone.stop()
        output.stop()
    }
}
#endif
