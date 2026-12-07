import Foundation
#if canImport(AVFAudio)
import AVFAudio

/// Captures microphone samples and forwards them to a realtime processing queue.
/// Do not run model inference or blocking file I/O inside the callback.
public final class RVCMicrophoneInput: @unchecked Sendable {
    private let engine = AVAudioEngine()
    private let lock = NSLock()
    private var running = false

    public init() {}

    public func start(onSamples: @escaping @Sendable ([Float], Int) -> Void) throws {
        lock.lock()
        defer { lock.unlock() }
        guard !running else { return }
        let input = engine.inputNode
        let format = input.outputFormat(forBus: 0)
        guard format.channelCount > 0, format.sampleRate > 0 else { throw RVCError.invalidAudioBuffer }
        let sampleRate = Int(format.sampleRate)
        input.installTap(onBus: 0, bufferSize: 1_024, format: format) { buffer, _ in
            guard let channelData = buffer.floatChannelData else { return }
            let count = Int(buffer.frameLength)
            guard count > 0 else { return }
            let channelCount = Int(buffer.format.channelCount)
            var mono = Array(repeating: Float.zero, count: count)
            for channel in 0..<channelCount {
                let source = channelData[channel]
                for frame in 0..<count {
                    mono[frame] += source[frame] / Float(channelCount)
                }
            }
            onSamples(mono, sampleRate)
        }
        do {
            try engine.start()
            running = true
        } catch {
            input.removeTap(onBus: 0)
            throw error
        }
    }

    public func stop() {
        lock.lock()
        defer { lock.unlock() }
        guard running else { return }
        engine.inputNode.removeTap(onBus: 0)
        engine.stop()
        running = false
    }

    deinit { stop() }
}
#endif
