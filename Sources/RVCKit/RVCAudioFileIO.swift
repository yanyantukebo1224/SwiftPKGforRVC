import Foundation
#if canImport(AVFoundation)
import AVFoundation

/// Reads common iOS-supported audio files into RVCKit's mono Float32 representation
/// and writes converted audio as a 32-bit PCM WAV file.
public enum RVCAudioFileIO {
    public static func readMono(from url: URL) throws -> RVCAudioChunk {
        guard url.isFileURL else {
            throw RVCError.invalidConfiguration("Audio input must be a local file URL.")
        }
        let file = try AVAudioFile(forReading: url)
        let format = file.processingFormat
        guard format.sampleRate > 0, format.channelCount > 0 else {
            throw RVCError.invalidAudioBuffer
        }
        let capacity = AVAudioFrameCount(file.length)
        guard capacity > 0,
              let buffer = AVAudioPCMBuffer(pcmFormat: format, frameCapacity: capacity) else {
            throw RVCError.invalidAudioBuffer
        }
        try file.read(into: buffer)
        guard buffer.frameLength > 0,
              let channels = buffer.floatChannelData else {
            throw RVCError.invalidAudioBuffer
        }

        let frameCount = Int(buffer.frameLength)
        let channelCount = Int(format.channelCount)
        var mono = Array(repeating: Float.zero, count: frameCount)
        for channel in 0..<channelCount {
            let source = channels[channel]
            for frame in 0..<frameCount {
                mono[frame] += source[frame] / Float(channelCount)
            }
        }
        return try RVCAudioChunk(samples: mono, sampleRate: Int(format.sampleRate.rounded()))
    }

    public static func writeWAV(_ audio: RVCAudioChunk, to url: URL) throws {
        guard url.isFileURL else {
            throw RVCError.invalidConfiguration("Audio output must be a local file URL.")
        }
        guard let format = AVAudioFormat(
            commonFormat: .pcmFormatFloat32,
            sampleRate: Double(audio.sampleRate),
            channels: 1,
            interleaved: false
        ), let buffer = AVAudioPCMBuffer(
            pcmFormat: format,
            frameCapacity: AVAudioFrameCount(audio.samples.count)
        ), let destination = buffer.floatChannelData?[0] else {
            throw RVCError.inferenceFailed("Could not allocate the output audio buffer.")
        }

        buffer.frameLength = AVAudioFrameCount(audio.samples.count)
        for index in audio.samples.indices {
            destination[index] = audio.samples[index]
        }
        let file = try AVAudioFile(
            forWriting: url,
            settings: format.settings,
            commonFormat: .pcmFormatFloat32,
            interleaved: false
        )
        try file.write(from: buffer)
    }
}
#endif
