import Foundation

/// Stateless audio utilities used before feature extraction and after synthesis.
public enum RVCSignalProcessor {
    /// Linear resampling for initial correctness. Replace with a band-limited resampler for production audio.
    public static func resample(_ samples: [Float], from sourceRate: Int, to targetRate: Int) throws -> [Float] {
        guard !samples.isEmpty, sourceRate > 0, targetRate > 0,
              samples.allSatisfy({ $0.isFinite }) else {
            throw RVCError.invalidAudioBuffer
        }
        if sourceRate == targetRate { return samples }
        let outputCount = max(1, Int((Double(samples.count) * Double(targetRate) / Double(sourceRate)).rounded()))
        if samples.count == 1 { return Array(repeating: samples[0], count: outputCount) }
        return (0..<outputCount).map { index in
            let position = Double(index) * Double(sourceRate) / Double(targetRate)
            let left = min(Int(position), samples.count - 1)
            let right = min(left + 1, samples.count - 1)
            let fraction = Float(position - Double(left))
            return samples[left] + (samples[right] - samples[left]) * fraction
        }
    }

    /// Removes DC offset and optionally peak-normalizes without changing the waveform's shape.
    public static func normalize(_ samples: [Float], targetPeak: Float = 0.95) throws -> [Float] {
        guard !samples.isEmpty, targetPeak > 0, targetPeak <= 1,
              samples.allSatisfy({ $0.isFinite }) else {
            throw RVCError.invalidAudioBuffer
        }
        let mean = samples.reduce(0.0) { $0 + Double($1) } / Double(samples.count)
        let centered = samples.map { $0 - Float(mean) }
        let peak = centered.reduce(Float.zero) { max($0, abs($1)) }
        guard peak > 1e-8 else { return centered }
        let gain = min(targetPeak / peak, 10)
        return centered.map { $0 * gain }
    }

    /// Splits mono audio into overlapping frames. The final incomplete frame is zero-padded.
    public static func frames(_ samples: [Float], frameLength: Int, hopLength: Int) throws -> [[Float]] {
        guard !samples.isEmpty, frameLength > 0, hopLength > 0,
              samples.allSatisfy({ $0.isFinite }) else {
            throw RVCError.invalidAudioBuffer
        }
        var result: [[Float]] = []
        var start = 0
        while start < samples.count {
            var frame = Array(samples[start..<min(start + frameLength, samples.count)])
            if frame.count < frameLength {
                frame.append(contentsOf: repeatElement(0, count: frameLength - frame.count))
            }
            result.append(frame)
            start += hopLength
        }
        return result
    }
}
