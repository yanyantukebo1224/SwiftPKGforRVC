import Foundation

/// Stateless audio utilities used before feature extraction and after synthesis.
public enum RVCSignalProcessor {
    /// Windowed-sinc resampling with an anti-aliasing cutoff for downsampling.
    /// A Blackman window keeps the filter compact while avoiding linear-interpolation
    /// high-frequency loss and obvious foldback when converting 44.1/48 kHz to 16 kHz.
    public static func resample(_ samples: [Float], from sourceRate: Int, to targetRate: Int) throws -> [Float] {
        guard !samples.isEmpty, sourceRate > 0, targetRate > 0,
              samples.allSatisfy({ $0.isFinite }) else {
            throw RVCError.invalidAudioBuffer
        }
        if sourceRate == targetRate { return samples }
        let outputCount = max(1, Int((Double(samples.count) * Double(targetRate) / Double(sourceRate)).rounded()))
        if samples.count == 1 { return Array(repeating: samples[0], count: outputCount) }

        let cutoff = min(1.0, Double(targetRate) / Double(sourceRate))
        let radius = min(256, max(16, Int(ceil(16.0 / cutoff))))
        let pi = Double.pi
        var output = Array(repeating: Float.zero, count: outputCount)

        for outputIndex in 0..<outputCount {
            let position = Double(outputIndex) * Double(sourceRate) / Double(targetRate)
            let center = Int(position)
            let first = max(0, center - radius)
            let last = min(samples.count - 1, center + radius)
            var weightedSample = 0.0
            var weightSum = 0.0

            if first <= last {
                for sampleIndex in first...last {
                    let distance = Double(sampleIndex) - position
                    let normalizedDistance = abs(distance) / Double(radius)
                    guard normalizedDistance <= 1 else { continue }
                    let window = 0.42
                        + 0.5 * cos(pi * normalizedDistance)
                        + 0.08 * cos(2 * pi * normalizedDistance)
                    let argument = pi * cutoff * distance
                    let sinc = abs(argument) < 1e-12 ? 1.0 : sin(argument) / argument
                    let weight = cutoff * sinc * window
                    weightedSample += Double(samples[sampleIndex]) * weight
                    weightSum += weight
                }
            }
            output[outputIndex] = Float(abs(weightSum) > 1e-12 ? weightedSample / weightSum : 0)
        }
        return output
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
