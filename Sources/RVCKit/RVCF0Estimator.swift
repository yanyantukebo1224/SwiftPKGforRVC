import Foundation

public protocol RVCF0Estimating: Sendable {
    func estimate(_ samples: [Float], sampleRate: Int) throws -> Float?
}

/// A compact YIN estimator intended as a portable baseline, not a replacement for RMVPE.
public struct RVCYINF0Estimator: RVCF0Estimating {
    public var minimumFrequency: Float
    public var maximumFrequency: Float
    public var threshold: Float

    public init(minimumFrequency: Float = 65, maximumFrequency: Float = 1_000, threshold: Float = 0.15) {
        self.minimumFrequency = minimumFrequency
        self.maximumFrequency = maximumFrequency
        self.threshold = threshold
    }

    public func estimate(_ samples: [Float], sampleRate: Int) throws -> Float? {
        guard samples.count >= 32, sampleRate > 0, samples.allSatisfy({ $0.isFinite }),
              minimumFrequency > 0, maximumFrequency > minimumFrequency,
              threshold > 0, threshold < 1 else {
            throw RVCError.invalidAudioBuffer
        }
        let minLag = max(2, Int(Float(sampleRate) / maximumFrequency))
        let maxLag = min(samples.count / 2, Int(Float(sampleRate) / minimumFrequency))
        guard maxLag > minLag else { return nil }

        var difference = Array(repeating: Float.zero, count: maxLag + 1)
        for lag in 1...maxLag {
            var sum: Float = 0
            for index in 0..<(samples.count - lag) {
                let delta = samples[index] - samples[index + lag]
                sum += delta * delta
            }
            difference[lag] = sum
        }

        var cumulative = Array(repeating: Float.zero, count: maxLag + 1)
        var running: Float = 0
        for lag in 1...maxLag {
            running += difference[lag]
            cumulative[lag] = running > 0 ? difference[lag] * Float(lag) / running : 1
        }

        var selected: Int?
        if minLag <= maxLag {
            for lag in minLag...maxLag where cumulative[lag] < threshold {
                var candidate = lag
                while candidate < maxLag && cumulative[candidate + 1] < cumulative[candidate] {
                    candidate += 1
                }
                selected = candidate
                break
            }
        }
        guard let lag = selected else { return nil }

        let left = max(lag - 1, 1)
        let right = min(lag + 1, maxLag)
        let a = cumulative[left]
        let b = cumulative[lag]
        let c = cumulative[right]
        let denominator = 2 * (2 * b - a - c)
        let correction = abs(denominator) > 1e-8 ? (c - a) / denominator : 0
        let refinedLag = Float(lag) + correction
        guard refinedLag > 0 else { return nil }
        return Float(sampleRate) / refinedLag
    }
}
