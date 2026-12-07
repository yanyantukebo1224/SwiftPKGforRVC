import Foundation

/// Experimental lightweight per-channel affine adapter for speaker-feature adaptation.
/// This is a trainable component, not a full RVC generator or GAN trainer.
public struct RVCSpeakerFeatureAdapter: Codable, Sendable, Equatable {
    public private(set) var scale: [Float]
    public private(set) var bias: [Float]

    public var featureDimension: Int { scale.count }

    public init(featureDimension: Int) throws {
        guard featureDimension > 0 else {
            throw RVCError.invalidConfiguration("Feature dimension must be positive.")
        }
        self.scale = Array(repeating: 1, count: featureDimension)
        self.bias = Array(repeating: 0, count: featureDimension)
    }

    public init(scale: [Float], bias: [Float]) throws {
        guard !scale.isEmpty, scale.count == bias.count,
              scale.allSatisfy(\.isFinite), bias.allSatisfy(\.isFinite) else {
            throw RVCError.invalidConfiguration("Speaker adapter scale and bias must be finite, non-empty, and equally sized.")
        }
        self.scale = scale
        self.bias = bias
    }

    /// Applies the learned affine transform to the last tensor dimension.
    public func apply(to input: RVCTensor) throws -> RVCTensor {
        guard input.shape.last == featureDimension else {
            throw RVCError.invalidConfiguration("Input tensor's last dimension does not match adapter size.")
        }
        let output = input.values.enumerated().map { index, value in
            value * scale[index % featureDimension] + bias[index % featureDimension]
        }
        return try RVCTensor(shape: input.shape, values: output)
    }

    /// Performs one mean-squared-error SGD step on paired feature tensors of equal shape.
    /// Gradients are averaged over all positions for stable updates with variable sequence lengths.
    @discardableResult
    public mutating func trainStep(input: RVCTensor, target: RVCTensor, learningRate: Float) throws -> Float {
        guard input.shape == target.shape, input.shape.last == featureDimension,
              learningRate.isFinite, learningRate > 0,
              input.values.allSatisfy({ $0.isFinite }),
              target.values.allSatisfy({ $0.isFinite }) else {
            throw RVCError.invalidConfiguration("Feature pair shape or learning rate is invalid.")
        }

        var scaleGradient = Array(repeating: Float.zero, count: featureDimension)
        var biasGradient = Array(repeating: Float.zero, count: featureDimension)
        var loss: Float = 0
        let count = Float(input.values.count)

        for index in input.values.indices {
            let channel = index % featureDimension
            let source = input.values[index]
            let error = source * scale[channel] + bias[channel] - target.values[index]
            loss += error * error
            scaleGradient[channel] += 2 * error * source / count
            biasGradient[channel] += 2 * error / count
        }

        for channel in 0..<featureDimension {
            scale[channel] -= learningRate * scaleGradient[channel]
            bias[channel] -= learningRate * biasGradient[channel]
        }
        return loss / count
    }

    public func save(to url: URL) throws {
        guard url.isFileURL else { throw RVCError.invalidConfiguration("Adapter checkpoint URL must be local.") }
        let data = try JSONEncoder().encode(self)
        try data.write(to: url, options: .atomic)
    }

    public static func load(from url: URL) throws -> RVCSpeakerFeatureAdapter {
        guard url.isFileURL else { throw RVCError.invalidConfiguration("Adapter checkpoint URL must be local.") }
        let adapter = try JSONDecoder().decode(RVCSpeakerFeatureAdapter.self, from: Data(contentsOf: url))
        guard !adapter.scale.isEmpty, adapter.scale.count == adapter.bias.count,
              adapter.scale.allSatisfy({ $0.isFinite }), adapter.bias.allSatisfy({ $0.isFinite }) else {
            throw RVCError.unsupportedModel("Speaker adapter checkpoint is malformed.")
        }
        return adapter
    }
}
