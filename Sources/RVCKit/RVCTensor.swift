import Foundation

/// A minimal dense Float32 tensor used at the boundary of the RVC runtime.
/// The ONNX adapter will map this value to and from ORTValue.
public struct RVCTensor: Sendable, Equatable {
    public let shape: [Int]
    public let values: [Float]

    public init(shape: [Int], values: [Float]) throws {
        guard !shape.isEmpty, shape.allSatisfy({ $0 > 0 }) else {
            throw RVCError.invalidConfiguration("Tensor dimensions must all be positive.")
        }

        let elementCount = shape.reduce(1) { partial, dimension in
            let (result, overflow) = partial.multipliedReportingOverflow(by: dimension)
            return overflow ? -1 : result
        }

        guard elementCount >= 0, elementCount == values.count else {
            throw RVCError.invalidConfiguration(
                "Tensor shape does not match the number of values."
            )
        }

        self.shape = shape
        self.values = values
    }
}
