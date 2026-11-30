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

        var elementCount = 1
        for dimension in shape {
            let (nextCount, overflow) = elementCount.multipliedReportingOverflow(by: dimension)
            guard !overflow else {
                throw RVCError.invalidConfiguration("Tensor element count overflowed.")
            }
            elementCount = nextCount
        }

        guard elementCount == values.count else {
            throw RVCError.invalidConfiguration(
                "Tensor shape does not match the number of values."
            )
        }

        self.shape = shape
        self.values = values
    }
}
