import XCTest
@testable import RVCKit

final class RVCTensorTests: XCTestCase {
    func testValidTensor() throws {
        let tensor = try RVCTensor(shape: [2, 2], values: [1, 2, 3, 4])
        XCTAssertEqual(tensor.shape, [2, 2])
        XCTAssertEqual(tensor.values.count, 4)
    }

    func testRejectsShapeMismatch() {
        XCTAssertThrowsError(
            try RVCTensor(shape: [2, 2], values: [1, 2, 3])
        )
    }

    func testRejectsNonPositiveDimension() {
        XCTAssertThrowsError(
            try RVCTensor(shape: [2, 0], values: [])
        )
    }
}
