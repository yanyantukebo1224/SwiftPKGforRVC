import Foundation

/// Compact exact-search retrieval index for RVC's optional feature blending.
/// Vectors are stored as Float16 and the file is memory-mapped at inference time.
public struct RVCV2RetrievalIndex: Sendable {
    private static let magic = Array("RVC2IDX1".utf8)
    private let mapped: Data
    public let vectorCount: Int
    public let dimension: Int

    public init(url: URL) throws {
        guard url.isFileURL else {
            throw RVCError.invalidConfiguration("Retrieval index URL must be local.")
        }
        let data = try Data(contentsOf: url, options: [.mappedIfSafe])
        guard data.count >= 16,
              Array(data.prefix(8)) == Self.magic else {
            throw RVCError.unsupportedModel("Retrieval index header is invalid.")
        }
        let count = Self.readUInt32(data, offset: 8)
        let dimensions = Self.readUInt32(data, offset: 12)
        guard count > 0, dimensions == 768 else {
            throw RVCError.unsupportedModel("RVC v2 retrieval index must contain 768-D vectors.")
        }
        let expected = 16 + Int(count) * Int(dimensions) * MemoryLayout<UInt16>.stride
        guard data.count == expected else {
            throw RVCError.unsupportedModel("Retrieval index file size does not match its header.")
        }
        self.mapped = data
        self.vectorCount = Int(count)
        self.dimension = Int(dimensions)
    }

    /// Applies RVC's nearest-neighbor feature replacement and index-rate blend.
    public func blend(
        _ content: RVCTensor,
        indexRate: Float,
        neighborCount: Int = 8
    ) throws -> RVCTensor {
        guard content.shape.count == 3, content.shape[0] == 1,
              content.shape[2] == dimension,
              indexRate.isFinite, (0...1).contains(indexRate),
              neighborCount > 0 else {
            throw RVCError.invalidConfiguration("Invalid retrieval blend parameters or content shape.")
        }
        if indexRate == 0 { return content }
        let frames = content.shape[1]
        let k = min(neighborCount, vectorCount)
        var blended = content.values

        for frame in 0..<frames {
            let queryStart = frame * dimension
            var bestDistances = Array(repeating: Float.infinity, count: k)
            var bestIndices = Array(repeating: -1, count: k)

            for vectorIndex in 0..<vectorCount {
                let vectorStart = 16 + vectorIndex * dimension * 2
                var distance: Float = 0
                for channel in 0..<dimension {
                    let bits = Self.readUInt16(mapped, offset: vectorStart + channel * 2)
                    let candidate = Float(Float16(bitPattern: bits))
                    let delta = content.values[queryStart + channel] - candidate
                    distance += delta * delta
                }
                if distance < bestDistances[k - 1] {
                    var insertion = k - 1
                    while insertion > 0 && distance < bestDistances[insertion - 1] {
                        bestDistances[insertion] = bestDistances[insertion - 1]
                        bestIndices[insertion] = bestIndices[insertion - 1]
                        insertion -= 1
                    }
                    bestDistances[insertion] = distance
                    bestIndices[insertion] = vectorIndex
                }
            }

            var weights = bestDistances.map { 1 / max($0 * $0, 1e-12) }
            let totalWeight = weights.reduce(0, +)
            if totalWeight > 0 {
                for index in weights.indices { weights[index] /= totalWeight }
            }
            for channel in 0..<dimension {
                var retrieved: Float = 0
                for neighbor in 0..<k where bestIndices[neighbor] >= 0 {
                    let vectorStart = 16 + bestIndices[neighbor] * dimension * 2
                    let bits = Self.readUInt16(mapped, offset: vectorStart + channel * 2)
                    retrieved += Float(Float16(bitPattern: bits)) * weights[neighbor]
                }
                let original = content.values[queryStart + channel]
                blended[queryStart + channel] = original * (1 - indexRate) + retrieved * indexRate
            }
        }
        return try RVCTensor(shape: content.shape, values: blended)
    }

    private static func readUInt32(_ data: Data, offset: Int) -> Int {
        let a = UInt32(data[offset])
        let b = UInt32(data[offset + 1]) << 8
        let c = UInt32(data[offset + 2]) << 16
        let d = UInt32(data[offset + 3]) << 24
        return Int(a | b | c | d)
    }

    private static func readUInt16(_ data: Data, offset: Int) -> UInt16 {
        UInt16(data[offset]) | (UInt16(data[offset + 1]) << 8)
    }
}

/// Creates a compact FP16 retrieval index from the already prepared on-device dataset.
/// A deterministic reservoir keeps the file and search cost bounded.
public enum RVCV2RetrievalIndexBuilder {
    public static func build(
        from dataset: RVCV2TrainingDataset,
        to destination: URL,
        maximumVectors: Int = 8_192,
        seed: UInt64 = 0x52435632494E4458
    ) throws -> Int {
        guard destination.isFileURL, maximumVectors > 0 else {
            throw RVCError.invalidConfiguration("Invalid retrieval index output or vector limit.")
        }
        var rng = RVCV2ReservoirGenerator(seed: seed)
        var reservoir: [[Float16]] = []
        reservoir.reserveCapacity(maximumVectors)
        var seen = 0

        for recordIndex in 0..<dataset.count {
            let batch = try dataset.loadBatch(at: recordIndex)
            for frame in 0..<batch.frames {
                let start = frame * 768
                let vector = batch.phone[start..<(start + 768)].map(Float16.init)
                seen += 1
                if reservoir.count < maximumVectors {
                    reservoir.append(vector)
                } else {
                    let replacement = Int(rng.next() % UInt64(seen))
                    if replacement < maximumVectors {
                        reservoir[replacement] = vector
                    }
                }
            }
        }
        guard !reservoir.isEmpty else {
            throw RVCError.invalidConfiguration("Cannot build a retrieval index from an empty dataset.")
        }

        var data = Data(Self.magic)
        Self.appendUInt32(UInt32(reservoir.count), to: &data)
        Self.appendUInt32(768, to: &data)
        data.reserveCapacity(16 + reservoir.count * 768 * 2)
        for vector in reservoir {
            for value in vector {
                var bits = value.bitPattern.littleEndian
                withUnsafeBytes(of: &bits) { data.append(contentsOf: $0) }
            }
        }
        try FileManager.default.createDirectory(
            at: destination.deletingLastPathComponent(),
            withIntermediateDirectories: true
        )
        try data.write(to: destination, options: .atomic)
        return reservoir.count
    }

    private static let magic = Array("RVC2IDX1".utf8)

    private static func appendUInt32(_ value: UInt32, to data: inout Data) {
        var little = value.littleEndian
        withUnsafeBytes(of: &little) { data.append(contentsOf: $0) }
    }
}

private struct RVCV2ReservoirGenerator {
    private var state: UInt64
    init(seed: UInt64) { state = seed == 0 ? 0x9E3779B97F4A7C15 : seed }
    mutating func next() -> UInt64 {
        state &+= 0x9E3779B97F4A7C15
        var value = state
        value = (value ^ (value >> 30)) &* 0xBF58476D1CE4E5B9
        value = (value ^ (value >> 27)) &* 0x94D049BB133111EB
        return value ^ (value >> 31)
    }
}
