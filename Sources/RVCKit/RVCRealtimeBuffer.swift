import Foundation

/// A bounded, lock-protected FIFO for moving audio between an input callback and a worker.
/// Keep callback work short: append only; perform model inference on a separate task.
public final class RVCRealtimeBuffer: @unchecked Sendable {
    private let lock = NSLock()
    private let capacity: Int
    private var storage: [Float] = []
    private var readOffset = 0

    public init(capacity: Int) throws {
        guard capacity > 0 else {
            throw RVCError.invalidConfiguration("Realtime buffer capacity must be positive.")
        }
        self.capacity = capacity
        storage.reserveCapacity(capacity)
    }

    public var availableSamples: Int {
        lock.lock()
        defer { lock.unlock() }
        return storage.count - readOffset
    }

    /// Appends samples. Oldest unread samples are discarded on overflow to keep latency bounded.
    public func append(_ samples: [Float]) throws {
        guard samples.allSatisfy({ $0.isFinite }) else { throw RVCError.invalidAudioBuffer }
        lock.lock()
        defer { lock.unlock() }
        compactIfNeeded()
        storage.append(contentsOf: samples)
        let overflow = max(0, storage.count - capacity)
        if overflow > 0 { readOffset = min(storage.count, readOffset + overflow) }
        compactIfNeeded(force: true)
    }

    public func read(maximumCount: Int) throws -> [Float] {
        guard maximumCount > 0 else {
            throw RVCError.invalidConfiguration("Read size must be positive.")
        }
        lock.lock()
        defer { lock.unlock() }
        let count = min(maximumCount, storage.count - readOffset)
        guard count > 0 else { return [] }
        let result = Array(storage[readOffset..<(readOffset + count)])
        readOffset += count
        compactIfNeeded()
        return result
    }

    public func clear() {
        lock.lock()
        defer { lock.unlock() }
        storage.removeAll(keepingCapacity: true)
        readOffset = 0
    }

    private func compactIfNeeded(force: Bool = false) {
        if readOffset > 0 && (force || readOffset > capacity / 2) {
            storage.removeFirst(readOffset)
            readOffset = 0
        }
    }
}
