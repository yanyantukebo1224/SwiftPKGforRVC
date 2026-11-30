import Foundation

private struct RVCV2DatasetRecord: Codable, Sendable {
    let offset: UInt64
    let byteCount: UInt64
}

private struct RVCV2DatasetManifest: Codable, Sendable {
    let format: String
    let version: Int
    let frames: Int
    let featureDimension: Int
    let spectrogramChannels: Int
    let latentChannels: Int
    let segmentSamples: Int
    var records: [RVCV2DatasetRecord]
}

/// Append-only, disk-backed dataset. Features and spectrograms are stored as
/// Float16, coarse F0 as UInt8, and waveform as PCM16 to cut storage use.
public final class RVCV2TrainingDatasetWriter {
    private let directory: URL
    private let dataURL: URL
    private let manifestURL: URL
    private let handle: FileHandle
    private var manifest: RVCV2DatasetManifest
    private let recordByteCount: Int

    public init(
        directory: URL,
        frames: Int,
        spectrogramChannels: Int = 1025,
        segmentSamples: Int = 12_800,
        latentChannels: Int = 192
    ) throws {
        guard directory.isFileURL, frames > 0, spectrogramChannels > 0,
              segmentSamples > 0, latentChannels > 0 else {
            throw RVCError.invalidConfiguration("Invalid RVC v2 dataset dimensions or directory.")
        }
        self.directory = directory
        self.dataURL = directory.appendingPathComponent("samples.bin")
        self.manifestURL = directory.appendingPathComponent("manifest.json")
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        if FileManager.default.fileExists(atPath: dataURL.path) {
            try FileManager.default.removeItem(at: dataURL)
        }
        if FileManager.default.fileExists(atPath: manifestURL.path) {
            try FileManager.default.removeItem(at: manifestURL)
        }
        FileManager.default.createFile(atPath: dataURL.path, contents: nil)
        self.handle = try FileHandle(forWritingTo: dataURL)
        self.manifest = RVCV2DatasetManifest(
            format: "SwiftPKGforRVC.RVCV2Dataset",
            version: 1,
            frames: frames,
            featureDimension: 768,
            spectrogramChannels: spectrogramChannels,
            latentChannels: latentChannels,
            segmentSamples: segmentSamples,
            records: []
        )
        self.recordByteCount =
            frames * 768 * 2 +
            frames +
            frames * 2 +
            frames * spectrogramChannels * 2 +
            segmentSamples * 2
    }

    public var count: Int { manifest.records.count }

    @discardableResult
    public func append(_ batch: RVCV2TrainingBatch) throws -> Int {
        guard batch.frames == manifest.frames,
              batch.featureDimension == manifest.featureDimension,
              batch.spectrogramChannels == manifest.spectrogramChannels,
              batch.latentChannels == manifest.latentChannels,
              batch.segmentSamples == manifest.segmentSamples else {
            throw RVCError.invalidConfiguration("Training sample dimensions do not match this dataset.")
        }

        var record = Data()
        record.reserveCapacity(recordByteCount)
        record.append(try Self.float16Data(batch.phone))
        record.append(contentsOf: batch.pitch.map { UInt8(clamping: $0) })
        record.append(try Self.float16Data(batch.pitchF))
        record.append(try Self.float16Data(batch.spectrogram))
        record.append(Self.pcm16Data(batch.waveform))
        guard record.count == recordByteCount else {
            throw RVCError.invalidAudioBuffer
        }

        let offset = try handle.offset()
        try handle.write(contentsOf: record)
        manifest.records.append(RVCV2DatasetRecord(
            offset: offset,
            byteCount: UInt64(record.count)
        ))
        return manifest.records.count - 1
    }

    public func finish() throws {
        try handle.synchronize()
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.prettyPrinted, .sortedKeys]
        try encoder.encode(manifest).write(to: manifestURL, options: .atomic)
    }

    private static func float16Data(_ values: [Float]) throws -> Data {
        let converted = values.map(Float16.init)
        guard converted.allSatisfy(\.isFinite) else {
            throw RVCError.invalidConfiguration("A feature value cannot be represented as Float16.")
        }
        return converted.withUnsafeBufferPointer { Data(buffer: $0) }
    }

    private static func pcm16Data(_ values: [Float]) -> Data {
        var data = Data()
        data.reserveCapacity(values.count * MemoryLayout<Int16>.stride)
        for value in values {
            let clamped = max(-1, min(1, value))
            var sample = Int16((clamped * 32767).rounded()).littleEndian
            withUnsafeBytes(of: &sample) { data.append(contentsOf: $0) }
        }
        return data
    }
}

/// Memory-mapped reader. Only the selected window is expanded back to Float32.
public struct RVCV2TrainingDataset: Sendable {
    private let mappedData: Data
    private let manifest: RVCV2DatasetManifest
    private let recordByteCount: Int

    public init(directory: URL) throws {
        let manifestURL = directory.appendingPathComponent("manifest.json")
        let dataURL = directory.appendingPathComponent("samples.bin")
        let decoded = try JSONDecoder().decode(
            RVCV2DatasetManifest.self,
            from: Data(contentsOf: manifestURL)
        )
        guard decoded.format == "SwiftPKGforRVC.RVCV2Dataset",
              decoded.version == 1,
              decoded.frames > 0,
              decoded.featureDimension == 768 else {
            throw RVCError.unsupportedModel("Unsupported or malformed RVC v2 dataset manifest.")
        }
        let mapped = try Data(contentsOf: dataURL, options: [.mappedIfSafe])
        let recordSize =
            decoded.frames * decoded.featureDimension * 2 +
            decoded.frames +
            decoded.frames * 2 +
            decoded.frames * decoded.spectrogramChannels * 2 +
            decoded.segmentSamples * 2
        for record in decoded.records {
            guard record.byteCount == recordSize,
                  record.offset <= UInt64(mapped.count),
                  record.byteCount <= UInt64(mapped.count) - record.offset else {
                throw RVCError.unsupportedModel("RVC v2 dataset record points outside samples.bin.")
            }
        }
        self.mappedData = mapped
        self.manifest = decoded
        self.recordByteCount = recordSize
    }

    public var count: Int { manifest.records.count }

    public func loadBatch(at index: Int) throws -> RVCV2TrainingBatch {
        guard manifest.records.indices.contains(index) else {
            throw RVCError.invalidConfiguration("Training sample index is out of range.")
        }
        let record = manifest.records[index]
        let start = Int(record.offset)
        let raw = mappedData.subdata(in: start..<(start + recordByteCount))
        var cursor = 0
        let phone = Self.readFloat16(raw, cursor: &cursor, count: manifest.frames * 768)
        let pitch = raw[cursor..<(cursor + manifest.frames)].map { Int64($0) }
        cursor += manifest.frames
        let pitchF = Self.readFloat16(raw, cursor: &cursor, count: manifest.frames)
        let specCount = manifest.frames * manifest.spectrogramChannels
        let spectrogram = Self.readFloat16(raw, cursor: &cursor, count: specCount)
        let waveform = Self.readPCM16(raw, cursor: &cursor, count: manifest.segmentSamples)
        let noise = RVCV2TrainingBatch.makeNoise(
            frames: manifest.frames,
            channels: manifest.latentChannels
        )
        return try RVCV2TrainingBatch(
            phone: phone,
            pitch: pitch,
            pitchF: pitchF,
            spectrogram: spectrogram,
            waveform: waveform,
            latentNoise: noise,
            frames: manifest.frames,
            featureDimension: manifest.featureDimension,
            spectrogramChannels: manifest.spectrogramChannels,
            latentChannels: manifest.latentChannels,
            segmentSamples: manifest.segmentSamples
        )
    }

    private static func readFloat16(_ data: Data, cursor: inout Int, count: Int) -> [Float] {
        let result = data.withUnsafeBytes { raw -> [Float] in
            (0..<count).map { index in
                let bits = UInt16(littleEndian: raw.loadUnaligned(
                    fromByteOffset: cursor + index * 2,
                    as: UInt16.self
                ))
                return Float(Float16(bitPattern: bits))
            }
        }
        cursor += count * 2
        return result
    }

    private static func readPCM16(_ data: Data, cursor: inout Int, count: Int) -> [Float] {
        let result = data.withUnsafeBytes { raw -> [Float] in
            (0..<count).map { index in
                let bits = UInt16(littleEndian: raw.loadUnaligned(
                    fromByteOffset: cursor + index * 2,
                    as: UInt16.self
                ))
                return Float(Int16(bitPattern: bits)) / 32768
            }
        }
        cursor += count * 2
        return result
    }
}
