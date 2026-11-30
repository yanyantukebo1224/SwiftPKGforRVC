import Foundation

/// RVC v2 pitch values in the exact 1...255 mel-bin representation expected by the generator.
public struct RVCV2PitchTrack: Sendable, Equatable {
    public let coarse: [Int64]
    public let continuous: [Float]

    public init(frequencies: [Float], semitoneShift: Int = 0) throws {
        guard !frequencies.isEmpty, frequencies.allSatisfy({ $0.isFinite && $0 >= 0 }) else {
            throw RVCError.invalidAudioBuffer
        }

        var f0 = frequencies
        let voiced = f0.indices.filter { f0[$0] > 0 }
        if let first = voiced.first, let last = voiced.last {
            for index in 0..<first { f0[index] = f0[first] }
            if last + 1 < f0.count {
                for index in (last + 1)..<f0.count { f0[index] = f0[last] }
            }
            if voiced.count > 1 {
                for pair in 0..<(voiced.count - 1) {
                    let left = voiced[pair]
                    let right = voiced[pair + 1]
                    guard right - left > 1 else { continue }
                    let a = f0[left]
                    let b = f0[right]
                    for index in (left + 1)..<right {
                        let fraction = Float(index - left) / Float(right - left)
                        f0[index] = a + (b - a) * fraction
                    }
                }
            }
        }

        let multiplier = pow(2, Float(semitoneShift) / 12)
        f0 = f0.map { $0 > 0 ? $0 * multiplier : 0 }

        let melMinimum = 1127 * log(1 + 50 / 700)
        let melMaximum = 1127 * log(1 + 1100 / 700)
        let coarse = f0.map { frequency -> Int64 in
            guard frequency > 0 else { return 1 }
            let mel = 1127 * log(1 + frequency / 700)
            let scaled = (mel - melMinimum) * 254 / (melMaximum - melMinimum) + 1
            return Int64(max(1, min(255, Int(scaled.rounded()))))
        }

        self.coarse = coarse
        self.continuous = f0
    }
}

/// Converts the 16 kHz, 50-frame/s HuBERT representation to RVC's 100-frame/s phone tensor.
public enum RVCV2FeatureAlignment {
    public static func upsampleHuBERT2x(_ features: RVCTensor) throws -> RVCTensor {
        guard features.shape.count == 3, features.shape[0] == 1,
              features.shape[2] == 768, features.shape[1] > 0 else {
            throw RVCError.invalidConfiguration("HuBERT v2 output must have shape [1, frames, 768].")
        }
        let inputFrames = features.shape[1]
        let dimensions = features.shape[2]
        let outputFrames = inputFrames * 2
        var output = Array(repeating: Float.zero, count: outputFrames * dimensions)

        for frame in 0..<outputFrames {
            let position = max(0, (Double(frame) + 0.5) / 2.0 - 0.5)
            let left = min(Int(position), inputFrames - 1)
            let right = min(left + 1, inputFrames - 1)
            let fraction = Float(position - Double(left))
            for channel in 0..<dimensions {
                let a = features.values[left * dimensions + channel]
                let b = features.values[right * dimensions + channel]
                output[frame * dimensions + channel] = a + (b - a) * fraction
            }
        }
        return try RVCTensor(shape: [1, outputFrames, dimensions], values: output)
    }
}

#if canImport(onnxruntime_objc)
import onnxruntime_objc

/// Runs the exported RVC v2 generator ONNX graph with the speaker vector learned on-device.
public actor RVCV2ONNXInferenceSession {
    private let environment: ORTEnv
    private let session: ORTSession
    public let sampleRate: Int
    public let hopLength: Int
    public let latentChannels: Int
    public let speakerEmbeddingDimension: Int

    public init(
        modelURL: URL,
        sampleRate: Int,
        hopLength: Int,
        latentChannels: Int = 192,
        speakerEmbeddingDimension: Int = 256,
        useCoreML: Bool = true,
        intraOpThreads: Int32 = 2
    ) throws {
        guard modelURL.isFileURL, sampleRate > 0, hopLength > 0,
              latentChannels > 0, speakerEmbeddingDimension > 0 else {
            throw RVCError.invalidConfiguration("Invalid RVC v2 inference model configuration.")
        }
        self.environment = try ORTEnv(loggingLevel: .warning)
        let options = try ORTSessionOptions()
        try options.setIntraOpNumThreads(intraOpThreads)
        if useCoreML {
            try options.appendCoreMLExecutionProvider(
                withOptionsV2: ["MLComputeUnits": "CPUAndNeuralEngine"]
            )
        }
        self.session = try ORTSession(
            env: environment,
            modelPath: modelURL.path,
            sessionOptions: options
        )
        self.sampleRate = sampleRate
        self.hopLength = hopLength
        self.latentChannels = latentChannels
        self.speakerEmbeddingDimension = speakerEmbeddingDimension

        let inputs = Set(try session.inputNames())
        let required = Set(["phone", "phone_lengths", "pitch", "pitchf", "speaker_embedding", "latent_noise"])
        guard required.isSubset(of: inputs) else {
            throw RVCError.unsupportedModel("RVC v2 generator ONNX inputs do not match the RVCKit contract.")
        }
        guard Set(try session.outputNames()).contains("waveform") else {
            throw RVCError.unsupportedModel("RVC v2 generator ONNX output 'waveform' is missing.")
        }
    }

    public func convert(
        content: RVCTensor,
        pitch: RVCV2PitchTrack,
        speakerEmbedding: [Float],
        randomSeed: UInt64? = nil
    ) throws -> RVCAudioChunk {
        guard content.shape.count == 3, content.shape[0] == 1,
              content.shape[2] == 768 else {
            throw RVCError.invalidConfiguration("RVC v2 phone tensor must have shape [1, frames, 768].")
        }
        let frames = content.shape[1]
        guard pitch.coarse.count == frames, pitch.continuous.count == frames,
              speakerEmbedding.count == speakerEmbeddingDimension,
              speakerEmbedding.allSatisfy(\.isFinite) else {
            throw RVCError.invalidConfiguration("RVC v2 pitch or speaker embedding dimensions do not match the model.")
        }

        let noise = Self.normalNoise(count: latentChannels * frames, seed: randomSeed)
        let inputs: [String: ORTValue] = [
            "phone": try Self.floatValue(content.values, shape: [1, frames, 768]),
            "phone_lengths": try Self.int64Value([Int64(frames)], shape: [1]),
            "pitch": try Self.int64Value(pitch.coarse, shape: [1, frames]),
            "pitchf": try Self.floatValue(pitch.continuous, shape: [1, frames]),
            "speaker_embedding": try Self.floatValue(speakerEmbedding, shape: [1, speakerEmbeddingDimension]),
            "latent_noise": try Self.floatValue(noise, shape: [1, latentChannels, frames])
        ]
        let result = try session.run(
            withInputs: inputs,
            outputNames: ["waveform"],
            runOptions: nil
        )
        guard let waveform = result["waveform"] else {
            throw RVCError.inferenceFailed("RVC v2 generator did not return waveform.")
        }
        let tensor = try waveform.tensorData()
        guard tensor.length >= MemoryLayout<Float>.size,
              tensor.length.isMultiple(of: MemoryLayout<Float>.size) else {
            throw RVCError.inferenceFailed("RVC v2 waveform output is empty or malformed.")
        }
        let pointer = tensor.bytes.assumingMemoryBound(to: Float.self)
        let samples = Array(UnsafeBufferPointer(
            start: pointer,
            count: tensor.length / MemoryLayout<Float>.size
        ))
        return try RVCAudioChunk(samples: samples, sampleRate: sampleRate)
    }

    private static func floatValue(_ values: [Float], shape: [Int]) throws -> ORTValue {
        let data = values.withUnsafeBufferPointer {
            NSMutableData(bytes: $0.baseAddress!, length: $0.count * MemoryLayout<Float>.stride)
        }
        return try ORTValue(
            tensorData: data,
            elementType: .float,
            shape: shape.map(NSNumber.init(value:))
        )
    }

    private static func int64Value(_ values: [Int64], shape: [Int]) throws -> ORTValue {
        let data = values.withUnsafeBufferPointer {
            NSMutableData(bytes: $0.baseAddress!, length: $0.count * MemoryLayout<Int64>.stride)
        }
        return try ORTValue(
            tensorData: data,
            elementType: .int64,
            shape: shape.map(NSNumber.init(value:))
        )
    }

    private static func normalNoise(count: Int, seed: UInt64?) -> [Float] {
        var generator = seed.map(RVCV2SeededGenerator.init(seed:)) ?? RVCV2SeededGenerator(seed: UInt64.random(in: .min ... .max))
        var values: [Float] = []
        values.reserveCapacity(count)
        while values.count < count {
            let u1 = max(Float.random(in: 0..<1, using: &generator), 1e-7)
            let u2 = Float.random(in: 0..<1, using: &generator)
            let radius = sqrt(-2 * log(u1))
            values.append(radius * cos(2 * .pi * u2))
            if values.count < count { values.append(radius * sin(2 * .pi * u2)) }
        }
        return values
    }
}

private struct RVCV2SeededGenerator: RandomNumberGenerator {
    private var state: UInt64
    init(seed: UInt64) { self.state = seed == 0 ? 0x9E3779B97F4A7C15 : seed }
    mutating func next() -> UInt64 {
        state &+= 0x9E3779B97F4A7C15
        var value = state
        value = (value ^ (value >> 30)) &* 0xBF58476D1CE4E5B9
        value = (value ^ (value >> 27)) &* 0x94D049BB133111EB
        return value ^ (value >> 31)
    }
}

/// Loads and executes the official RVC HuBERT/ContentVec encoder exported to ONNX.
public actor RVCV2HubertONNXEncoder: RVCContentEncoding {
    private let environment: ORTEnv
    private let session: ORTSession

    public init(modelURL: URL, useCoreML: Bool = true, intraOpThreads: Int32 = 2) throws {
        guard modelURL.isFileURL else {
            throw RVCError.invalidConfiguration("HuBERT model URL must be local.")
        }
        self.environment = try ORTEnv(loggingLevel: .warning)
        let options = try ORTSessionOptions()
        try options.setIntraOpNumThreads(intraOpThreads)
        if useCoreML {
            try options.appendCoreMLExecutionProvider(
                withOptionsV2: ["MLComputeUnits": "CPUAndNeuralEngine"]
            )
        }
        self.session = try ORTSession(env: environment, modelPath: modelURL.path, sessionOptions: options)
        guard Set(try session.inputNames()).contains("input_values"),
              Set(try session.outputNames()).contains("last_hidden_state") else {
            throw RVCError.unsupportedModel("HuBERT ONNX input/output names do not match the RVCKit contract.")
        }
    }

    public func encodeContent(_ audio: RVCAudioChunk) async throws -> RVCTensor {
        let mono16k = try RVCSignalProcessor.resample(audio.samples, from: audio.sampleRate, to: 16_000)
        let data = mono16k.withUnsafeBufferPointer {
            NSMutableData(bytes: $0.baseAddress!, length: $0.count * MemoryLayout<Float>.stride)
        }
        let input = try ORTValue(tensorData: data, elementType: .float, shape: [1, mono16k.count])
        let output = try session.run(
            withInputs: ["input_values": input],
            outputNames: ["last_hidden_state"],
            runOptions: nil
        )
        guard let hidden = output["last_hidden_state"] else {
            throw RVCError.inferenceFailed("HuBERT did not return last_hidden_state.")
        }
        let shape = try hidden.tensorTypeAndShapeInfo().shape.map(\.intValue)
        guard shape.count == 3, shape[0] == 1, shape[2] == 768 else {
            throw RVCError.inferenceFailed("HuBERT returned an unexpected tensor shape.")
        }
        let tensorData = try hidden.tensorData()
        let values = Array(UnsafeBufferPointer(
            start: tensorData.bytes.assumingMemoryBound(to: Float.self),
            count: tensorData.length / MemoryLayout<Float>.stride
        ))
        let base = try RVCTensor(shape: shape, values: values)
        return try RVCV2FeatureAlignment.upsampleHuBERT2x(base)
    }
}

/// Complete offline RVC v2 conversion path. The pitch estimator can be replaced by RMVPE.
public struct RVCV2ConversionPipeline: Sendable {
    public let contentEncoder: any RVCContentEncoding
    public let pitchEstimator: any RVCF0Estimating
    public let generator: RVCV2ONNXInferenceSession
    public let speakerEmbedding: [Float]

    public init(
        contentEncoder: any RVCContentEncoding,
        pitchEstimator: any RVCF0Estimating,
        generator: RVCV2ONNXInferenceSession,
        speakerEmbedding: [Float]
    ) {
        self.contentEncoder = contentEncoder
        self.pitchEstimator = pitchEstimator
        self.generator = generator
        self.speakerEmbedding = speakerEmbedding
    }

    public func convert(
        _ audio: RVCAudioChunk,
        semitoneShift: Int = 0,
        randomSeed: UInt64? = nil
    ) async throws -> RVCAudioChunk {
        let source16k = try RVCSignalProcessor.resample(audio.samples, from: audio.sampleRate, to: 16_000)
        let content = try await contentEncoder.encodeContent(
            RVCAudioChunk(samples: source16k, sampleRate: 16_000)
        )
        guard content.shape.count == 3, content.shape[0] == 1 else {
            throw RVCError.inferenceFailed("HuBERT content features have invalid dimensions.")
        }

        let pitchFrames = try RVCSignalProcessor.frames(source16k, frameLength: 640, hopLength: 160)
        var frequencies = try pitchFrames.map {
            try pitchEstimator.estimate($0, sampleRate: 16_000) ?? 0
        }
        let frameCount = content.shape[1]
        if frequencies.count > frameCount {
            frequencies = Array(frequencies.prefix(frameCount))
        } else if frequencies.count < frameCount {
            frequencies.append(contentsOf: repeatElement(0, count: frameCount - frequencies.count))
        }
        let pitch = try RVCV2PitchTrack(frequencies: frequencies, semitoneShift: semitoneShift)
        return try await generator.convert(
            content: content,
            pitch: pitch,
            speakerEmbedding: speakerEmbedding,
            randomSeed: randomSeed
        )
    }
}
#else
/// Build without the ONNX Runtime Objective-C binary and the runtime-backed APIs are unavailable.
public enum RVCV2InferenceRuntimeAvailability {
    public static let isAvailable = false
}
#endif
