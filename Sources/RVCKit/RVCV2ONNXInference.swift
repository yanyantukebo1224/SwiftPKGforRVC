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

        let melMinimum = Float(1127) * log(Float(1) + Float(50) / Float(700))
        let melMaximum = Float(1127) * log(Float(1) + Float(1100) / Float(700))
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

        // The upstream RVC pipeline calls torch.nn.functional.interpolate
        // without a mode argument; PyTorch therefore uses nearest-neighbor.
        // Every 50 Hz HuBERT frame is repeated twice for the 100 Hz generator.
        for frame in 0..<outputFrames {
            let sourceFrame = frame / 2
            let sourceStart = sourceFrame * dimensions
            let destinationStart = frame * dimensions
            output.replaceSubrange(
                destinationStart..<(destinationStart + dimensions),
                with: features.values[sourceStart..<(sourceStart + dimensions)]
            )
        }
        return try RVCTensor(shape: [1, outputFrames, dimensions], values: output)
    }

    /// Aligns an RMVPE track to the 100 Hz HuBERT-derived generator timeline.
    /// Length differences are normally caused by STFT/encoder boundary rounding.
    /// Truncation removes excess tail frames; extension repeats the final estimate
    /// instead of inserting artificial unvoiced frames into a voiced tail.
    public static func alignPitchTrack(_ frequencies: [Float], to frameCount: Int) throws -> [Float] {
        guard frameCount > 0, !frequencies.isEmpty,
              frequencies.allSatisfy({ $0.isFinite && $0 >= 0 }) else {
            throw RVCError.invalidAudioBuffer
        }
        if frequencies.count >= frameCount {
            return Array(frequencies.prefix(frameCount))
        }
        return frequencies + Array(
            repeating: frequencies[frequencies.count - 1],
            count: frameCount - frequencies.count
        )
    }
}

/// Whole-track F0 estimator used by the RVC v2 conversion and training paths.
public protocol RVCV2PitchTrackEstimating: Sendable {
    func estimateTrack(samples: [Float], sampleRate: Int) async throws -> [Float]
}

/// Portable YIN fallback. RMVPE should be used for model-matched conversion.
public struct RVCV2YINPitchTrackEstimator: RVCV2PitchTrackEstimating {
    private let estimator: any RVCF0Estimating
    public init(estimator: any RVCF0Estimating = RVCYINF0Estimator()) {
        self.estimator = estimator
    }
    public func estimateTrack(samples: [Float], sampleRate: Int) async throws -> [Float] {
        let frames = try RVCSignalProcessor.frames(samples, frameLength: 640, hopLength: 160)
        return try frames.map { try estimator.estimate($0, sampleRate: sampleRate) ?? 0 }
    }
}

#if canImport(onnxruntime_training_objc) || canImport(onnxruntime_objc) || canImport(OnnxRuntimeBindings)
#if canImport(onnxruntime_training_objc)
import onnxruntime_training_objc
#elseif canImport(onnxruntime_objc)
import onnxruntime_objc
#else
import OnnxRuntimeBindings
#endif

public enum RVCV2InferenceRuntimeAvailability {
    public static let isAvailable = true
}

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
            try? options.appendExecutionProvider(
                "CoreML",
                providerOptions: ["MLComputeUnits": "CPUAndNeuralEngine"]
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
        let waveformShape = try waveform.tensorTypeAndShapeInfo().shape.map(\.intValue)
        guard waveformShape.count == 3,
              waveformShape[0] == 1,
              waveformShape[1] == 1,
              waveformShape[2] > 0 else {
            throw RVCError.inferenceFailed("RVC v2 waveform output must have shape [1, 1, samples].")
        }
        let tensor = try waveform.tensorData()
        let expectedBytes = waveformShape.reduce(1, *) * MemoryLayout<Float>.stride
        guard tensor.length == expectedBytes else {
            throw RVCError.inferenceFailed("RVC v2 waveform tensor byte count does not match its shape.")
        }
        let pointer = tensor.bytes.assumingMemoryBound(to: Float.self)
        let samples = Array(UnsafeBufferPointer(
            start: pointer,
            count: waveformShape[2]
        ))
        guard samples.allSatisfy(\.isFinite) else {
            throw RVCError.inferenceFailed("RVC v2 waveform contains non-finite samples.")
        }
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

    public init(modelURL: URL, useCoreML: Bool = false, intraOpThreads: Int32 = 2) throws {
        guard modelURL.isFileURL else {
            throw RVCError.invalidConfiguration("HuBERT model URL must be local.")
        }
        self.environment = try ORTEnv(loggingLevel: .warning)
        let options = try ORTSessionOptions()
        try options.setIntraOpNumThreads(intraOpThreads)
        if useCoreML {
            try? options.appendExecutionProvider(
                "CoreML",
                providerOptions: ["MLComputeUnits": "CPUAndNeuralEngine"]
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

/// Executes the exported RMVPE mel frontend and salience network, then applies
/// the upstream 9-bin local-average cents decoder.
public actor RVCV2RMVPEONNXPitchEstimator: RVCV2PitchTrackEstimating {
    private let environment: ORTEnv
    private let melSession: ORTSession
    private let networkSession: ORTSession
    private let voicingThreshold: Float

    public init(
        melModelURL: URL,
        networkModelURL: URL,
        voicingThreshold: Float = 0.03,
        useCoreML: Bool = false,
        intraOpThreads: Int32 = 2
    ) throws {
        guard melModelURL.isFileURL, networkModelURL.isFileURL,
              voicingThreshold > 0, voicingThreshold < 1 else {
            throw RVCError.invalidConfiguration("Invalid RMVPE model configuration.")
        }
        self.environment = try ORTEnv(loggingLevel: .warning)
        let melOptions = try ORTSessionOptions()
        try melOptions.setIntraOpNumThreads(intraOpThreads)
        if useCoreML {
            try? melOptions.appendExecutionProvider(
                "CoreML",
                providerOptions: ["MLComputeUnits": "CPUAndNeuralEngine"]
            )
        }
        let networkOptions = try ORTSessionOptions()
        try networkOptions.setIntraOpNumThreads(intraOpThreads)
        if useCoreML {
            try? networkOptions.appendExecutionProvider(
                "CoreML",
                providerOptions: ["MLComputeUnits": "CPUAndNeuralEngine"]
            )
        }
        self.melSession = try ORTSession(env: environment, modelPath: melModelURL.path, sessionOptions: melOptions)
        self.networkSession = try ORTSession(env: environment, modelPath: networkModelURL.path, sessionOptions: networkOptions)
        self.voicingThreshold = voicingThreshold
        guard Set(try melSession.inputNames()).contains("audio"),
              Set(try melSession.outputNames()).contains("mel"),
              Set(try networkSession.inputNames()).contains("mel"),
              Set(try networkSession.outputNames()).contains("salience") else {
            throw RVCError.unsupportedModel("RMVPE ONNX tensor names do not match the RVCKit contract.")
        }
    }

    public func estimateTrack(samples: [Float], sampleRate: Int) async throws -> [Float] {
        let audio16k = try RVCSignalProcessor.resample(samples, from: sampleRate, to: 16_000)
        let audioData = Self.floatData(audio16k)
        let audioValue = try ORTValue(tensorData: audioData, elementType: .float, shape: [1, audio16k.count])
        let melOutputs = try melSession.run(
            withInputs: ["audio": audioValue],
            outputNames: ["mel"],
            runOptions: nil
        )
        guard let melValue = melOutputs["mel"] else {
            throw RVCError.inferenceFailed("RMVPE mel frontend returned no mel tensor.")
        }
        let melShape = try melValue.tensorTypeAndShapeInfo().shape.map(\.intValue)
        guard melShape.count == 3, melShape[0] == 1, melShape[1] == 128, melShape[2] > 0 else {
            throw RVCError.inferenceFailed("RMVPE mel tensor has an unexpected shape.")
        }
        let melData = try melValue.tensorData()
        let melValues = Array(UnsafeBufferPointer(
            start: melData.bytes.assumingMemoryBound(to: Float.self),
            count: melData.length / MemoryLayout<Float>.stride
        ))
        let originalFrames = melShape[2]
        let paddedFrames = ((originalFrames + 31) / 32) * 32
        var paddedMel = Array(repeating: Float.zero, count: 128 * paddedFrames)
        for channel in 0..<128 {
            let sourceStart = channel * originalFrames
            let destinationStart = channel * paddedFrames
            paddedMel.replaceSubrange(
                destinationStart..<(destinationStart + originalFrames),
                with: melValues[sourceStart..<(sourceStart + originalFrames)]
            )
        }
        let networkInput = try ORTValue(
            tensorData: Self.floatData(paddedMel),
            elementType: .float,
            shape: [1, 128, paddedFrames]
        )
        let networkOutputs = try networkSession.run(
            withInputs: ["mel": networkInput],
            outputNames: ["salience"],
            runOptions: nil
        )
        guard let salienceValue = networkOutputs["salience"] else {
            throw RVCError.inferenceFailed("RMVPE network returned no salience tensor.")
        }
        let outputShape = try salienceValue.tensorTypeAndShapeInfo().shape.map(\.intValue)
        guard outputShape.count == 3, outputShape[0] == 1,
              outputShape[1] >= originalFrames, outputShape[2] == 360 else {
            throw RVCError.inferenceFailed("RMVPE salience tensor has an unexpected shape.")
        }
        let outputData = try salienceValue.tensorData()
        let salience = Array(UnsafeBufferPointer(
            start: outputData.bytes.assumingMemoryBound(to: Float.self),
            count: outputData.length / MemoryLayout<Float>.stride
        ))
        return Self.decode(
            salience,
            frames: originalFrames,
            threshold: voicingThreshold
        )
    }

    private static func floatData(_ values: [Float]) -> NSMutableData {
        values.withUnsafeBufferPointer {
            NSMutableData(bytes: $0.baseAddress!, length: $0.count * MemoryLayout<Float>.stride)
        }
    }

    private static func decode(
        _ salience: [Float],
        frames: Int,
        threshold: Float
    ) -> [Float] {
        (0..<frames).map { frame in
            let start = frame * 360
            let row = salience[start..<(start + 360)]
            var center = 0
            var maximum: Float = -.infinity
            for (index, value) in row.enumerated() where value > maximum {
                center = index
                maximum = value
            }
            guard maximum > threshold else { return 0 }
            var weightedCents = 0.0
            var weightSum = 0.0
            for offset in -4...4 {
                let bin = center + offset
                guard (0..<360).contains(bin) else { continue }
                let weight = Double(row[row.index(row.startIndex, offsetBy: bin)])
                let cents = 20.0 * Double(bin) + 1997.3794084376191
                weightedCents += weight * cents
                weightSum += weight
            }
            guard weightSum > 0 else { return 0 }
            return Float(10 * pow(2, (weightedCents / weightSum) / 1200))
        }
    }
}

/// ONNX frontend for the exact RVC training linear spectrogram (center=false).
public actor RVCV2SpectrogramONNXEncoder {
    private let environment: ORTEnv
    private let session: ORTSession
    public let sampleRate: Int
    public let filterLength: Int
    public let hopLength: Int
    public let channelCount: Int

    public init(modelURL: URL, sampleRate: Int, filterLength: Int, hopLength: Int) throws {
        guard modelURL.isFileURL, sampleRate > 0, filterLength > 0, hopLength > 0 else {
            throw RVCError.invalidConfiguration("Invalid RVC spectrogram model configuration.")
        }
        self.environment = try ORTEnv(loggingLevel: .warning)
        let options = try ORTSessionOptions()
        try options.setIntraOpNumThreads(2)
        self.session = try ORTSession(env: environment, modelPath: modelURL.path, sessionOptions: options)
        self.sampleRate = sampleRate
        self.filterLength = filterLength
        self.hopLength = hopLength
        self.channelCount = filterLength / 2 + 1
        guard Set(try session.inputNames()).contains("waveform"),
              Set(try session.outputNames()).contains("spectrogram") else {
            throw RVCError.unsupportedModel("RVC spectrogram ONNX tensor names do not match RVCKit.")
        }
    }

    public func encode(_ audio: RVCAudioChunk) async throws -> RVCTensor {
        let samples = try RVCSignalProcessor.resample(audio.samples, from: audio.sampleRate, to: sampleRate)
        let input = try ORTValue(
            tensorData: samples.withUnsafeBufferPointer {
                NSMutableData(bytes: $0.baseAddress!, length: $0.count * MemoryLayout<Float>.stride)
            },
            elementType: .float,
            shape: [1, samples.count]
        )
        let outputs = try session.run(
            withInputs: ["waveform": input],
            outputNames: ["spectrogram"],
            runOptions: nil
        )
        guard let value = outputs["spectrogram"] else {
            throw RVCError.inferenceFailed("RVC spectrogram model returned no output.")
        }
        let shape = try value.tensorTypeAndShapeInfo().shape.map(\.intValue)
        guard shape.count == 3, shape[0] == 1, shape[1] == channelCount else {
            throw RVCError.inferenceFailed("RVC spectrogram output has an unexpected shape.")
        }
        let data = try value.tensorData()
        let values = Array(UnsafeBufferPointer(
            start: data.bytes.assumingMemoryBound(to: Float.self),
            count: data.length / MemoryLayout<Float>.stride
        ))
        return try RVCTensor(shape: shape, values: values)
    }
}

/// Builds real RVC v2 training windows from a source recording using the same
/// HuBERT, RMVPE, and linear-spectrogram models as inference.
public struct RVCV2TrainingSampleBuilder: Sendable {
    public let contentEncoder: any RVCContentEncoding
    public let pitchEstimator: any RVCV2PitchTrackEstimating
    public let spectrogramEncoder: RVCV2SpectrogramONNXEncoder
    public let sampleRate: Int
    public let hopLength: Int
    public let segmentSamples: Int
    public let latentChannels: Int
    public let contextSeconds: Double

    public init(
        contentEncoder: any RVCContentEncoding,
        pitchEstimator: any RVCV2PitchTrackEstimating,
        spectrogramEncoder: RVCV2SpectrogramONNXEncoder,
        sampleRate: Int,
        hopLength: Int,
        segmentSamples: Int,
        latentChannels: Int = 192,
        contextSeconds: Double = 0.5
    ) throws {
        guard sampleRate > 0, hopLength > 0, segmentSamples > 0,
              segmentSamples.isMultiple(of: hopLength),
              latentChannels > 0, contextSeconds >= 0.2 else {
            throw RVCError.invalidConfiguration("Invalid RVC v2 training sample dimensions.")
        }
        self.contentEncoder = contentEncoder
        self.pitchEstimator = pitchEstimator
        self.spectrogramEncoder = spectrogramEncoder
        self.sampleRate = sampleRate
        self.hopLength = hopLength
        self.segmentSamples = segmentSamples
        self.latentChannels = latentChannels
        self.contextSeconds = contextSeconds
    }

    public var framesPerSegment: Int { segmentSamples / hopLength }

    public func makeBatch(from source: RVCAudioChunk, startSample: Int) async throws -> RVCV2TrainingBatch {
        let targetAudio = try RVCSignalProcessor.resample(
            source.samples, from: source.sampleRate, to: sampleRate
        )
        return try await makeBatch(fromTargetAudio: targetAudio, startSample: startSample)
    }

    private func makeBatch(fromTargetAudio targetAudio: [Float], startSample: Int) async throws -> RVCV2TrainingBatch {
        guard startSample >= 0 else {
            throw RVCError.invalidConfiguration("Training segment offset cannot be negative.")
        }
        guard startSample < targetAudio.count else {
            throw RVCError.invalidConfiguration("Training segment offset is beyond the recording.")
        }

        let segmentEnd = min(startSample + segmentSamples, targetAudio.count)
        var segment = Array(targetAudio[startSample..<segmentEnd])
        if segment.count < segmentSamples {
            segment.append(contentsOf: repeatElement(0, count: segmentSamples - segment.count))
        }
        let segmentChunk = try RVCAudioChunk(samples: segment, sampleRate: sampleRate)

        let contextSamples = Int((contextSeconds * Double(sampleRate)).rounded())
        let contextStart = max(0, startSample - contextSamples)
        let leftPadding = max(0, contextSamples - startSample)
        let contextEnd = min(targetAudio.count, startSample + segmentSamples + contextSamples)
        var contextual = Array(repeating: Float.zero, count: leftPadding)
        contextual.append(contentsOf: targetAudio[contextStart..<contextEnd])
        let requiredContextLength = contextSamples + segmentSamples + contextSamples
        if contextual.count < requiredContextLength {
            contextual.append(contentsOf: repeatElement(0, count: requiredContextLength - contextual.count))
        }
        let context16k = try RVCSignalProcessor.resample(
            contextual, from: sampleRate, to: 16_000
        )
        let context16kChunk = try RVCAudioChunk(samples: context16k, sampleRate: 16_000)

        let phoneTensor = try await contentEncoder.encodeContent(context16kChunk)
        let f0Track = try await pitchEstimator.estimateTrack(samples: context16k, sampleRate: 16_000)
        let specTensor = try await spectrogramEncoder.encode(segmentChunk)

        let frames = framesPerSegment
        let contextFrameOffset = Int((contextSeconds * 100).rounded())
        let phone = Self.cropFeatures(phoneTensor, startFrame: contextFrameOffset, frames: frames)
        let frequencies = Self.cropTrack(f0Track, startFrame: contextFrameOffset, frames: frames)
        let pitch = try RVCV2PitchTrack(frequencies: frequencies)
        guard specTensor.shape.count == 3, specTensor.shape[0] == 1,
              specTensor.shape[1] == spectrogramEncoder.channelCount else {
            throw RVCError.inferenceFailed("RVC spectrogram frontend returned an invalid training tensor.")
        }
        let spectrogram = Self.cropChannelsFirst(
            specTensor,
            frames: frames
        )
        return try RVCV2TrainingBatch(
            phone: phone,
            pitch: pitch.coarse,
            pitchF: pitch.continuous,
            spectrogram: spectrogram,
            waveform: segment,
            latentNoise: RVCV2TrainingBatch.makeNoise(frames: frames, channels: latentChannels),
            frames: frames,
            featureDimension: 768,
            spectrogramChannels: spectrogramEncoder.channelCount,
            latentChannels: latentChannels,
            segmentSamples: segmentSamples
        )
    }

    /// Writes each segment immediately; only one training window is resident at a time.
    @discardableResult
    public func appendAllSegments(
        from source: RVCAudioChunk,
        to writer: RVCV2TrainingDatasetWriter,
        strideSamples: Int? = nil
    ) async throws -> Int {
        let targetAudio = try RVCSignalProcessor.resample(
            source.samples, from: source.sampleRate, to: sampleRate
        )
        let audioCount = targetAudio.count
        let stride = strideSamples ?? segmentSamples
        guard stride > 0 else {
            throw RVCError.invalidConfiguration("Training segment stride must be positive.")
        }
        var written = 0
        var start = 0
        while start < audioCount {
            let batch = try await makeBatch(fromTargetAudio: targetAudio, startSample: start)
            _ = try writer.append(batch)
            written += 1
            start += stride
        }
        try writer.finish()
        return written
    }

    private static func cropFeatures(_ tensor: RVCTensor, startFrame: Int, frames: Int) -> [Float] {
        let dimensions = 768
        let available = tensor.shape.count == 3 ? tensor.shape[1] : 0
        var result = Array(repeating: Float.zero, count: frames * dimensions)
        guard available > 0 else { return result }
        for frame in 0..<frames {
            let sourceFrame = min(max(0, startFrame + frame), available - 1)
            let sourceStart = sourceFrame * dimensions
            let destinationStart = frame * dimensions
            result.replaceSubrange(
                destinationStart..<(destinationStart + dimensions),
                with: tensor.values[sourceStart..<(sourceStart + dimensions)]
            )
        }
        return result
    }

    private static func cropTrack(_ values: [Float], startFrame: Int, frames: Int) -> [Float] {
        guard !values.isEmpty else { return Array(repeating: 0, count: frames) }
        return (0..<frames).map { frame in
            let index = min(max(0, startFrame + frame), values.count - 1)
            return values[index]
        }
    }

    private static func cropChannelsFirst(_ tensor: RVCTensor, frames: Int) -> [Float] {
        let channels = tensor.shape[1]
        let available = tensor.shape[2]
        var result = Array(repeating: Float.zero, count: channels * frames)
        for channel in 0..<channels {
            for frame in 0..<frames {
                if frame < available {
                    result[channel * frames + frame] = tensor.values[channel * available + frame]
                } else if available > 0 {
                    result[channel * frames + frame] = tensor.values[channel * available + available - 1]
                }
            }
        }
        return result
    }
}

private struct RVCV2BundleFeatureModels: Decodable, Sendable {
    let hubert: String
    let rmvpeMel: String
    let rmvpeNetwork: String
    let spectrogram: String

    enum CodingKeys: String, CodingKey {
        case hubert
        case rmvpeMel = "rmvpe_mel"
        case rmvpeNetwork = "rmvpe_network"
        case spectrogram
    }
}

private struct RVCV2BundleManifest: Decodable, Sendable {
    let format: String
    let formatVersion: Int
    let sampleRate: Int
    let hopLength: Int
    let featureDimension: Int
    let speakerEmbeddingDimension: Int
    let latentChannels: Int
    let spectrogramChannels: Int
    let segmentSamples: Int
    let inferenceModel: String
    let speakerEmbeddingInitial: String
    let featureModels: RVCV2BundleFeatureModels

    enum CodingKeys: String, CodingKey {
        case format
        case formatVersion = "format_version"
        case sampleRate = "sample_rate"
        case hopLength = "hop_length"
        case featureDimension = "feature_dimension"
        case speakerEmbeddingDimension = "speaker_embedding_dimension"
        case latentChannels = "latent_channels"
        case spectrogramChannels = "spectrogram_channels"
        case segmentSamples = "segment_samples"
        case inferenceModel = "inference_model"
        case speakerEmbeddingInitial = "speaker_embedding_initial"
        case featureModels = "feature_models"
    }
}

/// Validated directory containing all ONNX models and metadata for RVC v2
/// conversion and speaker-adaptation training.
public struct RVCV2ModelBundle: Sendable {
    public let directory: URL
    public let sampleRate: Int
    public let hopLength: Int
    public let featureDimension: Int
    public let speakerEmbeddingDimension: Int
    public let latentChannels: Int
    public let spectrogramChannels: Int
    public let segmentSamples: Int
    public let inferenceModelURL: URL
    public let hubertModelURL: URL
    public let rmvpeMelModelURL: URL
    public let rmvpeNetworkModelURL: URL
    public let spectrogramModelURL: URL
    public let speakerEmbeddingURL: URL
    public let retrievalIndexURL: URL?

    public init(directory: URL, preferTrainedSpeaker: Bool = true) throws {
        guard directory.isFileURL else {
            throw RVCError.invalidConfiguration("RVC v2 bundle directory must be a local file URL.")
        }
        let manifestURL = directory.appendingPathComponent("bundle.json")
        let manifest = try JSONDecoder().decode(
            RVCV2BundleManifest.self,
            from: Data(contentsOf: manifestURL)
        )
        guard manifest.format == "SwiftPKGforRVC.RVCv2SpeakerAdaptation",
              manifest.formatVersion == 1,
              manifest.sampleRate > 0,
              manifest.hopLength > 0,
              manifest.featureDimension == 768,
              manifest.speakerEmbeddingDimension > 0,
              manifest.latentChannels > 0,
              manifest.spectrogramChannels > 0,
              manifest.segmentSamples > 0,
              manifest.segmentSamples.isMultiple(of: manifest.hopLength) else {
            throw RVCError.unsupportedModel("RVC v2 bundle metadata is invalid or unsupported.")
        }
        // bundle.json is user-supplied input. Reject paths before resolving them so
        // a crafted manifest cannot escape the selected model directory.
        let modelFilenames = [
            manifest.inferenceModel,
            manifest.speakerEmbeddingInitial,
            manifest.featureModels.hubert,
            manifest.featureModels.rmvpeMel,
            manifest.featureModels.rmvpeNetwork,
            manifest.featureModels.spectrogram
        ]
        guard modelFilenames.allSatisfy(RVCV2BundlePathSafety.isSafeFilename) else {
            throw RVCError.unsupportedModel("RVC v2 bundle contains an invalid model filename.")
        }

        let featureDirectory = directory
        let inference = directory.appendingPathComponent(manifest.inferenceModel)
        let hubert = featureDirectory.appendingPathComponent(manifest.featureModels.hubert)
        let rmvpeMel = featureDirectory.appendingPathComponent(manifest.featureModels.rmvpeMel)
        let rmvpeNetwork = featureDirectory.appendingPathComponent(manifest.featureModels.rmvpeNetwork)
        let spectrogram = featureDirectory.appendingPathComponent(manifest.featureModels.spectrogram)
        let trainedEmbedding = directory.appendingPathComponent("speaker_embedding.f32")
        let initialEmbedding = directory.appendingPathComponent(manifest.speakerEmbeddingInitial)
        let embedding = preferTrainedSpeaker && FileManager.default.fileExists(atPath: trainedEmbedding.path)
            ? trainedEmbedding : initialEmbedding
        let required = [inference, hubert, rmvpeMel, rmvpeNetwork, spectrogram, embedding]
        guard required.allSatisfy({ FileManager.default.fileExists(atPath: $0.path) }) else {
            throw RVCError.unsupportedModel("One or more RVC v2 bundle model files are missing.")
        }
        self.directory = directory
        self.sampleRate = manifest.sampleRate
        self.hopLength = manifest.hopLength
        self.featureDimension = manifest.featureDimension
        self.speakerEmbeddingDimension = manifest.speakerEmbeddingDimension
        self.latentChannels = manifest.latentChannels
        self.spectrogramChannels = manifest.spectrogramChannels
        self.segmentSamples = manifest.segmentSamples
        self.inferenceModelURL = inference
        self.hubertModelURL = hubert
        self.rmvpeMelModelURL = rmvpeMel
        self.rmvpeNetworkModelURL = rmvpeNetwork
        self.spectrogramModelURL = spectrogram
        self.speakerEmbeddingURL = embedding
        let indexURL = directory.appendingPathComponent("retrieval_index.rvcidx")
        self.retrievalIndexURL = FileManager.default.fileExists(atPath: indexURL.path) ? indexURL : nil
    }

    public func loadSpeakerEmbedding() throws -> [Float] {
        let data = try Data(contentsOf: speakerEmbeddingURL, options: [.mappedIfSafe])
        let expectedBytes = speakerEmbeddingDimension * MemoryLayout<Float>.stride
        guard data.count == expectedBytes else {
            throw RVCError.unsupportedModel("Speaker embedding file has an invalid size.")
        }
        return data.withUnsafeBytes { raw in
            (0..<speakerEmbeddingDimension).map { index in
                let bits = UInt32(littleEndian: raw.loadUnaligned(
                    fromByteOffset: index * MemoryLayout<UInt32>.stride,
                    as: UInt32.self
                ))
                return Float(bitPattern: bits)
            }
        }
    }

    public func makeConversionPipeline(
        useCoreMLGenerator: Bool = true,
        indexRate: Float = 0.75,
        speakerFeatureAdapter: RVCSpeakerFeatureAdapter? = nil
    ) throws -> RVCV2ConversionPipeline {
        let content = try RVCV2HubertONNXEncoder(modelURL: hubertModelURL, useCoreML: false)
        let pitch = try RVCV2RMVPEONNXPitchEstimator(
            melModelURL: rmvpeMelModelURL,
            networkModelURL: rmvpeNetworkModelURL,
            useCoreML: false
        )
        let generator = try RVCV2ONNXInferenceSession(
            modelURL: inferenceModelURL,
            sampleRate: sampleRate,
            hopLength: hopLength,
            latentChannels: latentChannels,
            speakerEmbeddingDimension: speakerEmbeddingDimension,
            useCoreML: useCoreMLGenerator
        )
        let retrievalIndex = try retrievalIndexURL.map { try RVCV2RetrievalIndex(url: $0) }
        let adapterURL = directory.appendingPathComponent("speaker_feature_adapter.json")
        let resolvedAdapter: RVCSpeakerFeatureAdapter?
        if let speakerFeatureAdapter {
            resolvedAdapter = speakerFeatureAdapter
        } else if FileManager.default.fileExists(atPath: adapterURL.path) {
            resolvedAdapter = try RVCSpeakerFeatureAdapter.load(from: adapterURL)
        } else {
            resolvedAdapter = nil
        }
        return RVCV2ConversionPipeline(
            contentEncoder: content,
            pitchTrackEstimator: pitch,
            generator: generator,
            speakerEmbedding: try loadSpeakerEmbedding(),
            retrievalIndex: retrievalIndex,
            indexRate: retrievalIndex == nil ? 0 : indexRate,
            speakerFeatureAdapter: resolvedAdapter
        )
    }

    public func makeTrainingSampleBuilder() throws -> RVCV2TrainingSampleBuilder {
        let content = try RVCV2HubertONNXEncoder(modelURL: hubertModelURL, useCoreML: false)
        let pitch = try RVCV2RMVPEONNXPitchEstimator(
            melModelURL: rmvpeMelModelURL,
            networkModelURL: rmvpeNetworkModelURL,
            useCoreML: false
        )
        let spectrogram = try RVCV2SpectrogramONNXEncoder(
            modelURL: spectrogramModelURL,
            sampleRate: sampleRate,
            filterLength: (spectrogramChannels - 1) * 2,
            hopLength: hopLength
        )
        return try RVCV2TrainingSampleBuilder(
            contentEncoder: content,
            pitchEstimator: pitch,
            spectrogramEncoder: spectrogram,
            sampleRate: sampleRate,
            hopLength: hopLength,
            segmentSamples: segmentSamples,
            latentChannels: latentChannels
        )
    }
}

/// Complete offline RVC v2 conversion path, using RMVPE or the YIN fallback.
public struct RVCV2ConversionPipeline: Sendable {
    public let contentEncoder: any RVCContentEncoding
    public let pitchTrackEstimator: any RVCV2PitchTrackEstimating
    public let generator: RVCV2ONNXInferenceSession
    public let speakerEmbedding: [Float]
    public let retrievalIndex: RVCV2RetrievalIndex?
    public let indexRate: Float
    public let speakerFeatureAdapter: RVCSpeakerFeatureAdapter?

    public init(
        contentEncoder: any RVCContentEncoding,
        pitchEstimator: any RVCF0Estimating = RVCYINF0Estimator(),
        generator: RVCV2ONNXInferenceSession,
        speakerEmbedding: [Float],
        retrievalIndex: RVCV2RetrievalIndex? = nil,
        indexRate: Float = 0,
        speakerFeatureAdapter: RVCSpeakerFeatureAdapter? = nil
    ) {
        self.contentEncoder = contentEncoder
        self.pitchTrackEstimator = RVCV2YINPitchTrackEstimator(estimator: pitchEstimator)
        self.generator = generator
        self.speakerEmbedding = speakerEmbedding
        self.retrievalIndex = retrievalIndex
        self.indexRate = indexRate
        self.speakerFeatureAdapter = speakerFeatureAdapter
    }

    public init(
        contentEncoder: any RVCContentEncoding,
        pitchTrackEstimator: any RVCV2PitchTrackEstimating,
        generator: RVCV2ONNXInferenceSession,
        speakerEmbedding: [Float],
        retrievalIndex: RVCV2RetrievalIndex? = nil,
        indexRate: Float = 0,
        speakerFeatureAdapter: RVCSpeakerFeatureAdapter? = nil
    ) {
        self.contentEncoder = contentEncoder
        self.pitchTrackEstimator = pitchTrackEstimator
        self.generator = generator
        self.speakerEmbedding = speakerEmbedding
        self.retrievalIndex = retrievalIndex
        self.indexRate = indexRate
        self.speakerFeatureAdapter = speakerFeatureAdapter
    }

    /// Creates a realtime adapter around this pipeline. Input is normalized to 16 kHz;
    /// each realtime window is converted independently with overlap handled by RVCRealtimeSession.
    public func makeRealtimeBackend(semitoneShift: Int = 0) throws -> RVCRealtimeConverterAdapter {
        try RVCRealtimeConverterAdapter(
            inputSampleRate: 16_000,
            outputSampleRate: generator.sampleRate
        ) { audio in
            try await self.convert(audio, semitoneShift: semitoneShift)
        }
    }

    public func convert(
        _ audio: RVCAudioChunk,
        semitoneShift: Int = 0,
        randomSeed: UInt64? = nil
    ) async throws -> RVCAudioChunk {
        let source16k = try RVCSignalProcessor.resample(audio.samples, from: audio.sampleRate, to: 16_000)
        let sourceChunk = try RVCAudioChunk(samples: source16k, sampleRate: 16_000)
        let content = try await contentEncoder.encodeContent(sourceChunk)
        guard content.shape.count == 3, content.shape[0] == 1 else {
            throw RVCError.inferenceFailed("HuBERT content features have invalid dimensions.")
        }
        let estimatedFrequencies = try await pitchTrackEstimator.estimateTrack(
            samples: source16k,
            sampleRate: 16_000
        )
        let frequencies = try RVCV2FeatureAlignment.alignPitchTrack(
            estimatedFrequencies,
            to: content.shape[1]
        )
        let pitch = try RVCV2PitchTrack(frequencies: frequencies, semitoneShift: semitoneShift)
        let adaptedContent: RVCTensor
        if let speakerFeatureAdapter {
            adaptedContent = try speakerFeatureAdapter.apply(to: content)
        } else {
            adaptedContent = content
        }
        let alignedContent: RVCTensor
        if let retrievalIndex, indexRate > 0 {
            alignedContent = try retrievalIndex.blend(adaptedContent, indexRate: indexRate)
        } else {
            alignedContent = adaptedContent
        }
        return try await generator.convert(
            content: alignedContent,
            pitch: pitch,
            speakerEmbedding: speakerEmbedding,
            randomSeed: randomSeed
        )
    }
}
public enum RVCV2InferenceRuntimeAvailability {
    public static let isAvailable = true
}

#else
/// Build without the ONNX Runtime Objective-C binary and the runtime-backed APIs are unavailable.
public enum RVCV2InferenceRuntimeAvailability {
    public static let isAvailable = false
}
#endif
