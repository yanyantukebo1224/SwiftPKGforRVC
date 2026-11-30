import Foundation

/// One fixed-size training window matching the RVC v2 ONNX training graph.
/// Arrays are kept as one sample at a time; callers should not preload a dataset.
public struct RVCV2TrainingBatch: Sendable {
    public let phone: [Float]             // [1, frames, 768]
    public let pitch: [Int64]              // [1, frames], coarse F0
    public let pitchF: [Float]             // [1, frames], continuous F0
    public let spectrogram: [Float]        // [1, 1025, frames] for 40 kHz
    public let waveform: [Float]           // [1, 1, segmentSamples]
    public let latentNoise: [Float]        // [1, 192, frames]

    public let frames: Int
    public let featureDimension: Int
    public let spectrogramChannels: Int
    public let latentChannels: Int
    public let segmentSamples: Int

    public init(
        phone: [Float],
        pitch: [Int64],
        pitchF: [Float],
        spectrogram: [Float],
        waveform: [Float],
        latentNoise: [Float],
        frames: Int,
        featureDimension: Int = 768,
        spectrogramChannels: Int = 1025,
        latentChannels: Int = 192,
        segmentSamples: Int = 12_800
    ) throws {
        guard frames > 0, featureDimension == 768,
              spectrogramChannels > 0, latentChannels > 0,
              segmentSamples > 0,
              phone.count == frames * featureDimension,
              pitch.count == frames,
              pitchF.count == frames,
              spectrogram.count == frames * spectrogramChannels,
              waveform.count == segmentSamples,
              latentNoise.count == frames * latentChannels,
              phone.allSatisfy(\.isFinite),
              pitchF.allSatisfy(\.isFinite),
              spectrogram.allSatisfy(\.isFinite),
              waveform.allSatisfy(\.isFinite),
              latentNoise.allSatisfy(\.isFinite) else {
            throw RVCError.invalidConfiguration("RVC v2 training window has invalid dimensions or non-finite values.")
        }
        self.phone = phone
        self.pitch = pitch
        self.pitchF = pitchF
        self.spectrogram = spectrogram
        self.waveform = waveform
        self.latentNoise = latentNoise
        self.frames = frames
        self.featureDimension = featureDimension
        self.spectrogramChannels = spectrogramChannels
        self.latentChannels = latentChannels
        self.segmentSamples = segmentSamples
    }

    /// Standard-normal latent noise for the official posterior reparameterization.
    public static func makeNoise(frames: Int, channels: Int = 192) -> [Float] {
        var rng = SystemRandomNumberGenerator()
        var values = [Float]()
        values.reserveCapacity(frames * channels)
        while values.count < frames * channels {
            let u1 = max(Float.random(in: 0..<1, using: &rng), 1e-7)
            let u2 = Float.random(in: 0..<1, using: &rng)
            let radius = sqrt(-2 * log(u1))
            values.append(radius * cos(2 * .pi * u2))
            if values.count < frames * channels {
                values.append(radius * sin(2 * .pi * u2))
            }
        }
        return values
    }
}

/// Files emitted by Tools/RVCV2Training/export_ort_artifacts.py.
public struct RVCV2TrainingBundle: Sendable {
    public let root: URL
    public let trainingModel: URL
    public let evaluationModel: URL?
    public let optimizerModel: URL
    public let checkpointDirectory: URL
    public let inferenceModel: URL
    public let metadata: URL

    public init(directory: URL) throws {
        guard directory.isFileURL else {
            throw RVCError.invalidConfiguration("Training bundle must be a local directory.")
        }
        let fm = FileManager.default
        let ort = directory.appendingPathComponent("ort_training", isDirectory: true)
        let training = ort.appendingPathComponent("training_model.onnx")
        let evaluation = ort.appendingPathComponent("eval_model.onnx")
        let optimizer = ort.appendingPathComponent("optimizer_model.onnx")
        let defaultCheckpoint = ort.appendingPathComponent("checkpoint", isDirectory: true)
        let latestCheckpoint = directory.appendingPathComponent("checkpoint_latest", isDirectory: true)
        let checkpoint = fm.fileExists(atPath: latestCheckpoint.path) ? latestCheckpoint : defaultCheckpoint
        let inference = directory.appendingPathComponent("rvc_v2_inference.onnx")
        let metadata = directory.appendingPathComponent("bundle.json")
        guard fm.fileExists(atPath: training.path),
              fm.fileExists(atPath: optimizer.path),
              fm.fileExists(atPath: checkpoint.path),
              fm.fileExists(atPath: inference.path),
              fm.fileExists(atPath: metadata.path) else {
            throw RVCError.unsupportedModel("The RVC v2 training bundle is incomplete.")
        }
        self.root = directory
        self.trainingModel = training
        self.evaluationModel = fm.fileExists(atPath: evaluation.path) ? evaluation : nil
        self.optimizerModel = optimizer
        self.checkpointDirectory = checkpoint
        self.inferenceModel = inference
        self.metadata = metadata
    }
}

#if canImport(onnxruntime_training_objc) || canImport(onnxruntime_objc)
#if canImport(onnxruntime_training_objc)
import onnxruntime_training_objc
#else
import onnxruntime_objc
#endif

public enum RVCV2TrainingRuntimeAvailability {
    public static let isAvailable = true
}

/// Real ONNX Runtime Training backend for the RVC v2 speaker-adaptation graph.
/// It trains only the 256-D speaker vector; the pretrained RVC generator is frozen.
public actor RVCV2OnDeviceTrainer {
    private let bundle: RVCV2TrainingBundle
    private let environment: ORTEnv
    private let checkpoint: ORTCheckpoint
    private let session: ORTTrainingSession
    private var completedSteps = 0
    private var schedulerEnabled = false

    public init(bundle: RVCV2TrainingBundle) throws {
        self.bundle = bundle
        self.environment = try ORTEnv(loggingLevel: .warning)
        self.checkpoint = try ORTCheckpoint(path: bundle.checkpointDirectory.path)
        self.session = try ORTTrainingSession(
            env: environment,
            sessionOptions: ORTSessionOptions(),
            checkpoint: checkpoint,
            trainModelPath: bundle.trainingModel.path,
            evalModelPath: bundle.evaluationModel?.path,
            optimizerModelPath: bundle.optimizerModel.path
        )
    }

    /// Executes one actual forward/backward pass and AdamW update on the device.
    @discardableResult
    public func trainStep(_ batch: RVCV2TrainingBatch) throws -> Float {
        let values = try makeInputValues(batch)
        let names = try session.getTrainInputNames()
        let inputs = try names.map { name -> ORTValue in
            guard let value = values[name] else {
                throw RVCError.unsupportedModel("Training graph requested an unknown input: \(name)")
            }
            return value
        }
        let outputs = try session.trainStep(withInputValues: inputs)
        let outputNames = try session.getTrainOutputNames()
        guard let lossIndex = outputNames.firstIndex(of: "loss"),
              outputs.indices.contains(lossIndex) else {
            throw RVCError.unsupportedModel("Training graph did not expose the loss output.")
        }
        let lossValue = outputs[lossIndex]
        let lossData = try lossValue.tensorData()
        guard lossData.length >= MemoryLayout<Float>.size else {
            throw RVCError.unsupportedModel("Training loss output is empty.")
        }
        let loss = lossData.bytes.assumingMemoryBound(to: Float.self).pointee
        guard loss.isFinite else {
            throw RVCError.unsupportedModel("Training loss became non-finite.")
        }
        try session.optimizerStep()
        try session.lazyResetGrad()
        if schedulerEnabled {
            try session.schedulerStep()
        }
        completedSteps += 1
        return loss
    }

    /// Streams windows from disk through batchProvider; no full dataset is held in RAM.
    public func train(
        sampleCount: Int,
        epochs: Int,
        learningRate: Float = 2e-4,
        checkpointEvery: Int = 50,
        batchProvider: @Sendable (Int) throws -> RVCV2TrainingBatch,
        progress: @Sendable (Int, Int, Float) -> Void = { _, _, _ in }
    ) throws {
        guard sampleCount > 0, epochs > 0, checkpointEvery > 0,
              learningRate.isFinite, learningRate > 0 else {
            throw RVCError.invalidConfiguration("Training requires samples, positive epochs, checkpoint interval, and learning rate.")
        }
        let total = sampleCount * epochs
        let warmup = max(0, total / 20)
        try session.registerLinearLRScheduler(
            withWarmupStepCount: Int64(warmup),
            totalStepCount: Int64(total),
            initialLr: learningRate
        )
        schedulerEnabled = true

        var step = 0
        for _ in 0..<epochs {
            for index in (0..<sampleCount).shuffled() {
                let batch = try batchProvider(index)
                let loss = try trainStep(batch)
                step += 1
                progress(step, total, loss)
                if step.isMultiple(of: checkpointEvery) {
                    try saveCheckpoint()
                }
            }
        }
        try saveCheckpoint()
    }

    public func saveCheckpoint() throws {
        let destination = bundle.root.appendingPathComponent("checkpoint_latest", isDirectory: true)
        if FileManager.default.fileExists(atPath: destination.path) {
            try FileManager.default.removeItem(at: destination)
        }
        try FileManager.default.createDirectory(at: destination, withIntermediateDirectories: true)
        try checkpoint.save(toPath: destination.path, withOptimizerState: true)
    }

    /// Exports only the trainable parameters from the ORT checkpoint buffer.
    /// The bundle currently trains a single 256-D speaker-conditioning vector.
    public func exportSpeakerEmbedding() throws -> URL {
        let buffer = try session.toBuffer(withTrainable: true)
        let data = try buffer.tensorData()
        guard data.length == bundleSpeakerEmbeddingDimension * MemoryLayout<Float>.stride else {
            throw RVCError.unsupportedModel("Unexpected trainable parameter buffer size.")
        }
        let destination = bundle.root.appendingPathComponent("speaker_embedding.f32")
        try Data(bytes: data.bytes, count: data.length).write(to: destination, options: .atomic)
        return destination
    }

    private var bundleSpeakerEmbeddingDimension: Int {
        // RVC v2's standard gin_channels value is carried in bundle.json.
        // Keep this fallback for older alpha.5 bundles.
        let metadata = (try? Data(contentsOf: bundle.metadata))
            .flatMap { try? JSONSerialization.jsonObject(with: $0) as? [String: Any] }
        return metadata?["speaker_embedding_dimension"] as? Int ?? 256
    }

    private func makeInputValues(_ batch: RVCV2TrainingBatch) throws -> [String: ORTValue] {
        let frames = batch.frames
        let floatValues: [(String, [Float], [NSNumber])] = [
            ("phone", batch.phone, [1, frames, batch.featureDimension]),
            ("pitchf", batch.pitchF, [1, frames]),
            ("spec", batch.spectrogram, [1, batch.spectrogramChannels, frames]),
            ("wave", batch.waveform, [1, 1, batch.segmentSamples]),
            ("latent_noise", batch.latentNoise, [1, batch.latentChannels, frames])
        ]
        var result: [String: ORTValue] = [:]
        for (name, values, shape) in floatValues {
            let data = values.withUnsafeBufferPointer {
                NSMutableData(bytes: $0.baseAddress!, length: $0.count * MemoryLayout<Float>.stride)
            }
            result[name] = try ORTValue(tensorData: data, elementType: .float, shape: shape)
        }
        let pitchData = batch.pitch.withUnsafeBufferPointer {
            NSMutableData(bytes: $0.baseAddress!, length: $0.count * MemoryLayout<Int64>.stride)
        }
        result["pitch"] = try ORTValue(tensorData: pitchData, elementType: .int64, shape: [1, frames])
        let lengthData = [Int64(frames)].withUnsafeBufferPointer {
            NSMutableData(bytes: $0.baseAddress!, length: MemoryLayout<Int64>.stride)
        }
        result["phone_lengths"] = try ORTValue(tensorData: lengthData, elementType: .int64, shape: [1])
        result["spec_lengths"] = try ORTValue(tensorData: lengthData, elementType: .int64, shape: [1])
        return result
    }
}
#else
/// The runtime is deliberately not emulated: link an ONNX Runtime build with
/// training APIs enabled to activate RVCV2OnDeviceTrainer in the app target.
public enum RVCV2TrainingRuntimeAvailability {
    public static let isAvailable = false
}
#endif
