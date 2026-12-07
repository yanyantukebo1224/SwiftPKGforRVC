import SwiftUI
import UniformTypeIdentifiers
import AVFoundation
import RVCKit

@main
struct RVCDemoApp: App {
    var body: some Scene { WindowGroup { ContentView() } }
}

struct ContentView: View {
    private enum PickerPurpose {
        case model
        case audio
        case targetAudio
    }

    @State private var modelURL: URL?
    @State private var inputURL: URL?
    @State private var targetAudioURL: URL?
    @State private var outputURL: URL?
    @State private var realtimeSession: RVCRealtimeSession?
    @State private var isRealtime = false
    @State private var isTraining = false
    @State private var pickerPurpose: PickerPurpose?
    @State private var isImporting = false
    @State private var isConverting = false
    @State private var semitoneShift = 0
    @State private var status = RVCV2InferenceRuntimeAvailability.isAvailable
        ? "モデルフォルダと音声ファイルを選択してください。"
        : "ONNX Runtime未リンク。モデルの選択・確認はできますが、変換はまだ実行できません。"
    @State private var player: AVAudioPlayer?

    private var allowedPickerTypes: [UTType] {
        if case .model = pickerPurpose { return [.folder] }
        return [.audio]
    }

    var body: some View {
        NavigationStack {
            Form {
                Section("1. RVC v2モデル") {
                    Button("モデルフォルダを読み込む") {
                        pickerPurpose = .model
                        isImporting = true
                    }
                    Text(modelURL?.lastPathComponent ?? "未選択")
                        .font(.footnote)
                        .foregroundStyle(.secondary)
                }

                Section("2. 変換する音声") {
                    Button("音声ファイルを選択") {
                        pickerPurpose = .audio
                        isImporting = true
                    }
                    Text(inputURL?.lastPathComponent ?? "未選択")
                        .font(.footnote)
                        .foregroundStyle(.secondary)
                }

                Section("3. 話者適応学習") {
                    Button("目標話者の音声を選択") {
                        pickerPurpose = .targetAudio
                        isImporting = true
                    }
                    Text(targetAudioURL?.lastPathComponent ?? "未選択")
                        .font(.footnote)
                        .foregroundStyle(.secondary)
                    Text("元音声と目標音声は、同じ文章を読んだ録音を使ってください。軽量な特徴量アダプターを学習します。")
                        .font(.footnote)
                        .foregroundStyle(.secondary)
                    Button {
                        Task { await trainSpeakerAdapter() }
                    } label: {
                        if isTraining { ProgressView() } else { Text("話者適応を学習") }
                    }
                    .disabled(!RVCV2InferenceRuntimeAvailability.isAvailable || modelURL == nil || inputURL == nil || targetAudioURL == nil || isTraining || isConverting)
                }

                Section("4. リアルタイム変換") {
                    if isRealtime {
                        Button("リアルタイム変換を停止", role: .destructive) {
                            Task { await stopRealtime() }
                        }
                    } else {
                        Button("マイク変換を開始") {
                            Task { await startRealtime() }
                        }
                        .disabled(!RVCV2InferenceRuntimeAvailability.isAvailable || modelURL == nil || isConverting || isTraining)
                    }
                    Text("短い重複ウィンドウで連続変換します。端末性能とモデルによって遅延・音切れが発生する場合があります。")
                        .font(.footnote)
                        .foregroundStyle(.secondary)
                }

                Section("ピッチ") {
                    Stepper("\(semitoneShift) semitones", value: $semitoneShift, in: -12...12)
                }

                Section {
                    Button {
                        Task { await convert() }
                    } label: {
                        if isConverting {
                            ProgressView()
                        } else {
                            Text("変換する")
                        }
                    }
                    .disabled(!RVCV2InferenceRuntimeAvailability.isAvailable || modelURL == nil || inputURL == nil || isConverting)

                    if let outputURL {
                        ShareLink(item: outputURL) {
                            Label("変換音声を共有", systemImage: "square.and.arrow.up")
                        }
                        Button("変換音声を再生") { playOutput() }
                    }
                }

                Section("状態") {
                    Text(status).font(.footnote).textSelection(.enabled)
                }
            }
            .navigationTitle("RVCKit Demo")
            // One importer is shared by both actions. Stacking two fileImporter
            // modifiers on the same view can cause one presentation to replace the other.
            .fileImporter(
                isPresented: $isImporting,
                allowedContentTypes: allowedPickerTypes,
                allowsMultipleSelection: false,
                onCompletion: importSelection
            )
        }
    }

    private var documents: URL {
        FileManager.default.urls(for: .documentDirectory, in: .userDomainMask)[0]
    }

    private func importSelection(_ result: Result<[URL], Error>) {
        defer { pickerPurpose = nil }
        do {
            guard let source = try result.get().first else { return }
            switch pickerPurpose {
            case .model:
                try importModel(from: source)
            case .audio:
                try importAudio(from: source, asTarget: false)
            case .targetAudio:
                try importAudio(from: source, asTarget: true)
            case .none:
                status = "読み込み種別を判定できませんでした。もう一度選択してください。"
            }
        } catch {
            status = "ファイル読み込みエラー: \(error.localizedDescription)"
        }
    }

    private func importModel(from source: URL) throws {
        let destination = documents.appendingPathComponent("ImportedRVCBundle", isDirectory: true)
        try RVCFileImport.copy(from: source, to: destination)
        let assessment = RVCV2ModelImportAssessment.inspect(destination)
        guard assessment.canLoadForInference else {
            status = assessment.message + (assessment.missingFiles.isEmpty ? "" : "\n不足: " + assessment.missingFiles.joined(separator: ", "))
            modelURL = nil
            return
        }
        modelURL = destination
        status = RVCV2InferenceRuntimeAvailability.isAvailable
            ? "モデルを読み込みました。変換できます。"
            : "モデル構成を確認しました。Runtime未リンクのため、変換はまだ実行できません。"
    }

    private func importAudio(from source: URL, asTarget: Bool) throws {
        let ext = source.pathExtension.isEmpty ? "audio" : source.pathExtension.lowercased()
        let filename = asTarget ? "target-reference.\(ext)" : "input.\(ext)"
        let destination = documents.appendingPathComponent(filename)
        try RVCFileImport.copy(from: source, to: destination)
        if asTarget {
            targetAudioURL = destination
        } else {
            inputURL = destination
            outputURL = nil
        }
        status = asTarget ? "目標話者の音声を読み込みました。" : "音声を読み込みました。"
    }

    @MainActor
    private func trainSpeakerAdapter() async {
        guard let modelURL, let inputURL, let targetAudioURL else { return }
        isTraining = true
        status = "特徴量を抽出しています…"
        defer { isTraining = false }
        do {
            let bundle = try RVCV2ModelBundle(directory: modelURL)
            let pipeline = try bundle.makeConversionPipeline()
            let sourceAudio = try RVCAudioFileIO.readMono(from: inputURL)
            let targetAudio = try RVCAudioFileIO.readMono(from: targetAudioURL)
            let source16k = try RVCAudioChunk(
                samples: RVCSignalProcessor.resample(sourceAudio.samples, from: sourceAudio.sampleRate, to: 16_000),
                sampleRate: 16_000
            )
            let target16k = try RVCAudioChunk(
                samples: RVCSignalProcessor.resample(targetAudio.samples, from: targetAudio.sampleRate, to: 16_000),
                sampleRate: 16_000
            )
            let sourceFeatures = try await pipeline.contentEncoder.encodeContent(source16k)
            let targetFeatures = try await pipeline.contentEncoder.encodeContent(target16k)
            let frames = min(sourceFeatures.shape[1], targetFeatures.shape[1])
            guard frames > 0 else { throw RVCError.invalidAudioBuffer }
            let valueCount = frames * 768
            let source = try RVCTensor(
                shape: [1, frames, 768],
                values: Array(sourceFeatures.values.prefix(valueCount))
            )
            let target = try RVCTensor(
                shape: [1, frames, 768],
                values: Array(targetFeatures.values.prefix(valueCount))
            )
            let pair = try RVCSpeakerFeatureTrainingPair(source: source, target: target)
            var trainer = try RVCMLXSpeakerFeatureAdapterTrainer()
            let report = try trainer.train(pairs: [pair], epochs: 30, learningRate: 0.001)
            try trainer.saveCheckpoint(to: modelURL.appendingPathComponent("speaker_feature_adapter.json"))
            status = "話者適応の学習完了。\(report.completedSteps) step / loss \(String(format: "%.5f", report.finalLoss))。次の変換から適用されます。"
        } catch {
            status = "学習エラー: \(error.localizedDescription)"
        }
    }

    @MainActor
    private func startRealtime() async {
        guard let modelURL else { return }
        do {
            let bundle = try RVCV2ModelBundle(directory: modelURL)
            let pipeline = try bundle.makeConversionPipeline()
            let backend = try pipeline.makeRealtimeBackend(semitoneShift: semitoneShift)
            let session = try RVCRealtimeSession(backend: backend, onError: { message in
                Task { @MainActor in self.status = "リアルタイム変換エラー: \(message)" }
            })
            try await session.start()
            realtimeSession = session
            isRealtime = true
            status = "リアルタイム変換中です。"
        } catch {
            status = "リアルタイム開始エラー: \(error.localizedDescription)"
        }
    }

    @MainActor
    private func stopRealtime() async {
        guard let realtimeSession else { return }
        await realtimeSession.stop()
        self.realtimeSession = nil
        isRealtime = false
        status = "リアルタイム変換を停止しました。"
    }

    @MainActor
    private func convert() async {
        guard RVCV2InferenceRuntimeAvailability.isAvailable,
              let modelURL, let inputURL else {
            status = "ONNX Runtimeが未リンクです。Runtimeを含むビルドが必要です。"
            return
        }
        isConverting = true
        status = "モデルを準備しています…"
        defer { isConverting = false }
        do {
            let source = try RVCAudioFileIO.readMono(from: inputURL)
            let bundle = try RVCV2ModelBundle(directory: modelURL)
            let pipeline = try bundle.makeConversionPipeline()
            status = "変換中… \(Int(source.duration.rounded()))秒"
            let converted = try await pipeline.convert(source, semitoneShift: semitoneShift)
            let destination = documents.appendingPathComponent("converted-\(bundle.sampleRate)hz.wav")
            if FileManager.default.fileExists(atPath: destination.path) {
                try FileManager.default.removeItem(at: destination)
            }
            try RVCAudioFileIO.writeWAV(converted, to: destination)
            outputURL = destination
            status = "変換完了。出力: \(destination.lastPathComponent) / \(String(format: "%.1f", converted.duration))秒"
        } catch {
            status = "変換エラー: \(error.localizedDescription)"
        }
    }

    private func playOutput() {
        guard let outputURL else { return }
        do {
            try AVAudioSession.sharedInstance().setCategory(.playback, mode: .default)
            try AVAudioSession.sharedInstance().setActive(true)
            player = try AVAudioPlayer(contentsOf: outputURL)
            player?.prepareToPlay()
            player?.play()
        } catch {
            status = "再生エラー: \(error.localizedDescription)"
        }
    }
}
