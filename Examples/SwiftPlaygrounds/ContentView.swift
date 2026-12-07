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
    }

    @State private var modelURL: URL?
    @State private var inputURL: URL?
    @State private var outputURL: URL?
    @State private var pickerPurpose: PickerPurpose?
    @State private var isImporting = false
    @State private var isConverting = false
    @State private var semitoneShift = 0
    @State private var status = RVCV2InferenceRuntimeAvailability.isAvailable
        ? "モデルフォルダと音声ファイルを選択してください。"
        : "ONNX Runtime未リンク。モデルの選択・確認はできますが、変換はまだ実行できません。"
    @State private var player: AVAudioPlayer?

    private var allowedPickerTypes: [UTType] {
        pickerPurpose == .model ? [.folder] : [.audio]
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
                try importAudio(from: source)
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

    private func importAudio(from source: URL) throws {
        let ext = source.pathExtension.isEmpty ? "audio" : source.pathExtension.lowercased()
        let destination = documents.appendingPathComponent("input.\(ext)")
        try RVCFileImport.copy(from: source, to: destination)
        inputURL = destination
        outputURL = nil
        status = "音声を読み込みました。"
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
