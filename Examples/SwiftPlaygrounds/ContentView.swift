import SwiftUI
import UniformTypeIdentifiers
import AVFoundation
import RVCKit
import UIKit

@main
struct RVCDemoApp: App {
    var body: some Scene {
        WindowGroup { RVCStudioView() }
    }
}

private enum StudioTab: Hashable {
    case studio, convert, train, live, library
}

private enum ImportPurpose: String, Identifiable {
    case model, sourceAudio, targetAudio
    var id: String { rawValue }
    var title: String {
        switch self {
        case .model: "モデルフォルダを選択"
        case .sourceAudio: "変換元の音声を選択"
        case .targetAudio: "学習用の参照音声を選択"
        }
    }
    var contentTypes: [UTType] {
        switch self {
        case .model: [.folder]
        case .sourceAudio, .targetAudio: [.audio]
        }
    }
}

struct RVCStudioView: View {
    @State private var tab: StudioTab = .studio
    @State private var importPurpose: ImportPurpose?
    @State private var modelURL: URL?
    @State private var sourceURL: URL?
    @State private var targetURL: URL?
    @State private var outputURL: URL?
    @State private var realtimeSession: RVCRealtimeSession?
    @State private var player: AVAudioPlayer?
    @State private var isConverting = false
    @State private var isTraining = false
    @State private var isRealtime = false
    @State private var semitoneShift = 0
    @State private var trainingProgress = 0.0
    @State private var status = "モデルフォルダと音声を読み込んで始めましょう。"

    private var runtimeReady: Bool { RVCV2InferenceRuntimeAvailability.isAvailable }
    private var modelName: String { modelURL?.lastPathComponent ?? "モデル未選択" }

    var body: some View {
        TabView(selection: $tab) {
            studioHome
                .tabItem { Label("ホーム", systemImage: "square.grid.2x2.fill") }
                .tag(StudioTab.studio)
            conversionScreen
                .tabItem { Label("ファイル変換", systemImage: "waveform") }
                .tag(StudioTab.convert)
            trainingScreen
                .tabItem { Label("学習", systemImage: "brain") }
                .tag(StudioTab.train)
            realtimeScreen
                .tabItem { Label("リアルタイム", systemImage: "mic.fill") }
                .tag(StudioTab.live)
            libraryScreen
                .tabItem { Label("ライブラリ", systemImage: "square.stack.3d.up.fill") }
                .tag(StudioTab.library)
        }
        .tint(.primary)
        .sheet(item: $importPurpose) { purpose in
            NativeDocumentPicker(
                contentTypes: purpose.contentTypes,
                title: purpose.title
            ) { result in
                importPurpose = nil
                handleImport(result, purpose: purpose)
            }
            .ignoresSafeArea()
        }
        .preferredColorScheme(.dark)
    }

    private var studioHome: some View {
        NavigationStack {
            ScrollView {
                VStack(alignment: .leading, spacing: 22) {
                    VStack(alignment: .leading, spacing: 8) {
                        Text("RVC STUDIO")
                            .font(.system(size: 13, weight: .bold, design: .rounded))
                            .tracking(2.2)
                            .foregroundStyle(.secondary)
                        Text("声を、自由に。")
                            .font(.system(size: 36, weight: .bold, design: .rounded))
                        Text("RVC v2 voice conversion workspace")
                            .font(.subheadline)
                            .foregroundStyle(.secondary)
                    }
                    .padding(.top, 12)

                    HStack(spacing: 12) {
                        statusTile(
                            title: "モデル",
                            value: modelURL == nil ? "未設定" : "読み込み済み",
                            symbol: "waveform.badge.mic"
                        )
                        statusTile(
                            title: "推論ランタイム",
                            value: runtimeReady ? "利用可能" : "未リンク",
                            symbol: "cpu"
                        )
                    }

                    VStack(alignment: .leading, spacing: 14) {
                        Text("ワークスペース")
                            .font(.title3.bold())
                        featureCard(
                            title: "ファイル変換",
                            detail: "音声を読み込み、ピッチを調整して変換",
                            symbol: "waveform",
                            tint: .cyan
                        ) { tab = .convert }
                        featureCard(
                            title: "話者適応学習",
                            detail: "参照音声から特徴量アダプターを最適化",
                            symbol: "brain",
                            tint: .purple
                        ) { tab = .train }
                        featureCard(
                            title: "リアルタイム変換",
                            detail: "マイク入力を連続変換して出力",
                            symbol: "mic.fill",
                            tint: .orange
                        ) { tab = .live }
                    }

                    VStack(alignment: .leading, spacing: 8) {
                        Text("最近の状態").font(.headline)
                        Text(status)
                            .font(.subheadline)
                            .foregroundStyle(.secondary)
                            .frame(maxWidth: .infinity, alignment: .leading)
                    }
                    .padding(18)
                    .studioCard()
                }
                .padding(.horizontal, 20)
                .padding(.bottom, 28)
            }
            .background(Color(uiColor: .systemBackground))
            .navigationBarTitleDisplayMode(.inline)
            .toolbar {
                ToolbarItem(placement: .topBarTrailing) {
                    Button { tab = .library } label: {
                        Image(systemName: "slider.horizontal.3")
                    }
                    .accessibilityLabel("ライブラリ")
                }
            }
        }
    }

    private var conversionScreen: some View {
        NavigationStack {
            ScrollView {
                VStack(alignment: .leading, spacing: 20) {
                    pageHeading("ファイル変換", subtitle: "音声ファイルを読み込み、RVC v2で変換します。")
                    selectionCard(
                        title: "ボイスモデル",
                        filename: modelName,
                        symbol: "person.wave.2",
                        actionTitle: "モデルを選択"
                    ) { importPurpose = .model }
                    selectionCard(
                        title: "変換する音声",
                        filename: sourceURL?.lastPathComponent ?? "音声ファイル未選択",
                        symbol: "waveform",
                        actionTitle: "音声を選択"
                    ) { importPurpose = .sourceAudio }

                    VStack(alignment: .leading, spacing: 14) {
                        HStack {
                            Text("ピッチ調整").font(.headline)
                            Spacer()
                            Text("\(semitoneShift) semitones")
                                .monospacedDigit()
                                .foregroundStyle(.secondary)
                        }
                        Slider(
                            value: Binding(
                                get: { Double(semitoneShift) },
                                set: { semitoneShift = Int($0.rounded()) }
                            ),
                            in: -12...12,
                            step: 1
                        )
                        HStack {
                            Text("-12").font(.caption).foregroundStyle(.tertiary)
                            Spacer()
                            Text("原音").font(.caption).foregroundStyle(.tertiary)
                            Spacer()
                            Text("+12").font(.caption).foregroundStyle(.tertiary)
                        }
                    }
                    .padding(18)
                    .studioCard()

                    Button(action: { Task { await convert() } }) {
                        HStack {
                            if isConverting { ProgressView().tint(.black) }
                            else { Image(systemName: "sparkles") }
                            Text(isConverting ? "変換中…" : "音声を変換")
                        }
                        .font(.headline)
                        .frame(maxWidth: .infinity)
                        .padding(.vertical, 17)
                        .foregroundStyle(.black)
                        .background(Color.cyan.gradient, in: RoundedRectangle(cornerRadius: 18))
                    }
                    .disabled(!runtimeReady || modelURL == nil || sourceURL == nil || isConverting || isTraining || isRealtime)

                    if let outputURL {
                        VStack(alignment: .leading, spacing: 12) {
                            Label("変換完了", systemImage: "checkmark.circle.fill")
                                .foregroundStyle(.green)
                                .font(.headline)
                            Text(outputURL.lastPathComponent).font(.caption).foregroundStyle(.secondary)
                            HStack {
                                Button { playOutput() } label: {
                                    Label("再生", systemImage: "play.fill")
                                }
                                .buttonStyle(.bordered)
                                ShareLink(item: outputURL) {
                                    Label("共有・保存", systemImage: "square.and.arrow.up")
                                }
                                .buttonStyle(.borderedProminent)
                            }
                        }
                        .padding(18)
                        .studioCard()
                    }
                    runtimeNotice
                }
                .padding(20)
            }
            .background(Color(uiColor: .systemBackground))
            .navigationTitle("ファイル変換")
        }
    }

    private var trainingScreen: some View {
        NavigationStack {
            ScrollView {
                VStack(alignment: .leading, spacing: 20) {
                    pageHeading("学習ワークベンチ", subtitle: "データを準備して、モデルを自分の声に適応させます。")
                    selectionCard(
                        title: "ベースモデル",
                        filename: modelName,
                        symbol: "cube.transparent",
                        actionTitle: "モデルを選択"
                    ) { importPurpose = .model }
                    selectionCard(
                        title: "入力音声",
                        filename: sourceURL?.lastPathComponent ?? "元音声を選択",
                        symbol: "waveform",
                        actionTitle: "音声を選択"
                    ) { importPurpose = .sourceAudio }
                    selectionCard(
                        title: "目標話者の参照音声",
                        filename: targetURL?.lastPathComponent ?? "参照音声を選択",
                        symbol: "person.crop.square",
                        actionTitle: "参照音声を選択"
                    ) { importPurpose = .targetAudio }

                    VStack(alignment: .leading, spacing: 10) {
                        Label("MLX 話者適応", systemImage: "brain")
                            .font(.title3.bold())
                        Text("HuBERT特徴量に対する軽量アダプターをMLXで学習します。RVC GeneratorやDiscriminatorを更新するフルGAN学習とは別の処理です。")
                            .font(.subheadline)
                            .foregroundStyle(.secondary)
                        if isTraining {
                            ProgressView(value: trainingProgress)
                            Text("\(Int(trainingProgress * 100))%").font(.caption).monospacedDigit()
                        }
                        Button {
                            Task { await trainSpeakerAdapter() }
                        } label: {
                            HStack {
                                if isTraining { ProgressView() }
                                Text(isTraining ? "学習中…" : "話者適応を学習")
                            }
                            .frame(maxWidth: .infinity)
                            .padding(.vertical, 14)
                        }
                        .buttonStyle(.borderedProminent)
                        .disabled(!runtimeReady || modelURL == nil || sourceURL == nil || targetURL == nil || isTraining || isConverting || isRealtime)
                    }
                    .padding(18)
                    .studioCard()

                    VStack(alignment: .leading, spacing: 8) {
                        Label("フルRVC v2学習", systemImage: "graduationcap")
                            .font(.title3.bold())
                        Text("Generator・Discriminator・F0抽出・HuBERT特徴抽出・検索インデックス構築を含むフル学習は、現状PC/Mac向けトレーニングランナーが中心です。iPad上で実行できるMLXフル学習バックエンドは未統合のため、この画面から実行可能とは表示しません。")
                            .font(.subheadline)
                            .foregroundStyle(.secondary)
                    }
                    .padding(18)
                    .studioCard()
                    runtimeNotice
                }
                .padding(20)
            }
            .background(Color(uiColor: .systemBackground))
            .navigationTitle("学習")
        }
    }

    private var realtimeScreen: some View {
        NavigationStack {
            ScrollView {
                VStack(alignment: .leading, spacing: 20) {
                    pageHeading("リアルタイム変換", subtitle: "マイク入力を短いウィンドウに分けて変換します。")
                    VStack(spacing: 18) {
                        ZStack {
                            Circle()
                                .fill((isRealtime ? Color.green : Color.cyan).opacity(0.12))
                                .frame(width: 190, height: 190)
                            Circle()
                                .stroke((isRealtime ? Color.green : Color.cyan).opacity(0.35), lineWidth: 1)
                                .frame(width: 164, height: 164)
                            Image(systemName: isRealtime ? "waveform" : "mic.fill")
                                .font(.system(size: 58, weight: .light))
                                .foregroundStyle(isRealtime ? .green : .cyan)
                        }
                        Text(isRealtime ? "変換中" : "待機中")
                            .font(.title2.bold())
                        Text(isRealtime ? "マイク音声を処理しています" : "モデルを選択して開始してください")
                            .font(.subheadline)
                            .foregroundStyle(.secondary)
                        Button {
                            if isRealtime { Task { await stopRealtime() } }
                            else { Task { await startRealtime() } }
                        } label: {
                            Label(
                                isRealtime ? "変換を停止" : "マイク変換を開始",
                                systemImage: isRealtime ? "stop.fill" : "mic.fill"
                            )
                            .font(.headline)
                            .frame(maxWidth: .infinity)
                            .padding(.vertical, 16)
                        }
                        .buttonStyle(.borderedProminent)
                        .tint(isRealtime ? .red : .cyan)
                        .disabled(modelURL == nil || !runtimeReady || isConverting || isTraining)
                    }
                    .padding(22)
                    .frame(maxWidth: .infinity)
                    .studioCard()

                    VStack(alignment: .leading, spacing: 12) {
                        Text("変換設定").font(.headline)
                        HStack {
                            Text("ピッチ")
                            Spacer()
                            Text("\(semitoneShift) semitones").monospacedDigit().foregroundStyle(.secondary)
                        }
                        Slider(
                            value: Binding(
                                get: { Double(semitoneShift) },
                                set: { semitoneShift = Int($0.rounded()) }
                            ),
                            in: -12...12,
                            step: 1
                        )
                        Text("リアルタイム処理はモデルサイズ・端末温度・入力バッファによって遅延が変わります。")
                            .font(.caption)
                            .foregroundStyle(.secondary)
                    }
                    .padding(18)
                    .studioCard()
                    runtimeNotice
                }
                .padding(20)
            }
            .background(Color(uiColor: .systemBackground))
            .navigationTitle("リアルタイム")
        }
    }

    private var libraryScreen: some View {
        NavigationStack {
            ScrollView {
                VStack(alignment: .leading, spacing: 18) {
                    pageHeading("モデルライブラリ", subtitle: "この端末に読み込んだモデルと素材を管理します。")
                    selectionCard(
                        title: "現在のモデル",
                        filename: modelName,
                        symbol: "cube.transparent",
                        actionTitle: "モデルを読み込む"
                    ) { importPurpose = .model }
                    selectionCard(
                        title: "変換元音声",
                        filename: sourceURL?.lastPathComponent ?? "未選択",
                        symbol: "waveform",
                        actionTitle: "音声を読み込む"
                    ) { importPurpose = .sourceAudio }
                    if let modelURL {
                        VStack(alignment: .leading, spacing: 8) {
                            Text("モデル診断").font(.headline)
                            let assessment = RVCV2ModelImportAssessment.inspect(modelURL)
                            Text(assessment.message)
                                .font(.subheadline)
                                .foregroundStyle(.secondary)
                            Label(
                                assessment.canLoadForInference ? "構成チェック完了" : "要確認",
                                systemImage: assessment.canLoadForInference ? "checkmark.circle.fill" : "exclamationmark.triangle.fill"
                            )
                            .font(.caption.bold())
                            .foregroundStyle(assessment.canLoadForInference ? .green : .orange)
                        }
                        .padding(18)
                        .studioCard()
                    }
                    VStack(alignment: .leading, spacing: 8) {
                        Text("アプリの状態").font(.headline)
                        Text(status).font(.subheadline).foregroundStyle(.secondary)
                    }
                    .padding(18)
                    .studioCard()
                }
                .padding(20)
            }
            .background(Color(uiColor: .systemBackground))
            .navigationTitle("ライブラリ")
        }
    }

    private var runtimeNotice: some View {
        Group {
            if !runtimeReady {
                Label("ONNX Runtimeが未リンクです。モデル確認はできますが、現在の変換パイプラインは実行できません。", systemImage: "exclamationmark.triangle.fill")
                    .font(.footnote)
                    .foregroundStyle(.orange)
                    .frame(maxWidth: .infinity, alignment: .leading)
                    .padding(14)
                    .studioCard()
            }
        }
    }

    private func pageHeading(_ title: String, subtitle: String) -> some View {
        VStack(alignment: .leading, spacing: 7) {
            Text(title).font(.system(size: 30, weight: .bold, design: .rounded))
            Text(subtitle).font(.subheadline).foregroundStyle(.secondary)
        }
        .frame(maxWidth: .infinity, alignment: .leading)
        .padding(.bottom, 4)
    }

    private func statusTile(title: String, value: String, symbol: String) -> some View {
        VStack(alignment: .leading, spacing: 12) {
            Image(systemName: symbol).font(.title2).foregroundStyle(.cyan)
            Text(value).font(.headline)
            Text(title).font(.caption).foregroundStyle(.secondary)
        }
        .frame(maxWidth: .infinity, alignment: .leading)
        .padding(16)
        .studioCard()
    }

    private func featureCard(
        title: String,
        detail: String,
        symbol: String,
        tint: Color,
        action: @escaping () -> Void
    ) -> some View {
        Button(action: action) {
            HStack(spacing: 14) {
                Image(systemName: symbol)
                    .font(.title2)
                    .foregroundStyle(tint)
                    .frame(width: 48, height: 48)
                    .background(tint.opacity(0.13), in: RoundedRectangle(cornerRadius: 15))
                VStack(alignment: .leading, spacing: 4) {
                    Text(title).font(.headline).foregroundStyle(.primary)
                    Text(detail).font(.caption).foregroundStyle(.secondary)
                        .multilineTextAlignment(.leading)
                }
                Spacer()
                Image(systemName: "chevron.right").font(.caption.bold()).foregroundStyle(.tertiary)
            }
            .padding(15)
            .studioCard()
        }
        .buttonStyle(.plain)
    }

    private func selectionCard(
        title: String,
        filename: String,
        symbol: String,
        actionTitle: String,
        action: @escaping () -> Void
    ) -> some View {
        HStack(spacing: 13) {
            Image(systemName: symbol)
                .font(.title2)
                .foregroundStyle(.cyan)
                .frame(width: 46, height: 46)
                .background(Color.cyan.opacity(0.12), in: RoundedRectangle(cornerRadius: 14))
            VStack(alignment: .leading, spacing: 4) {
                Text(title).font(.headline)
                Text(filename)
                    .font(.caption)
                    .foregroundStyle(.secondary)
                    .lineLimit(1)
            }
            Spacer(minLength: 4)
            Button(actionTitle, action: action)
                .font(.caption.bold())
                .buttonStyle(.bordered)
        }
        .padding(15)
        .studioCard()
    }

    private var documents: URL {
        FileManager.default.urls(for: .documentDirectory, in: .userDomainMask)[0]
    }

    private func handleImport(_ result: Result<[URL], Error>, purpose: ImportPurpose) {
        do {
            guard let source = try result.get().first else { return }
            switch purpose {
            case .model:
                let destination = documents.appendingPathComponent("ImportedRVCBundle", isDirectory: true)
                try RVCFileImport.copy(from: source, to: destination)
                let assessment = RVCV2ModelImportAssessment.inspect(destination)
                guard assessment.canLoadForInference else {
                    modelURL = nil
                    status = assessment.message
                    return
                }
                modelURL = destination
                status = "モデルを読み込みました。"
            case .sourceAudio, .targetAudio:
                let ext = source.pathExtension.isEmpty ? "audio" : source.pathExtension.lowercased()
                let name = purpose == .targetAudio ? "target-reference.\(ext)" : "input.\(ext)"
                let destination = documents.appendingPathComponent(name)
                try RVCFileImport.copy(from: source, to: destination)
                if purpose == .targetAudio { targetURL = destination }
                else { sourceURL = destination; outputURL = nil }
                status = purpose == .targetAudio ? "参照音声を読み込みました。" : "変換元音声を読み込みました。"
            }
        } catch {
            status = "読み込みエラー: \(error.localizedDescription)"
        }
    }

    @MainActor
    private func convert() async {
        guard runtimeReady, let modelURL, let sourceURL else { return }
        isConverting = true
        status = "音声を変換しています…"
        defer { isConverting = false }
        do {
            let source = try RVCAudioFileIO.readMono(from: sourceURL)
            let bundle = try RVCV2ModelBundle(directory: modelURL)
            let pipeline = try bundle.makeConversionPipeline()
            let converted = try await pipeline.convert(source, semitoneShift: semitoneShift)
            let destination = documents.appendingPathComponent("converted-\(bundle.sampleRate)hz.wav")
            if FileManager.default.fileExists(atPath: destination.path) {
                try FileManager.default.removeItem(at: destination)
            }
            try RVCAudioFileIO.writeWAV(converted, to: destination)
            outputURL = destination
            status = "変換完了。\(String(format: "%.1f", converted.duration))秒の音声を出力しました。"
        } catch {
            status = "変換エラー: \(error.localizedDescription)"
        }
    }

    @MainActor
    private func trainSpeakerAdapter() async {
        guard let modelURL, let sourceURL, let targetURL else { return }
        isTraining = true
        trainingProgress = 0
        status = "特徴量を抽出しています…"
        defer { isTraining = false }
        do {
            let bundle = try RVCV2ModelBundle(directory: modelURL)
            let pipeline = try bundle.makeConversionPipeline()
            let sourceAudio = try RVCAudioFileIO.readMono(from: sourceURL)
            let targetAudio = try RVCAudioFileIO.readMono(from: targetURL)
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
            let count = frames * 768
            let source = try RVCTensor(shape: [1, frames, 768], values: Array(sourceFeatures.values.prefix(count)))
            let target = try RVCTensor(shape: [1, frames, 768], values: Array(targetFeatures.values.prefix(count)))
            let pair = try RVCSpeakerFeatureTrainingPair(source: source, target: target)
            var trainer = try RVCMLXSpeakerFeatureAdapterTrainer()
            let report = try trainer.train(pairs: [pair], epochs: 30, learningRate: 0.001) { step, total, _ in
                Task { @MainActor in trainingProgress = Double(step) / Double(max(total, 1)) }
            }
            try trainer.saveCheckpoint(to: modelURL.appendingPathComponent("speaker_feature_adapter.json"))
            status = "話者適応学習完了。\(report.completedSteps) step / loss \(String(format: "%.5f", report.finalLoss))"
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
            let session = try RVCRealtimeSession(backend: backend) { message in
                Task { @MainActor in status = "リアルタイムエラー: \(message)" }
            }
            try await session.start()
            realtimeSession = session
            isRealtime = true
            status = "リアルタイム変換中です。"
        } catch {
            status = "開始エラー: \(error.localizedDescription)"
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

private struct NativeDocumentPicker: UIViewControllerRepresentable {
    let contentTypes: [UTType]
    let title: String
    let onComplete: (Result<[URL], Error>) -> Void

    func makeCoordinator() -> Coordinator {
        Coordinator(onComplete: onComplete)
    }

    func makeUIViewController(context: Context) -> UIDocumentPickerViewController {
        let picker = UIDocumentPickerViewController(forOpeningContentTypes: contentTypes, asCopy: false)
        picker.delegate = context.coordinator
        picker.allowsMultipleSelection = false
        picker.shouldShowFileExtensions = true
        picker.title = title
        return picker
    }

    func updateUIViewController(_ controller: UIDocumentPickerViewController, context: Context) {}

    final class Coordinator: NSObject, UIDocumentPickerDelegate {
        private let onComplete: (Result<[URL], Error>) -> Void

        init(onComplete: @escaping (Result<[URL], Error>) -> Void) {
            self.onComplete = onComplete
        }

        func documentPicker(_ controller: UIDocumentPickerViewController, didPickDocumentsAt urls: [URL]) {
            onComplete(.success(urls))
        }

        func documentPickerWasCancelled(_ controller: UIDocumentPickerViewController) {
            onComplete(.success([]))
        }
    }
}

private extension View {
    @ViewBuilder
    func studioCard() -> some View {
        if #available(iOS 26.0, *) {
            self
                .background(.ultraThinMaterial, in: RoundedRectangle(cornerRadius: 22, style: .continuous))
                .overlay {
                    RoundedRectangle(cornerRadius: 22, style: .continuous)
                        .strokeBorder(.white.opacity(0.08), lineWidth: 1)
                }
                .glassEffect(.regular, in: RoundedRectangle(cornerRadius: 22, style: .continuous))
        } else {
            self
                .background(.ultraThinMaterial, in: RoundedRectangle(cornerRadius: 22, style: .continuous))
                .overlay {
                    RoundedRectangle(cornerRadius: 22, style: .continuous)
                        .strokeBorder(.white.opacity(0.08), lineWidth: 1)
                }
        }
    }
}
