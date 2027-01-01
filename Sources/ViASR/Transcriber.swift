import Foundation
import ViASRInference

public enum TranscriberError: Error, Equatable {
    case unloaded
    case notInstalled
}

public struct Transcriber: Sendable {
    public let model: Model
    public let inference: Inference
    private let audio: any AudioIO
    let cache: EngineCache

    public static let shared = Transcriber()

    public init(
        model: Model = .viASR2B, inference: Inference = .automatic, idleUnload: Duration? = .seconds(60)
    ) {
        let selection = ModelRegistry.resolve(model, inference)
        self.init(model: model, inference: selection.inference, idleUnload: idleUnload) {
            try await selection.provider.load()
        }
    }

    init(
        model: Model, inference: Inference, audio: any AudioIO = FileAudio(),
        initial: Policies? = nil, idleUnload: Duration?,
        load: @escaping @Sendable () async throws -> Policies
    ) {
        self.model = model
        self.inference = inference
        self.audio = audio
        cache = EngineCache(initial: initial, idleUnload: idleUnload, load: load)
    }

    @concurrent public static func isInstalled(
        model: Model = .viASR2B, inference: Inference = .automatic
    ) async throws -> Bool {
        try await ModelRegistry.resolve(model, inference).provider.isInstalled()
    }

    @concurrent public static func download(
        model: Model = .viASR2B, inference: Inference = .automatic
    ) async throws {
        try await ModelRegistry.resolve(model, inference).provider.download()
    }

    @concurrent public static func load(
        model: Model = .viASR2B, inference: Inference = .automatic, idleUnload: Duration? = .seconds(60)
    ) async throws -> Self {
        let transcriber = Self(model: model, inference: inference, idleUnload: idleUnload)
        try await transcriber.load()
        return transcriber
    }

    @concurrent public static func loadIfInstalled(
        model: Model = .viASR2B, inference: Inference = .automatic, idleUnload: Duration? = .seconds(60)
    ) async throws -> Self? {
        let selection = ModelRegistry.resolve(model, inference)
        guard let policies = try await selection.provider.loadIfInstalled() else { return nil }
        return Self(model: model, inference: selection.inference, initial: policies, idleUnload: idleUnload) {
            guard let local = try await selection.provider.loadIfInstalled() else { throw TranscriberError.notInstalled }
            return local
        }
    }

    @concurrent public static func load(
        from directory: URL, model: Model = .viASR2B, inference: Inference = .automatic,
        idleUnload: Duration? = .seconds(60)
    ) async throws -> Self {
        let selection = ModelRegistry.resolve(model, inference)
        let transcriber = Self(model: model, inference: selection.inference, idleUnload: idleUnload) {
            try await selection.provider.load(from: directory)
        }
        try await transcriber.load()
        return transcriber
    }

    var policies: Policies? { cache.policies }

    public var isLoaded: Bool { policies != nil }

    public func load() async throws {
        try await cache.use { _ in }
    }

    public func unload() {
        cache.unload()
    }

    public static func transcribe(_ url: URL) async throws -> Transcript {
        try await shared.transcribe(url)
    }

    public static func transcribe(_ samples: [Float], sampleRate: Double) async throws -> Transcript {
        try await shared.transcribe(samples, sampleRate: sampleRate)
    }

    public func transcribe(_ url: URL) async throws -> Transcript {
        try await transcribe(audio.open(url))
    }

    public func transcribe(_ samples: [Float], sampleRate: Double) async throws -> Transcript {
        try await transcribe(Samples(.validated(samples, sampleRate: sampleRate)))
    }

    private func transcribe(_ reader: any AudioReader) async throws -> Transcript {
        try await cache.use { policies in
            try await Transcript(policies.offline.transcribe(reader))
        }
    }

    public func record(onPause: Duration? = nil) async throws -> DictationSession {
        guard let dictationPolicy = policies?.dictation else { throw AudioError.dictationUnavailable }
        let decoder = dictationPolicy.start(onPause: onPause)
        do {
            let microphone = try await audio.microphone(into: decoder.append)
            return DictationSession(decoder: decoder, microphone: microphone)
        } catch {
            await decoder.cancel()
            throw error
        }
    }

    public func dictation(onPause: Duration? = nil) -> DictationSession {
        guard let policies else { return DictationSession(decoder: nil, microphone: nil, unloaded: true) }
        return DictationSession(decoder: policies.dictation?.start(onPause: onPause), microphone: nil)
    }
}
