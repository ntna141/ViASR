import Foundation
import ViASRInference

public enum TranscriberError: Error, Equatable {
    case unloaded
    case notInstalled
}

public struct Transcriber: Sendable {
    public let model: Model
    public let inference: Inference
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
        model: Model, inference: Inference,
        initial: Policies? = nil, idleUnload: Duration?,
        load: @escaping @Sendable () async throws -> Policies
    ) {
        self.model = model
        self.inference = inference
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

    public var isLoaded: Bool {
        get async { await cache.policies != nil }
    }

    public func load() async throws {
        try await cache.use { _ in }
    }

    public func unload() async {
        await cache.unload()
    }

    public static func transcribe(_ url: URL) async throws -> Transcript {
        try await shared.transcribe(url)
    }

    public static func transcribe(_ samples: [Float], sampleRate: Double) async throws -> Transcript {
        try await shared.transcribe(samples, sampleRate: sampleRate)
    }

    public func transcribe(_ url: URL) async throws -> Transcript {
        try await transcribe(FileAudio.open(url))
    }

    public func transcribe(_ samples: [Float], sampleRate: Double) async throws -> Transcript {
        try await transcribe(Samples(.validated(samples, sampleRate: sampleRate)))
    }

    private func transcribe(_ reader: any AudioReader) async throws -> Transcript {
        try await cache.use { policies in
            try await Transcript(policies.offline.transcribe(reader))
        }
    }

    public func dictation(mode: DictationMode = .finalOnly, onPause: Duration? = nil) -> DictationSession {
        DictationSession(session: Session(cache: cache, mode: mode, onPause: onPause))
    }
}
