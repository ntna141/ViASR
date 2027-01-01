import ViASRInference

public struct DictationSession: Sendable {
    let decoder: (any DictationDecoder)?
    let microphone: (any Microphone)?

    private let unloaded: Bool

    init(decoder: (any DictationDecoder)?, microphone: (any Microphone)?, unloaded: Bool = false) {
        self.decoder = decoder
        self.microphone = microphone
        self.unloaded = unloaded
    }

    private var unavailable: any Error {
        unloaded ? TranscriberError.unloaded : AudioError.dictationUnavailable
    }

    public var segments: some AsyncSequence<Segment, any Error> {
        let stream = decoder?.phrases ?? AsyncThrowingStream { $0.finish(throwing: unavailable) }
        return stream.map(Segment.init)
    }

    public var levels: AsyncStream<Float>? {
        microphone?.levels
    }

    public func append(_ samples: [Float], sampleRate: Double) async throws {
        guard let decoder else { throw unavailable }
        guard microphone == nil else { throw AudioError.microphoneActive }
        try await decoder.append(.validated(samples, sampleRate: sampleRate))
    }

    public func finish() async throws -> Transcript {
        guard let decoder else { throw unavailable }
        do {
            try await microphone?.stopAndDrain()
            return try await Transcript(decoder.finish())
        } catch {
            await cancel()
            throw error
        }
    }

    public func cancel() async {
        await microphone?.cancel()
        await decoder?.cancel()
    }
}
