import Testing
import ViASRInference
@testable import ViASR2B

private actor PipelineReader: AudioReader {
    private var reads = 0
    private let readChunk: @Sendable (Int) async throws -> PCM?

    init(_ readChunk: @escaping @Sendable (Int) async throws -> PCM?) {
        self.readChunk = readChunk
    }

    func read() async throws -> PCM? {
        reads += 1
        return try await readChunk(reads)
    }

    var count: Int { reads }
}

private func chunk(_ value: Float) -> PCM {
    PCM([Float](repeating: value, count: AudioWindow.limit + 1), sampleRate: 16000)
}

@Test(.timeLimit(.minutes(1)))
func offlineOverlapsOneWindow() async throws {
    let (started, start) = AsyncStream<Void>.makeStream()
    let (scanned, scan) = AsyncStream<Void>.makeStream()
    let reader = PipelineReader { index in
        switch index {
        case 1: return chunk(0.25)
        case 2:
            for await _ in started {}
            return chunk(0.5)
        default: return nil
        }
    }
    var windows = OfflineWindows(audio: reader) { frame in
        if frame.last == 0.5 { scan.finish() }
        return 0.95
    }
    let phrases = try await windows.transcribe { samples in
        if samples.last == 0.25 {
            start.finish()
            for await _ in scanned {}
            #expect(await reader.count == 2)
            return "first"
        }
        return samples.first == 0.25 ? "second" : "last"
    }
    #expect(phrases.map(\.text) == ["first", "second", "last"])
    #expect(await reader.count == 3)
    for (previous, next) in zip(phrases, phrases.dropFirst()) {
        #expect(previous.range.upperBound == next.range.lowerBound)
    }
    #expect(phrases.last?.range.upperBound == .seconds(Double(2 * (AudioWindow.limit + 1)) / 16000))
}

@Test(.timeLimit(.minutes(1)))
func offlineReadFailureCancelsRecognition() async throws {
    let (started, start) = AsyncStream<Void>.makeStream()
    let reader = PipelineReader { index in
        if index == 1 { return chunk(0.25) }
        for await _ in started {}
        throw ModelError.invalidAudio
    }
    var windows = OfflineWindows(audio: reader) { _ in 0.95 }
    await #expect(throws: ModelError.self) {
        try await windows.transcribe { _ in
            start.finish()
            try await Task.sleep(for: .seconds(5))
            Issue.record("Recognition continued after the input failed")
            return "unexpected"
        }
    }
}

@Test func offlineRecognitionFailureStopsReadAhead() async throws {
    let reader = PipelineReader { index in index <= 4 ? chunk(0.5) : nil }
    var windows = OfflineWindows(audio: reader) { _ in 0.95 }
    await #expect(throws: ModelError.self) {
        try await windows.transcribe { _ in throw ModelError.tokenLimit }
    }
    #expect(await reader.count <= 2)
}
