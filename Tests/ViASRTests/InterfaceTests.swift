import Foundation
import Testing
@testable import ViASR
import ViASRInference

private struct Audio: AudioIO {
    func open(_ url: URL) async throws -> any AudioReader {
        Samples(PCM([1, 2], sampleRate: 16_000))
    }

    func microphone(into sink: @escaping @Sendable (PCM) async throws -> Void) async throws -> any Microphone {
        Capture(sink: sink)
    }
}

private struct Capture: Microphone {
    let sink: @Sendable (PCM) async throws -> Void
    let levels = AsyncStream<Float> { $0.finish() }

    func stopAndDrain() async throws {
        try await sink(PCM([3], sampleRate: 16_000))
    }

    func cancel() async {}
}

private struct Offline: OfflinePolicy {
    func transcribe(_ audio: any AudioReader) async throws -> [Phrase] {
        var count = 0
        while let chunk = try await audio.read() {
            count += chunk.samples.count
        }
        return [Phrase(text: "offline \(count)", range: .zero ..< .seconds(1))]
    }
}

private struct Dictation: DictationPolicy {
    func start(onPause: Duration?) -> any DictationDecoder {
        Decoder(pause: onPause)
    }
}

private actor Decoder: DictationDecoder {
    let pause: Duration?
    let phrases: AsyncThrowingStream<Phrase, any Error>
    private let output: AsyncThrowingStream<Phrase, any Error>.Continuation
    private var count = 0

    init(pause: Duration?) {
        self.pause = pause
        (phrases, output) = AsyncThrowingStream.makeStream()
    }

    func append(_ audio: PCM) {
        count += audio.samples.count
    }

    func finish() -> [Phrase] {
        let phrase = Phrase(text: "live \(count)", range: .zero ..< (pause ?? .seconds(1)))
        output.yield(phrase)
        output.finish()
        return [phrase]
    }

    func cancel() {
        output.finish(throwing: CancellationError())
    }
}

private func makeTranscriber() -> Transcriber {
    let policies = Policies(offline: Offline(), dictation: Dictation())
    return Transcriber(model: .viASR2B, inference: .ane, audio: Audio(), initial: policies, idleUnload: nil) {
        Policies(offline: Offline(), dictation: Dictation())
    }
}

private let asr = makeTranscriber()

@Test func filesAndSamplesUseOfflinePolicy() async throws {
    let file = try await asr.transcribe(URL(filePath: "sample.wav"))
    let samples = try await asr.transcribe([1, 2], sampleRate: 16_000)
    #expect(file == samples)
    #expect(samples.text == "offline 2")
}

@Test func microphoneDrainsBeforeDecoding() async throws {
    let session = try await asr.record(onPause: .milliseconds(500))
    await #expect(throws: AudioError.microphoneActive) {
        try await session.append([1], sampleRate: 16_000)
    }
    let result = try await session.finish()
    #expect(result.text == "live 1")
    #expect(result.segments.first?.range.upperBound == .milliseconds(500))
    var segments = [Segment]()
    for try await segment in session.segments {
        segments.append(segment)
    }
    #expect(segments == result.segments)
}

@Test func suppliedAudioHasIndependentSessions() async throws {
    let first = asr.dictation()
    let second = asr.dictation()
    await #expect(throws: AudioError.invalidSampleRate) {
        try await first.append([1], sampleRate: .nan)
    }
    try await first.append([1, 2], sampleRate: 16_000)
    await second.cancel()
    let result = try await first.finish()
    #expect(result.text == "live 2")
}

@Test func unloadingReleasesOnlyOneHandle() async throws {
    let transcriber = makeTranscriber()
    let copy = transcriber
    let active = transcriber.dictation()
    transcriber.unload()
    #expect(!copy.isLoaded)
    #expect(asr.isLoaded)
    #expect(try await copy.transcribe([1], sampleRate: 16000).text == "offline 1")
    #expect(transcriber.isLoaded)
    try await active.append([1], sampleRate: 16000)
    #expect(try await active.finish().text == "live 1")
}
