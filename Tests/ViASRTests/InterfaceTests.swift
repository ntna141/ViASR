import AVFoundation
import Foundation
import Testing
@testable import ViASR
import ViASRInference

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
    func start(
        onPause: Duration?,
        emit: @escaping @Sendable (Phrase) async -> Void,
        interim: (@Sendable (Phrase) async -> Void)?,
        onFailure: @escaping @Sendable (Error) -> Void
    ) -> any DictationDecoder {
        Decoder(pause: onPause, emit: emit)
    }
}

private actor Decoder: DictationDecoder {
    let pause: Duration?
    let emit: @Sendable (Phrase) async -> Void
    private var count = 0

    init(pause: Duration?, emit: @escaping @Sendable (Phrase) async -> Void) {
        self.pause = pause
        self.emit = emit
    }

    func append(_ audio: PCM) {
        count += audio.samples.count
    }

    func cancel() {}

    func finish() async -> [Phrase] {
        let phrase = Phrase(text: "live \(count)", range: .zero ..< (pause ?? .seconds(1)))
        await emit(phrase)
        return [phrase]
    }
}

private func makeTranscriber() -> Transcriber {
    let policies = Policies(offline: Offline(), dictation: Dictation())
    return Transcriber(model: .viASR2B, inference: .ane, initial: policies, idleUnload: nil) {
        Policies(offline: Offline(), dictation: Dictation())
    }
}

private let asr = makeTranscriber()

@Test func filesAndSamplesUseOfflinePolicy() async throws {
    let url = FileManager.default.temporaryDirectory.appending(path: UUID().uuidString + ".wav")
    defer { try? FileManager.default.removeItem(at: url) }
    let format = try #require(AVAudioFormat(standardFormatWithSampleRate: 48000, channels: 2))
    let buffer = try #require(AVAudioPCMBuffer(pcmFormat: format, frameCapacity: 2))
    buffer.frameLength = 2
    let data = try #require(buffer.floatChannelData)
    data[0][0] = 0.5
    data[1][0] = 1
    data[0][1] = -1
    data[1][1] = 1
    let writer = try AVAudioFile(forWriting: url, settings: format.settings)
    try writer.write(from: buffer)
    writer.close()

    let reader = try await FileAudio.open(url)
    let chunk = try #require(try await reader.read())
    #expect(chunk.samples == [0.75, 0])
    #expect(chunk.sampleRate == 48000)
    let file = try await asr.transcribe(url)
    let samples = try await asr.transcribe(chunk.samples, sampleRate: chunk.sampleRate)
    #expect(file == samples)
    #expect(samples.text == "offline 2")
}

@Test func dictationEmitsFinalSegments() async throws {
    let session = asr.dictation(onPause: .milliseconds(500))
    try await session.append([1], sampleRate: 16_000)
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
    await transcriber.unload()
    #expect(await copy.isLoaded == false)
    #expect(await asr.isLoaded)
    #expect(try await copy.transcribe([1], sampleRate: 16000).text == "offline 1")
    #expect(await transcriber.isLoaded)
    try await active.append([1], sampleRate: 16000)
    #expect(try await active.finish().text == "live 1")
}

@Test func finalOnlyLazyLoadAndCancellation() async throws {
    let transcriber = Transcriber(model: .viASR2B, inference: .ane, idleUnload: .milliseconds(30)) {
        Policies(offline: Offline(), dictation: Dictation())
    }
    let session = transcriber.dictation()
    try await session.append([1], sampleRate: 16000)
    try await Task.sleep(for: .milliseconds(80))
    #expect(await transcriber.isLoaded)
    await transcriber.cache.memoryPressure()
    #expect(await transcriber.isLoaded)
    await session.cancel()
    #expect(await transcriber.isLoaded == false)
    await #expect(throws: CancellationError.self) { try await session.finish() }
    await #expect(throws: CancellationError.self) {
        for try await _ in session.segments { Issue.record("Unexpected segment") }
    }
    let reopened = transcriber.dictation(mode: .finalOnly)
    try await reopened.append([1], sampleRate: 16000)
    #expect(try await reopened.finish().text == "live 1")
    await #expect(throws: AudioError.sessionClosed) { try await reopened.finish() }
    await #expect(throws: AudioError.sessionClosed) { try await reopened.append([1], sampleRate: 16000) }
}

@Test(.timeLimit(.minutes(1)))
func finalOnlyUnavailableClosesStream() async throws {
    let transcriber = Transcriber(model: .viASR2B, inference: .ane, idleUnload: nil) {
        Policies(offline: Offline())
    }
    let session = transcriber.dictation()
    await #expect(throws: AudioError.dictationUnavailable) {
        for try await _ in session.segments { Issue.record("Unexpected segment") }
    }
    await #expect(throws: AudioError.dictationUnavailable) { try await session.finish() }
    await transcriber.cache.memoryPressure()
    #expect(await transcriber.isLoaded == false)
}

private struct DelayedDecoder: DictationPolicy, DictationDecoder {
    let started: AsyncStream<Void>.Continuation

    func start(
        onPause: Duration?,
        emit: @escaping @Sendable (Phrase) async -> Void,
        interim: (@Sendable (Phrase) async -> Void)?,
        onFailure: @escaping @Sendable (Error) -> Void
    ) -> any DictationDecoder {
        self
    }

    func append(_ audio: PCM) async throws {
        started.yield()
        try await Task.sleep(for: .seconds(30))
    }

    func cancel() {}

    func finish() -> [Phrase] { [] }
}

@Test(.timeLimit(.minutes(1)))
func finalOnlyCancelsPendingAudio() async throws {
    let (events, started) = AsyncStream<Void>.makeStream()
    let transcriber = Transcriber(model: .viASR2B, inference: .ane, idleUnload: nil) {
        Policies(offline: Offline(), dictation: DelayedDecoder(started: started))
    }
    let session = transcriber.dictation()
    let append = Task { try await session.append([1], sampleRate: 16000) }
    for await _ in events { break }
    await #expect(throws: AudioError.concurrentAppend) {
        try await session.append([1], sampleRate: 16000)
    }
    await transcriber.cache.memoryPressure()
    await session.cancel()
    await #expect(throws: CancellationError.self) { try await append.value }
    #expect(await transcriber.isLoaded == false)
}

@Test(.timeLimit(.minutes(1)))
func cacheReservesSessionBeforeUnload() async throws {
    let transcriber = Transcriber(
        model: .viASR2B, inference: .ane,
        initial: Policies(offline: Offline(), dictation: Dictation()), idleUnload: nil
    ) {
        Policies(offline: Offline())
    }
    let session = transcriber.dictation()
    await transcriber.unload()
    #expect(await transcriber.isLoaded == false)
    try await transcriber.load()
    await transcriber.cache.memoryPressure()
    #expect(await transcriber.isLoaded == false)
    try await session.append([1], sampleRate: 16000)
    #expect(try await session.finish().text == "live 1")
    #expect(await transcriber.isLoaded == false)
}
