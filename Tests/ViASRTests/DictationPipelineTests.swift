import Synchronization
import Testing
@testable import ViASR
@testable import ViASR2B
import ViASRInference

private func phrase(_ value: Float) -> [Float] {
    [Float](repeating: value, count: 512) + [Float](repeating: 0, count: 512)
}

private struct Policy: OfflinePolicy, DictationPolicy {
    let detect: @Sendable (ArraySlice<Float>) -> Float
    let recognize: @Sendable (ArraySlice<Float>) async throws -> String

    func transcribe(_ audio: any AudioReader) async throws -> [Phrase] {
        Issue.record("Unexpected offline call")
        return []
    }

    func start(
        onPause: Duration?,
        emit: @escaping @Sendable (Phrase) async -> Void,
        interim: (@Sendable (Phrase) async -> Void)?,
        onFailure: @escaping @Sendable (Error) -> Void
    ) -> any DictationDecoder {
        PhraseDecoder(
            onPause: onPause, detect: detect, emit: emit, interim: interim,
            onFailure: onFailure
        ) { samples, _ in
            try await Hypothesis(text: recognize(samples), ids: [], passes: 1)
        }
    }

    func transcriber() -> Transcriber {
        Transcriber(model: .viASR2B, inference: .ane, idleUnload: nil) {
            Policies(offline: self, dictation: self)
        }
    }
}

@Test(.timeLimit(.minutes(1)))
func dictationOverlapsRecognition() async throws {
    let (started, start) = AsyncStream<Void>.makeStream()
    let (release, resume) = AsyncStream<Void>.makeStream()
    defer { resume.finish() }
    let frames = Mutex(0)
    let calls = Mutex([Float]())
    let policy = Policy { frame in
        frames.withLock { $0 += 1 }
        return frame.first == 0 ? 0 : 1
    } recognize: { samples in
        let value = try #require(samples.first)
        calls.withLock { $0.append(value) }
        if value == 0.25 {
            start.finish()
            for await _ in release {}
        }
        return String(value)
    }
    let asr = policy.transcriber()
    let session = asr.dictation(onPause: .milliseconds(32))
    try await session.append(phrase(0.25), sampleRate: 16000)
    for await _ in started {}
    try await session.append(phrase(0.5), sampleRate: 16000)
    #expect(frames.withLock { $0 } == 4)
    #expect(calls.withLock { $0 } == [0.25])
    try await session.append([Float](repeating: 0.75, count: 512), sampleRate: 16000)
    await asr.cache.memoryPressure()
    #expect(await asr.isLoaded)
    resume.finish()
    let result = try await session.finish()
    var emitted = [Segment]()
    for try await segment in session.segments { emitted.append(segment) }
    #expect(await asr.isLoaded == false)
    #expect(calls.withLock { $0 } == [0.25, 0.5, 0.75])
    #expect(emitted == result.segments)
    #expect(result.text == "0.25 0.5 0.75")
    #expect(emitted.map(\.range) == [
        .zero ..< .milliseconds(64), .milliseconds(64) ..< .milliseconds(128),
        .milliseconds(128) ..< .milliseconds(160)
    ])
}

@Test(.timeLimit(.minutes(1)))
func dictationBackpressureAndCancel() async throws {
    let (started, start) = AsyncStream<Void>.makeStream()
    let (full, signal) = AsyncStream<Void>.makeStream()
    let frames = Mutex(0)
    let calls = Mutex(0)
    let policy = Policy { frame in
        if frames.withLock({ $0 += 1; return $0 }) == 6 { signal.finish() }
        return frame.first == 0 ? 0 : 1
    } recognize: { _ in
        calls.withLock { $0 += 1 }
        start.finish()
        try await Task.sleep(for: .seconds(10))
        Issue.record("Active recognition was not cancelled")
        return "unexpected"
    }
    let session = policy.transcriber().dictation(onPause: .milliseconds(32))
    try await session.append(phrase(0.25), sampleRate: 16000)
    for await _ in started {}
    try await session.append(phrase(0.5), sampleRate: 16000)
    let blocked = Task {
        try await session.append(phrase(0.75) + phrase(1), sampleRate: 16000)
    }
    for await _ in full {}
    await session.cancel()
    await #expect(throws: CancellationError.self) { try await blocked.value }
    await #expect(throws: CancellationError.self) {
        for try await _ in session.segments { Issue.record("Unexpected segment") }
    }
    #expect(frames.withLock { $0 } == 6)
    #expect(calls.withLock { $0 } == 1)
}

@Test(.timeLimit(.minutes(1)))
func dictationReportsRecognitionFailureWithoutMoreAudio() async throws {
    let (release, resume) = AsyncStream<Void>.makeStream()
    let policy = Policy { $0.first == 0 ? 0 : 1 } recognize: { _ in
        for await _ in release {}
        throw ModelError.tokenLimit
    }
    let asr = policy.transcriber()
    let session = asr.dictation(onPause: .milliseconds(32))
    try await session.append(phrase(0.25), sampleRate: 16000)
    await asr.cache.memoryPressure()
    resume.finish()
    await #expect(throws: ModelError.self) {
        for try await _ in session.segments { Issue.record("Unexpected segment") }
    }
    #expect(await asr.isLoaded == false)
    await #expect(throws: ModelError.self) { try await session.finish() }
}

@Test(.timeLimit(.minutes(1)), arguments: [false, true])
func sessionFinishDuringAppend(cancel: Bool) async throws {
    let (blocked, signal) = AsyncStream<Void>.makeStream()
    let (gate, release) = AsyncStream<Void>.makeStream()
    defer { release.finish() }
    let policy = Policy { frame in
        if frame.first == 0.75 { signal.finish() }
        return frame.first == 0 ? 0 : 1
    } recognize: { samples in
        if samples.first == 0.25 {
            for await _ in gate {}
        }
        return String(try #require(samples.first))
    }
    let asr = policy.transcriber()
    let session = asr.dictation(onPause: .milliseconds(32))
    let append = Task {
        try await session.append(phrase(0.25) + phrase(0.5) + phrase(0.75), sampleRate: 16000)
    }
    for await _ in blocked {}
    await asr.cache.memoryPressure()
    let finish = Task { try await session.finish() }
    while true {
        try Task.checkCancellation()
        do {
            try await session.append([], sampleRate: 16000)
            Issue.record("Accepted audio during finish")
            break
        } catch AudioError.concurrentAppend {
            await Task.yield()
        } catch AudioError.sessionClosed {
            break
        }
    }
    await #expect(throws: AudioError.sessionClosed) { try await session.finish() }
    #expect(await asr.isLoaded)
    if cancel {
        finish.cancel()
        await #expect(throws: CancellationError.self) { try await finish.value }
        await #expect(throws: CancellationError.self) { try await append.value }
        await #expect(throws: CancellationError.self) { try await session.finish() }
    } else {
        release.finish()
        try await append.value
        #expect(try await finish.value.text == "0.25 0.5 0.75")
        await #expect(throws: AudioError.sessionClosed) { try await session.finish() }
    }
    #expect(await asr.isLoaded == false)
}

@Test(.timeLimit(.minutes(1)))
func interimRevisesOnlyTheActivePhrase() async throws {
    let voice = [Float](repeating: 0.5, count: 16384)
    let policy = Policy { $0.first == 0 ? 0 : 1 } recognize: { samples in
        switch samples.count {
        case 16384: "I want"
        case 24576: "I wanted to"
        default: "I wanted to go."
        }
    }
    let session = policy.transcriber().dictation(mode: .interim, onPause: .milliseconds(32))
    var events = session.events.makeAsyncIterator()
    try await session.append(voice, sampleRate: 16000)
    guard case .interim(let first) = try await events.next() else {
        Issue.record("Missing first preview")
        return
    }
    #expect(first.text == "I want")
    #expect(first.range == .zero ..< .milliseconds(1024))
    try await session.append(Array(voice.prefix(8192)), sampleRate: 16000)
    guard case .interim(let revised) = try await events.next() else {
        Issue.record("Missing revision")
        return
    }
    #expect(revised.text == "I wanted to")
    #expect(revised.range == .zero ..< .milliseconds(1536))
    try await session.append([Float](repeating: 0, count: 512), sampleRate: 16000)
    guard case .final(let committed) = try await events.next() else {
        Issue.record("Missing final phrase")
        return
    }
    #expect(committed.text == "I wanted to go.")
    try await session.append(voice, sampleRate: 16000)
    guard case .interim(let next) = try await events.next() else {
        Issue.record("Missing second phrase")
        return
    }
    #expect(next.range.lowerBound == committed.range.upperBound)
    let result = try await session.finish()
    #expect(result.segments == [committed, next])
    #expect(try await events.next() == .final(next))
    #expect(try await events.next() == nil)
    var emitted = [Segment]()
    for try await segment in session.segments { emitted.append(segment) }
    #expect(emitted == result.segments)
}

@Test(.timeLimit(.minutes(1)), arguments: [true, false])
func interimCancelsObsoleteRecognition(cancel: Bool) async throws {
    let (started, start) = AsyncStream<Void>.makeStream()
    let calls = Mutex([Int]())
    let policy = Policy { $0.first == 0 ? 0 : 1 } recognize: { samples in
        calls.withLock { $0.append(samples.count) }
        if samples.count == 16384 {
            start.finish()
            try? await Task.sleep(for: .seconds(20))
            #expect(Task.isCancelled)
            return "stale"
        }
        return "final"
    }
    let session = policy.transcriber().dictation(mode: .interim, onPause: .milliseconds(32))
    try await session.append([Float](repeating: 1, count: 16384), sampleRate: 16000)
    for await _ in started {}
    if cancel {
        await session.cancel()
        await #expect(throws: CancellationError.self) {
            for try await _ in session.events { Issue.record("Unexpected event") }
        }
        #expect(calls.withLock { $0 } == [16384])
    } else {
        try await session.append([Float](repeating: 0, count: 512), sampleRate: 16000)
        let result = try await session.finish()
        #expect(result.text == "final")
        #expect(calls.withLock { $0 } == [16384, 16896])
        var events = [DictationEvent]()
        for try await event in session.events { events.append(event) }
        #expect(events == result.segments.map(DictationEvent.final))
    }
}

@Test(.timeLimit(.minutes(1)))
func interimSkipsQueuedSnapshotsAndRetriesAfterPreviewFailure() async throws {
    let (started, start) = AsyncStream<Void>.makeStream()
    let (release, resume) = AsyncStream<Void>.makeStream()
    defer { resume.finish() }
    let calls = Mutex([Int]())
    let policy = Policy { _ in 1 } recognize: { samples in
        calls.withLock { $0.append(samples.count) }
        if samples.count == 16384 {
            start.finish()
            for await _ in release {}
            throw ModelError.tokenLimit
        }
        return String(samples.count)
    }
    let session = policy.transcriber().dictation(mode: .interim)
    let voice = [Float](repeating: 1, count: 16384)
    try await session.append(voice, sampleRate: 16000)
    for await _ in started {}
    for _ in 0..<3 { try await session.append(voice, sampleRate: 16000) }
    resume.finish()
    var events = session.events.makeAsyncIterator()
    guard case .interim(let latest) = try await events.next() else {
        Issue.record("Missing latest preview")
        return
    }
    #expect(latest.text == "65536")
    #expect(try await session.finish().segments == [latest])
    #expect(calls.withLock { $0 } == [16384, 65536])
}

@Test func interimSlowReaderKeepsAllFinals() async throws {
    let output = DictationOutput()
    var events = output.events.makeAsyncIterator()
    let first = Phrase(text: "one", range: .zero ..< .seconds(2))
    let second = Phrase(text: "two", range: .seconds(2) ..< .seconds(4))
    await output.revise(Phrase(text: "won", range: .zero ..< .seconds(1)))
    await output.commit(first)
    await output.revise(Phrase(text: "to", range: .seconds(2) ..< .seconds(3)))
    await output.revise(second)
    #expect(try await events.next() == .final(Segment(first)))
    #expect(try await events.next() == .interim(Segment(second)))
    await output.commit(second)
    await output.finish(throwing: nil)
    #expect(try await events.next() == .final(Segment(second)))
    #expect(try await events.next() == nil)
}

@Test(.timeLimit(.minutes(1)))
func interimOutputDropsPendingPreviewOnFailure() async throws {
    let output = DictationOutput()
    let first = Phrase(text: "one", range: .zero ..< .seconds(1))
    await output.commit(first)
    await output.revise(Phrase(text: "two", range: .seconds(1) ..< .seconds(2)))
    await output.finish(throwing: CancellationError())

    var events = output.events.makeAsyncIterator()
    var segments = output.segments.makeAsyncIterator()
    #expect(try await events.next() == .final(Segment(first)))
    #expect(try await segments.next() == Segment(first))
    await #expect(throws: CancellationError.self) { try await events.next() }
    await #expect(throws: CancellationError.self) { try await segments.next() }
}

@Test(.timeLimit(.minutes(1)))
func interimClearsPreviewIfFinalIsEmpty() async throws {
    let policy = Policy { $0.first == 0 ? 0 : 1 } recognize: { samples in
        samples.last == 0 ? "" : "temporary"
    }
    let session = policy.transcriber().dictation(mode: .interim)
    var events = session.events.makeAsyncIterator()
    try await session.append([Float](repeating: 1, count: 16384), sampleRate: 16000)
    guard case .interim(let first) = try await events.next() else {
        Issue.record("Missing preview")
        return
    }
    #expect(first.text == "temporary")
    try await session.append([Float](repeating: 0, count: 512), sampleRate: 16000)
    #expect(try await session.finish().segments.isEmpty)
    guard case .interim(let cleared) = try await events.next() else {
        Issue.record("Preview was not cleared")
        return
    }
    #expect(cleared.text.isEmpty)
    #expect(try await events.next() == nil)
}

@Test(.timeLimit(.minutes(1)))
func interimSkipsSilenceAndFinalOnlySkipsPreviews() async throws {
    let calls = Mutex([Int]())
    let policy = Policy { $0.first == 0 ? 0 : 1 } recognize: { samples in
        calls.withLock { $0.append(samples.count) }
        return "phrase"
    }
    let asr = policy.transcriber()
    let silent = asr.dictation(mode: .interim)
    try await silent.append([Float](repeating: 0, count: 32768), sampleRate: 16000)
    #expect(try await silent.finish().segments.isEmpty)
    for try await _ in silent.events { Issue.record("Unexpected event during silence") }

    let session = asr.dictation()
    try await session.append([Float](repeating: 1, count: 16384), sampleRate: 16000)
    try await session.append([Float](repeating: 1, count: 16384), sampleRate: 16000)
    let result = try await session.finish()
    #expect(calls.withLock { $0 } == [32768])
    var events = [DictationEvent]()
    for try await event in session.events { events.append(event) }
    #expect(events == result.segments.map(DictationEvent.final))
}

@Test(.timeLimit(.minutes(1)))
func pausePreviewReusesResultOnCommitAndExtendsOnResumedSpeech() async throws {
    let calls = Mutex([Int]())
    let policy = Policy { $0.first == 0 ? 0 : 1 } recognize: { samples in
        calls.withLock { $0.append(samples.count) }
        return String(samples.count)
    }
    let session = policy.transcriber().dictation(mode: .interim)
    var events = session.events.makeAsyncIterator()
    let shortVoice = [Float](repeating: 1, count: 5120)
    let pausePreview = [Float](repeating: 0, count: 6144)
    try await session.append(shortVoice + pausePreview, sampleRate: 16000)
    guard case .interim(let paused) = try await events.next() else {
        Issue.record("Expected pause preview for short phrase")
        return
    }
    #expect(paused.text == "11264")
    #expect(paused.range == .zero ..< .milliseconds(704))
    try await session.append([Float](repeating: 0, count: 16384), sampleRate: 16000)
    try await session.append(shortVoice + pausePreview, sampleRate: 16000)
    guard case .interim(let extended) = try await events.next() else {
        Issue.record("Expected revised preview after resumed speech")
        return
    }
    #expect(extended.text == "38912")
    #expect(extended.range == .zero ..< .milliseconds(2432))
    try await session.append([Float](repeating: 0, count: 90112), sampleRate: 16000)
    guard case .final(let committed) = try await events.next() else {
        Issue.record("Expected committed phrase after default pause")
        return
    }
    #expect(committed == extended)
    let result = try await session.finish()
    #expect(result.segments == [committed])
    #expect(calls.withLock { $0 } == [11264, 38912])
}

@Test(.timeLimit(.minutes(1)), arguments: [false, true])
func inFlightPausePreviewAdoptedOnFinish(previewFails: Bool) async throws {
    let (started, start) = AsyncStream<Void>.makeStream()
    let (release, resume) = AsyncStream<Void>.makeStream()
    defer { resume.finish() }
    let calls = Mutex([Int]())
    let policy = Policy { $0.first == 0 ? 0 : 1 } recognize: { samples in
        let attempt = calls.withLock {
            $0.append(samples.count)
            return $0.count
        }
        if attempt == 1 {
            start.finish()
            for await _ in release {}
            if previewFails { throw ModelError.tokenLimit }
            return "adopted"
        }
        throw ModelError.tokenLimit
    }
    let session = policy.transcriber().dictation(mode: .interim)
    try await session.append(
        [Float](repeating: 1, count: 5120) + [Float](repeating: 0, count: 6144),
        sampleRate: 16000
    )
    for await _ in started {}
    let finish = Task { try await session.finish() }
    await Task.yield()
    resume.finish()
    if previewFails {
        await #expect(throws: ModelError.self) { try await finish.value }
        #expect(calls.withLock { $0 } == [11264, 11264])
    } else {
        let result = try await finish.value
        #expect(result.text == "adopted")
        #expect(calls.withLock { $0 } == [11264])
    }
}

@Test(.timeLimit(.minutes(1)))
func interimCapsPreviewToShortWindowAndCommitsFullPhrase() async throws {
    let calls = Mutex([(count: Int, draft: [Int])]())
    let (stream, sink) = AsyncStream<Phrase>.makeStream()
    let tracked = PhraseDecoder(
        onPause: nil, detect: { $0.first == 0 ? 0 : 1 },
        emit: { _ in }, interim: { sink.yield($0) }
    ) { samples, draft in
        let index = calls.withLock {
            $0.append((samples.count, draft))
            return $0.count
        }
        return Hypothesis(text: "t\(index)", ids: [index], passes: 1)
    }
    var interims = stream.makeAsyncIterator()

    let firstHalf = [Float](repeating: 1, count: 119_808)
    let briefPause = [Float](repeating: 0, count: 6144)
    let secondHalf = [Float](repeating: 1, count: 59_904)

    try await tracked.append(PCM(firstHalf + briefPause, sampleRate: 16000))
    let firstPreview = try #require(await interims.next())
    #expect(firstPreview.text == "t1")
    #expect(firstPreview.range == .zero ..< .milliseconds(7872))

    try await tracked.append(PCM(secondHalf, sampleRate: 16000))
    let rolledPreview = try #require(await interims.next())
    #expect(rolledPreview.text == "t1 t2")
    #expect(rolledPreview.range == .zero ..< .milliseconds(11616))

    let finals = try await tracked.finish()
    #expect(finals.count == 1)
    #expect(finals.first?.text == "t3")
    #expect(finals.first?.range == Duration.zero ..< .milliseconds(11616))

    let recorded = calls.withLock { $0 }
    #expect(recorded.count == 3)
    #expect(recorded[0].count == 125_952 && recorded[0].draft == [])
    #expect(recorded[1].count == 59_904 && recorded[1].draft == [])
    #expect(recorded[1].count <= SpeechBuffer.previewLimit)
    #expect(recorded[2].count == 185_856 && recorded[2].draft == [])
}

@Test(.timeLimit(.minutes(1)))
func interimRollsWithoutPauseWhenSpeechExceedsShortWindow() async throws {
    let calls = Mutex([Int]())
    let (stream, sink) = AsyncStream<Phrase>.makeStream()
    let decoder = PhraseDecoder(
        onPause: nil, detect: { _ in 1 },
        emit: { _ in }, interim: { sink.yield($0) }
    ) { samples, _ in
        let index = calls.withLock {
            $0.append(samples.count)
            return $0.count
        }
        return Hypothesis(text: "w\(index)", ids: [index], passes: 1)
    }
    var interims = stream.makeAsyncIterator()

    try await decoder.append(PCM([Float](repeating: 1, count: 159_744), sampleRate: 16000))
    let first = try #require(await interims.next())
    #expect(first.text == "w1")

    try await decoder.append(PCM([Float](repeating: 1, count: 16_384), sampleRate: 16000))
    let second = try #require(await interims.next())
    #expect(second.text == "w1 w2")
    #expect(second.range == .zero ..< .milliseconds(11008))

    let finals = try await decoder.finish()
    #expect(finals.first?.text == "w3")
    #expect(calls.withLock { $0 } == [159_744, 16_384, 176_128])
}
