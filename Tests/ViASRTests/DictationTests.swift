import Foundation
import Synchronization
import Testing
@testable import ViASR
@testable import ViASR2B
import ViASRInference

private func countingDecoder(pause: Duration? = nil) -> PhraseDecoder {
    PhraseDecoder(onPause: pause, detect: { frame in
        frame.contains { abs($0) > 0.001 } ? 1 : 0
    }, emit: { _ in }) { samples, _ in Hypothesis(text: String(samples.count), ids: [], passes: 1) }
}

@Test func finalOnlyPauseAndTail() async throws {
    let decoder = countingDecoder()
    let voice = [Float](repeating: 0.1, count: 16384)
    let shortPause = [Float](repeating: 0, count: 11264)
    let commitPause = [Float](repeating: 0, count: 96256)
    let audio = voice + shortPause + voice + commitPause + voice
    for i in stride(from: 0, to: audio.count, by: 317) {
        try await decoder.append(PCM(Array(audio[i...].prefix(317)), sampleRate: 16000))
    }
    let result = try await decoder.finish()
    #expect(result.map(\.text) == ["50176", "16384"])
    #expect(result.map(\.range) == [
        .zero ..< .milliseconds(3136),
        .milliseconds(8768) ..< .milliseconds(9792)
    ])
}

@Test func explicitShortPauseDoesNotTrimBelowThreshold() async throws {
    let decoder = countingDecoder(pause: .milliseconds(384))
    let voice = [Float](repeating: 0.1, count: 16384)
    let silence = [Float](repeating: 0, count: 6144)
    let audio = voice + silence + voice
    try await decoder.append(PCM(audio, sampleRate: 16000))
    let result = try await decoder.finish()
    #expect(result.map(\.text) == ["22528", "16384"])
    #expect(result.map(\.range) == [.zero ..< .milliseconds(1408), .milliseconds(1408) ..< .milliseconds(2432)])
}

@Test func finalOnlyIgnoresSilenceAndPreservesTime() async throws {
    let decoder = countingDecoder(pause: .milliseconds(200))
    let silence = [Float](repeating: 0.0001, count: 16000)
    for _ in 0..<96 {
        try await decoder.append(PCM(silence, sampleRate: 16000))
    }
    try await decoder.append(PCM([Float](repeating: 0.1, count: 16384) + silence, sampleRate: 16000))
    let result = try await decoder.finish()
    #expect(result.map(\.text) == ["23168"])
    #expect(result.first?.range == .milliseconds(95800) ..< .milliseconds(97248))
}

@Test func finalOnlyContinuousSpeech() async throws {
    let processed = Mutex(0)
    let decoder = PhraseDecoder(onPause: nil, detect: { frame in
        processed.withLock { $0 += frame.count }
        return frame.first == 0.01 ? 0.1 : 1
    }, emit: { _ in }) { samples, _ in Hypothesis(text: String(samples.count), ids: [], passes: 1) }
    var audio = [Float](repeating: 0.1, count: 36 * 16000)
    audio.replaceSubrange(512000..<513600, with: repeatElement(0.01, count: 1600))
    try await decoder.append(PCM(audio, sampleRate: 16000))
    let result = try await decoder.finish()
    #expect(processed.withLock { $0 } == audio.count)
    #expect(result.map(\.text) == ["513024", "62976"])
    #expect(result.map(\.range) == [.zero ..< .milliseconds(32064), .milliseconds(32064) ..< .seconds(36)])
}

@Test func finalOnlyResamplesContinuously() async throws {
    let decoder = countingDecoder()
    let chunk = (0..<4410).map { sin(Float($0) * 0.05) }
    for _ in 0..<10 { try await decoder.append(PCM(chunk, sampleRate: 44100)) }
    let result = try await decoder.finish()
    let count = try #require(result.first.flatMap { Int($0.text) })
    #expect(abs(count - 16000) <= 1)
}

@Test func finalOnlyRejectsInvalidAudio() async throws {
    let decoder = countingDecoder()
    try await decoder.append(PCM([1], sampleRate: 16000))
    await #expect(throws: ModelError.self) {
        try await decoder.append(PCM([1], sampleRate: 48000))
    }
    await #expect(throws: ModelError.self) {
        try await decoder.append(PCM([.nan], sampleRate: 16000))
    }
}

@Test(.enabled(if: ProcessInfo.processInfo.environment["VIASR_MODEL"] != nil
    && ProcessInfo.processInfo.environment["VIASR_AUDIO"] != nil), .timeLimit(.minutes(2)))
func finalOnlyModel() async throws {
    let env = ProcessInfo.processInfo.environment
    let model = URL(filePath: try #require(env["VIASR_MODEL"]))
    let directory = URL(filePath: try #require(env["VIASR_AUDIO"]))
    let asr = try await Transcriber.load(from: model)
    let session = asr.dictation(mode: .finalOnly)
    var segments = session.segments.makeAsyncIterator()
    func feed(_ name: String, into target: DictationSession) async throws {
        let reader = try await FileAudio.open(directory.appending(path: name + ".wav"))
        while let chunk = try await reader.read() {
            try await target.append(chunk.samples, sampleRate: chunk.sampleRate)
        }
    }
    try await feed("weather", into: session)
    try await session.append([Float](repeating: 0, count: 97000), sampleRate: 16000)
    let first = try await segments.next()
    #expect(first?.text == "Tomorrow will be sunny in the morning with clouds and light rain arriving in the evening.")
    await asr.cache.memoryPressure()
    #expect(await asr.isLoaded)
    try await feed("dentist", into: session)
    let result = try await session.finish()
    #expect(await asr.isLoaded == false)
    #expect(result.segments.count == 2)
    #expect(first == result.segments.first)
    let last = try await segments.next()
    #expect(last?.text == "Reminder: Your appointment with the dentist is on Tuesday at 3 in the afternoon. Please bring your insurance card.")
    #expect(last == result.segments.last)
    #expect(try await segments.next() == nil)
    let silent = asr.dictation()
    try await silent.append([Float](repeating: 0.1, count: 16000), sampleRate: 16000)
    try await silent.append([Float](repeating: 0, count: 97000), sampleRate: 16000)
    #expect(try await silent.finish().segments.isEmpty)
    #expect(await asr.isLoaded)

    let continuous = asr.dictation(onPause: .milliseconds(700))
    for name in ["weather", "dentist"] {
        try await feed(name, into: continuous)
        try await continuous.append([Float](repeating: 0, count: 16000), sampleRate: 16000)
    }
    try await feed("weather", into: continuous)
    let combined = try await continuous.finish()
    let weather = try #require(first).text
    let expected = result.segments.map(\.text) + [weather]
    #expect(combined.segments.map(\.text) == expected)
    var emitted = [Segment]()
    for try await segment in continuous.segments { emitted.append(segment) }
    #expect(emitted == combined.segments)
}

@Test(.enabled(if: ProcessInfo.processInfo.environment["VIASR_MODEL"] != nil
    && ProcessInfo.processInfo.environment["VIASR_AUDIO"] != nil), .timeLimit(.minutes(2)))
func interimModelMatchesFinalOnly() async throws {
    let env = ProcessInfo.processInfo.environment
    let asr = try await Transcriber.load(from: URL(filePath: try #require(env["VIASR_MODEL"])))
    let directory = URL(filePath: try #require(env["VIASR_AUDIO"]))
    let reader = try await FileAudio.open(directory.appending(path: "weather.wav"))
    let first = try #require(try await reader.read())
    let live = asr.dictation(mode: .interim)
    let baseline = asr.dictation()
    var events = live.events.makeAsyncIterator()
    try await live.append(first.samples, sampleRate: first.sampleRate)
    guard case .interim(let preview) = try await events.next() else {
        Issue.record("Expected a preview before the end of the recording")
        return
    }
    #expect(!preview.text.isEmpty)
    try await baseline.append(first.samples, sampleRate: first.sampleRate)
    while let chunk = try await reader.read() {
        try await live.append(chunk.samples, sampleRate: chunk.sampleRate)
        try await baseline.append(chunk.samples, sampleRate: chunk.sampleRate)
    }
    let result = try await live.finish()
    let reference = try await baseline.finish()
    #expect(result == reference)
    #expect(result.segments.count == 1)
    #expect(result.segments.first?.range.lowerBound == preview.range.lowerBound)
    #expect(result.text != preview.text)
    var finals = [Segment]()
    while let event = try await events.next() {
        if case .final(let segment) = event { finals.append(segment) }
    }
    #expect(finals == reference.segments)
}

@Test(.timeLimit(.minutes(1)))
func speculativeDraftStaysWithinOnePhrase() async throws {
    let (events, output) = AsyncStream<String>.makeStream()
    let drafts = Mutex([[Int]]())
    let decoder = PhraseDecoder(
        onPause: .milliseconds(32), detect: { $0.first == 0 ? 0 : 1 },
        emit: { output.yield($0.text) }, interim: { output.yield($0.text) }
    ) { samples, draft in
        let index = drafts.withLock {
            $0.append(draft)
            return $0.count
        }
        return Hypothesis(text: String(index), ids: [index, samples.count], passes: 1)
    }
    var iterator = events.makeAsyncIterator()
    let voice = PCM([Float](repeating: 1, count: 16384), sampleRate: 16000)
    try await decoder.append(voice)
    #expect(await iterator.next() == "1")
    try await decoder.append(voice)
    #expect(await iterator.next() == "2")
    try await decoder.append(PCM([Float](repeating: 0, count: 512), sampleRate: 16000))
    #expect(await iterator.next() == "3")
    try await decoder.append(voice)
    #expect(await iterator.next() == "4")
    try await decoder.append(PCM([Float](repeating: 1, count: 512), sampleRate: 16000))
    let result = try await decoder.finish()
    #expect(result.map(\.text) == ["3", "5"])
    #expect(drafts.withLock { $0 } == [[], [1, 16384], [2, 32768], [], [4, 16384]])
}
