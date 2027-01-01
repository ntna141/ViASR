import Foundation
import Testing
@testable import ViASR
import ViASRInference

private actor Loader {
    private(set) var calls = 0

    func load() async throws -> Policies {
        calls += 1
        try await Task.sleep(for: .milliseconds(10))
        return Policies(offline: Counter())
    }
}

private struct Counter: OfflinePolicy {
    func transcribe(_ audio: any AudioReader) async throws -> [Phrase] {
        let count = try await audio.read()?.samples.count ?? 0
        return [Phrase(text: String(count), range: .zero ..< .seconds(1))]
    }
}

@Test func lazyLoadAndEviction() async throws {
    let loader = Loader()
    let asr = Transcriber(model: .viASR2B, inference: .cpu, idleUnload: .milliseconds(100)) {
        try await loader.load()
    }
    #expect(!asr.isLoaded)
    await #expect(throws: AudioError.invalidSampleRate) {
        try await asr.transcribe([1], sampleRate: 0)
    }
    #expect(await loader.calls == 0)
    async let first = asr.transcribe([1], sampleRate: 16000)
    async let second = asr.transcribe([2, 3], sampleRate: 16000)
    let pair = try await (first, second)
    #expect(pair.0.text == "1")
    #expect(pair.1.text == "2")
    #expect(await loader.calls == 1)
    #expect(asr.isLoaded)
    try await asr.cache.use { _ in
        try await Task.sleep(for: .milliseconds(150))
        #expect(asr.isLoaded)
    }
    #expect(asr.isLoaded)
    for _ in 0..<100 where asr.isLoaded {
        try await Task.sleep(for: .milliseconds(10))
    }
    #expect(!asr.isLoaded)
    try await asr.load()
    #expect(asr.isLoaded)
    #expect(await loader.calls == 2)
    asr.cache.memoryPressure()
    #expect(!asr.isLoaded)
    #expect(try await asr.transcribe([4], sampleRate: 16000).text == "1")
    #expect(await loader.calls == 3)
}

@Test func releaseAfterActiveUse() async throws {
    let loader = Loader()
    let cache = EngineCache(initial: nil, idleUnload: nil) { try await loader.load() }
    try await cache.use { _ in
        try await cache.use { _ in
            cache.memoryPressure()
            #expect(cache.policies != nil)
        }
        #expect(cache.policies != nil)
    }
    #expect(cache.policies == nil)
    try await cache.use { policy in
        cache.unload()
        #expect(cache.policies == nil)
        let phrases = try await policy.offline.transcribe(Samples(PCM([1], sampleRate: 16000)))
        #expect(phrases.first?.text == "1")
    }
    #expect(cache.policies == nil)
    #expect(await loader.calls == 2)
}

@Test func unloadDuringPrewarm() async throws {
    let (entered, signal) = AsyncStream<Void>.makeStream()
    let (resume, gate) = AsyncStream<Void>.makeStream()
    let asr = Transcriber(model: .viASR2B, inference: .ane, idleUnload: nil) {
        signal.yield()
        for await _ in resume { break }
        return Policies(offline: Counter())
    }
    let prewarm = Task { try await asr.load() }
    for await _ in entered { break }
    asr.unload()
    gate.finish()
    try await prewarm.value
    #expect(!asr.isLoaded)
    try await asr.load()
    #expect(asr.isLoaded)
}
