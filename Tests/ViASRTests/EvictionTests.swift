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
    #expect(await asr.isLoaded == false)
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
    #expect(await asr.isLoaded)
    try await asr.cache.use { _ in
        try await Task.sleep(for: .milliseconds(150))
        #expect(await asr.isLoaded)
    }
    #expect(await asr.isLoaded)
    for _ in 0..<100 where await asr.isLoaded {
        try await Task.sleep(for: .milliseconds(10))
    }
    #expect(await asr.isLoaded == false)
    try await asr.load()
    #expect(await asr.isLoaded)
    #expect(await loader.calls == 2)
    await asr.cache.memoryPressure()
    #expect(await asr.isLoaded == false)
    #expect(try await asr.transcribe([4], sampleRate: 16000).text == "1")
    #expect(await loader.calls == 3)
}

@Test func releaseAfterActiveUse() async throws {
    let loader = Loader()
    let cache = EngineCache(initial: nil, idleUnload: nil) { try await loader.load() }
    try await cache.use { _ in
        try await cache.use { _ in
            await cache.memoryPressure()
            #expect(await cache.policies != nil)
        }
        #expect(await cache.policies != nil)
    }
    #expect(await cache.policies == nil)
    try await cache.use { policy in
        await cache.unload()
        #expect(await cache.policies == nil)
        let phrases = try await policy.offline.transcribe(Samples(PCM([1], sampleRate: 16000)))
        #expect(phrases.first?.text == "1")
    }
    #expect(await cache.policies == nil)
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
    await asr.unload()
    gate.finish()
    try await prewarm.value
    #expect(await asr.isLoaded == false)
    try await asr.load()
    #expect(await asr.isLoaded)
}

private actor ControlledLoader {
    private let requests: AsyncStream<CheckedContinuation<Policies, Error>>.Continuation
    nonisolated let loads: AsyncStream<CheckedContinuation<Policies, Error>>

    init() {
        (loads, requests) = AsyncStream.makeStream()
    }

    func load() async throws -> Policies {
        try await withCheckedThrowingContinuation { requests.yield($0) }
    }
}

@Test(.timeLimit(.minutes(1)))
func cacheRejectsStaleCompletion() async throws {
    let loader = ControlledLoader()
    var requests = loader.loads.makeAsyncIterator()
    let cache = EngineCache(initial: nil, idleUnload: nil, load: loader.load)
    let pending = Task { try await cache.use { $0 } }
    let old = try #require(await requests.next())
    await cache.unload()
    let replacement = Task { try await cache.use { $0 } }
    let new = try #require(await requests.next())
    let first = Marker()
    let second = Marker()
    new.resume(returning: Policies(offline: second))
    #expect(try await replacement.value.offline as? Marker === second)
    old.resume(returning: Policies(offline: first))
    #expect(try await pending.value.offline as? Marker === first)
    #expect(await cache.policies?.offline as? Marker === second)
}

private final class Marker: OfflinePolicy {
    func transcribe(_ audio: any AudioReader) async throws -> [Phrase] { [] }
}

@Test(.timeLimit(.minutes(1)))
func cacheRetriesFailedLoad() async throws {
    let loader = ControlledLoader()
    var requests = loader.loads.makeAsyncIterator()
    let cache = EngineCache(initial: nil, idleUnload: nil, load: loader.load)
    let pending = Task { try await cache.use { _ in } }
    let first = try #require(await requests.next())
    first.resume(throwing: TranscriberError.notInstalled)
    await #expect(throws: TranscriberError.notInstalled) { try await pending.value }
    #expect(await cache.policies == nil)
    let retry = Task { try await cache.use { _ in } }
    let second = try #require(await requests.next())
    second.resume(returning: Policies(offline: Counter()))
    try await retry.value
    #expect(await cache.policies != nil)
}

@Test(.timeLimit(.minutes(1)))
func cacheCancellationReleasesLoad() async throws {
    let loader = ControlledLoader()
    var requests = loader.loads.makeAsyncIterator()
    let cache = EngineCache(initial: nil, idleUnload: nil, load: loader.load)
    let pending = Task { try await cache.use { _ in } }
    let blocked = try #require(await requests.next())
    defer { blocked.resume(returning: Policies(offline: Counter())) }
    pending.cancel()
    await #expect(throws: CancellationError.self) { try await pending.value }
    #expect(await cache.policies == nil)
    let retry = Task { try await cache.use { _ in } }
    let next = try #require(await requests.next())
    next.resume(returning: Policies(offline: Counter()))
    try await retry.value
    #expect(await cache.policies != nil)
}

@Test(.timeLimit(.minutes(1)))
func cachePressureDuringLoad() async throws {
    let loader = ControlledLoader()
    var requests = loader.loads.makeAsyncIterator()
    let cache = EngineCache(initial: nil, idleUnload: nil, load: loader.load)
    let pending = Task {
        try await cache.use { _ in
            #expect(await cache.policies != nil)
        }
    }
    let request = try #require(await requests.next())
    await cache.memoryPressure()
    request.resume(returning: Policies(offline: Counter()))
    try await pending.value
    #expect(await cache.policies == nil)
}
