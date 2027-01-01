import Foundation
import Testing
@testable import ViASR
@testable import ViASR2B

actor FixtureDownloads {
    let source: URL
    let temp: URL
    let delay: Duration
    var paths = [String]()

    init(source: URL, temp: URL, delay: Duration) {
        self.source = source
        self.temp = temp
        self.delay = delay
    }

    func download(_ url: URL) async throws -> URL {
        let path = try #require(url.path.components(separatedBy: "/ane/").last)
        paths.append(path)
        if path.hasSuffix("weights/weight.bin") { try await Task.sleep(for: delay) }
        let file = temp.appending(path: UUID().uuidString)
        try FileManager.default.copyItem(at: source.appending(path: path), to: file)
        return file
    }
}

@Test(.enabled(if: ProcessInfo.processInfo.environment["VIASR_INSTALL"] != nil))
func offlineInstallation() async throws {
    let env = ProcessInfo.processInfo.environment
    let original = URL(filePath: try #require(env["VIASR_MODEL"]))
    let audio = URL(filePath: try #require(env["VIASR_AUDIO"])).appending(path: "weather.wav")
    let manager = FileManager.default
    let scratch = manager.temporaryDirectory.appending(path: UUID().uuidString)
    let root = scratch.appending(path: "install")
    try manager.createDirectory(at: scratch, withIntermediateDirectories: true)
    defer { try? manager.removeItem(at: scratch) }
    let delay = try #require(Int(env["VIASR_DELAY_MS"] ?? "0"))
    let downloads = FixtureDownloads(source: original, temp: scratch, delay: .milliseconds(delay))
    let store = ModelStore(directory: root, download: downloads.download)
    #expect(try await store.installed() == nil)
    let clock = ContinuousClock()
    let start = clock.now
    async let first: Void = store.download()
    async let second: Void = store.download()
    _ = try await (first, second)
    let installed = clock.now
    #expect(try await store.installed()?.path == root.path)
    try await store.download()
    async let initial = store.prepare()
    async let local = store.prepareIfInstalled()
    let (initialEngine, other) = try await (initial, local)
    #expect(initialEngine === other)
    let loaded = clock.now
    let paths = await downloads.paths
    #expect(paths.count == 15)
    #expect(paths.filter { $0.hasSuffix("weights/weight.bin") }.count == 8)
    try await store.verify(root)
    #expect(Set(paths).count == paths.count)
    #expect(try await store.prepare() === initialEngine)
    let reopened = ModelStore(directory: root, download: downloads.download)
    let begin = clock.now
    let cached = try await reopened.prepare()
    print("Download", installed - start, "load", loaded - installed, "cached", clock.now - begin, "delay per model", delay)
    #expect(await downloads.paths == paths)
    for engine in [initialEngine, cached] {
        let phrases = try await Offline(engine: engine).transcribe(FileAudio.open(audio))
        #expect(phrases.map(\.text) == ["Tomorrow will be sunny in the morning with clouds and light rain arriving in the evening."])
    }
}

@Test(.timeLimit(.minutes(1)))
func installationRejectsCorruptionAndRetries() async throws {
    let manager = FileManager.default
    let root = manager.temporaryDirectory.appending(path: UUID().uuidString)
    try manager.createDirectory(at: root, withIntermediateDirectories: true)
    defer { try? manager.removeItem(at: root) }
    let marker = root.appending(path: ".ready")
    let temp = root.appending(path: "partial")
    try Data().write(to: marker)
    let store = ModelStore(directory: root) { _ in
        try Data(repeating: 0, count: 243).write(to: temp)
        return temp
    }
    for _ in 0..<2 {
        do {
            _ = try await store.prepare()
            Issue.record("Corrupt download accepted")
        } catch ModelError.invalidAsset(let path) {
            #expect(path == "assets/tokenizer.json")
        }
        #expect(!manager.fileExists(atPath: marker.path))
        #expect(!manager.fileExists(atPath: temp.path))
        #expect(try await store.installed() == nil)
    }
}

@Test(.timeLimit(.minutes(1)))
func installationCancellationStopsDownload() async throws {
    let root = FileManager.default.temporaryDirectory.appending(path: UUID().uuidString)
    defer { try? FileManager.default.removeItem(at: root) }
    let (events, signal) = AsyncStream<String>.makeStream()
    var iterator = events.makeAsyncIterator()
    let store = ModelStore(directory: root) { _ in
        signal.yield("started")
        defer { signal.yield("stopped") }
        try await Task.sleep(for: .seconds(30))
        throw URLError(.timedOut)
    }
    for _ in 0..<2 {
        let request = Task { try await store.prepare() }
        #expect(await iterator.next() == "started")
        #expect(try await store.prepareIfInstalled() == nil)
        request.cancel()
        await #expect(throws: CancellationError.self) { try await request.value }
        #expect(await iterator.next() == "stopped")
        #expect(try await store.installed() == nil)
    }
}

@Test(.enabled(if: ProcessInfo.processInfo.environment["VIASR_INSTALL"] != nil))
func installationReusesVerifiedFiles() async throws {
    let env = ProcessInfo.processInfo.environment
    let source = URL(filePath: try #require(env["VIASR_MODEL"]))
    let manager = FileManager.default
    let root = manager.temporaryDirectory.appending(path: UUID().uuidString)
    defer { try? manager.removeItem(at: root) }
    let first = "assets/tokenizer.json"
    let downloads = FixtureDownloads(source: source, temp: root, delay: .zero)
    let store = ModelStore(directory: root) { url in
        guard url.path.hasSuffix(first) else { throw URLError(.networkConnectionLost) }
        return try await downloads.download(url)
    }
    for _ in 0..<2 {
        await #expect(throws: URLError.self) { try await store.prepare() }
        #expect(try await store.installed() == nil)
        #expect(await downloads.paths == [first])
    }
}

@Test(.enabled(if: ProcessInfo.processInfo.environment["VIASR_STARTUP"] != nil))
func installedEngineLifetime() async throws {
    let directory = try #require(try await ModelStore.shared.installed())
    let store = ModelStore(directory: directory) { _ in
        Issue.record("Installed model requested a download")
        throw URLError(.networkConnectionLost)
    }
    weak var released: Engine?
    do {
        async let first = store.prepare()
        async let second = store.prepareIfInstalled()
        let (engine, cached) = try await (first, second)
        #expect(engine === cached)
        #expect(try await store.prepare() === engine)
        #expect(try await store.prepareIfInstalled() === engine)
        released = engine
    }
    #expect(released == nil)
}
