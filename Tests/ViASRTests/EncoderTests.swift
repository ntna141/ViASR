import AVFoundation
import Foundation
import Testing
@testable import ViASR
@testable import ViASR2B

@Test(.enabled(if: ProcessInfo.processInfo.environment["VIASR_ENCODER"] != nil))
func encoderWindowParity() async throws {
    let env = ProcessInfo.processInfo.environment
    let original = URL(filePath: try #require(env["VIASR_MODEL"]))
    let candidate = URL(filePath: try #require(env["VIASR_ENCODER"]))
    let directory = URL(filePath: try #require(env["VIASR_AUDIO"]))
    let file = try AVAudioFile(forReading: directory.appending(path: "twelve.wav"))
    try #require(file.processingFormat.sampleRate == 16000 && file.processingFormat.channelCount == 1)
    let buffer = try #require(AVAudioPCMBuffer(pcmFormat: file.processingFormat, frameCapacity: AVAudioFrameCount(file.length)))
    try file.read(into: buffer)
    let data = try #require(buffer.floatChannelData)
    let clip = Array(UnsafeBufferPointer(start: data[0], count: Int(buffer.frameLength)))
    let samples = clip + clip + clip
    try #require(samples.count >= 560000)
    let lengths: [Int] = [
        1023 * 160, 1024 * 160, 1025 * 160 - 1, 1025 * 160, 1024 * 160,
        1279 * 160, 1280 * 160, 1281 * 160, 560000, 16000, samples.count
    ]

    func transcribe(_ url: URL) async throws -> [Transcript] {
        let asr = try await Transcriber.load(from: url)
        var results = [Transcript]()
        for count in lengths {
            results.append(try await asr.transcribe(Array(samples.prefix(count)), sampleRate: 16000))
        }
        return results
    }

    let expected = try await transcribe(original)
    let actual = try await transcribe(candidate)
    for i in lengths.indices {
        #expect(actual[i] == expected[i], "Sample count \(lengths[i])")
    }
}

@Test(.enabled(if: ProcessInfo.processInfo.environment["VIASR_ENCODER"] != nil
    && ProcessInfo.processInfo.environment["VIASR_CLIPS"] != nil))
func offlineEncoderClipParity() async throws {
    let env = ProcessInfo.processInfo.environment
    let directory = URL(filePath: try #require(env["VIASR_CLIPS"]))
    let files = try FileManager.default.contentsOfDirectory(at: directory, includingPropertiesForKeys: nil)
        .filter { $0.pathExtension == "wav" }.sorted { $0.path < $1.path }
    try #require(!files.isEmpty)

    func transcribe(_ path: String) async throws -> [Transcript] {
        let asr = try await Transcriber.load(from: URL(filePath: path))
        var results = [Transcript]()
        for file in files {
            results.append(try await asr.transcribe(file))
        }
        return results
    }

    let expected = try await transcribe(#require(env["VIASR_MODEL"]))
    let actual = try await transcribe(#require(env["VIASR_ENCODER"]))
    for i in files.indices {
        #expect(actual[i] == expected[i], "\(files[i].lastPathComponent)")
    }
}

@Test(arguments: [128, 160])
func fixedEncoderSpeechBoundaries(width: Int) throws {
    let limit = width * 1280
    var speech = SpeechBuffer(onPause: nil, limit: limit, searchStart: limit * 4 / 5)
    speech.samples = [Float](repeating: 1, count: limit)
    let split = limit - 5120
    speech.samples[split] = 0.4
    let detect: (ArraySlice<Float>) -> Float = { $0.first ?? 0 }
    let pending = speech.next(finishing: false, detect: detect)
    #expect(pending == nil)
    speech.samples.append(contentsOf: repeatElement(1, count: 512))
    let completed = speech.next(finishing: false, detect: detect)
    let remainder = speech.next(finishing: true, detect: detect)
    let first = try #require(completed)
    let tail = try #require(remainder)
    #expect(first.samples.count == split)
    #expect(first.range.upperBound == tail.range.lowerBound)
    #expect(first.samples.count + tail.samples.count == limit + 512)
    #expect(speech.forcedSplits == 1)
}

@Test(.enabled(if: ProcessInfo.processInfo.environment["VIASR_INSTALL"] != nil
    && ProcessInfo.processInfo.environment["VIASR_CLIPS"] != nil), .timeLimit(.minutes(4)))
func revisableEncoderMatchesFullDictation() async throws {
    let env = ProcessInfo.processInfo.environment
    let root = URL(filePath: try #require(env["VIASR_MODEL"]))
    let clips = URL(filePath: try #require(env["VIASR_CLIPS"]))
    let files = try FileManager.default.contentsOfDirectory(at: clips, includingPropertiesForKeys: nil)
        .filter { $0.pathExtension == "wav" }.sorted { $0.path < $1.path }
    try #require(!files.isEmpty)

    func run(_ asr: Transcriber, mode: DictationMode) async throws -> [Transcript] {
        var results = [Transcript]()
        for file in files {
            let reader = try await FileAudio.open(file)
            let session = asr.dictation(mode: mode)
            while let chunk = try await reader.read() {
                try await session.append(chunk.samples, sampleRate: chunk.sampleRate)
            }
            let result = try await session.finish()
            var committed = [Segment]()
            for try await event in session.events {
                if case .final(let segment) = event { committed.append(segment) }
            }
            #expect(committed == result.segments, "\(file.lastPathComponent)")
            results.append(result)
        }
        return results
    }

    let baseline = try await run(Transcriber.load(from: root), mode: .finalOnly)
    try #require(baseline.flatMap(\.segments).contains { $0.range.upperBound - $0.range.lowerBound > .milliseconds(10240) })
    let manager = FileManager.default
    let installed = manager.temporaryDirectory.appending(path: UUID().uuidString)
    defer { try? manager.removeItem(at: installed) }
    let downloads = FixtureDownloads(source: root, temp: installed, delay: .zero)
    let store = ModelStore(directory: installed, download: downloads.download)
    try await store.download()
    let candidate = try await Transcriber.load(from: installed)
    for mode in [DictationMode.finalOnly, .interim] {
        let revised = try await run(candidate, mode: mode)
        for i in files.indices {
            #expect(revised[i] == baseline[i], "\(mode) \(files[i].lastPathComponent)")
        }
    }
}
