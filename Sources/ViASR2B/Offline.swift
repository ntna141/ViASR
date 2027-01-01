import Foundation
import ViASRInference

struct Offline: OfflinePolicy {
    let engine: Engine

    func transcribe(_ audio: any AudioReader) async throws -> [Phrase] {
        var windows = try OfflineWindows(audio: audio, detect: SileroVAD().probability)
        return try await windows.transcribe { try await engine.recognize($0).text }
    }
}

struct OfflineWindows {
    private let audio: any AudioReader
    private let detect: (ArraySlice<Float>) -> Float
    private var window = AudioWindow()
    private var converter: Resampler?
    private var samples = [Float]()
    private var offset = 0
    private var ended = false

    init(audio: any AudioReader, detect: @escaping (ArraySlice<Float>) -> Float) {
        self.audio = audio
        self.detect = detect
    }

    mutating func transcribe(
        recognize: @Sendable (ArraySlice<Float>) async throws -> String
    ) async throws -> [Phrase] {
        var result = [Phrase]()
        var next = try await readWindow()
        while let current = next {
            try Task.checkCancellation()
            guard let speech = current.speech else {
                next = try await readWindow()
                continue
            }
            let text: String
            if ended && samples.isEmpty {
                text = try await recognize(speech)
                next = nil
            } else {
                async let decoded = recognize(speech)
                next = try await readWindow()
                text = try await decoded
            }
            if !text.isEmpty { result.append(Phrase(text: text, range: current.range)) }
        }
        return result
    }

    private mutating func readWindow() async throws -> (speech: ArraySlice<Float>?, range: Range<Duration>)? {
        while !ended && samples.count <= AudioWindow.limit {
            try Task.checkCancellation()
            let chunk = try await audio.read()
            if let chunk {
                guard chunk.samples.allSatisfy(\.isFinite) else { throw ModelError.invalidAudio }
                if converter == nil { converter = try Resampler(rate: chunk.sampleRate) }
                guard converter?.rate == chunk.sampleRate else { throw ModelError.invalidAudio }
            } else {
                ended = true
            }
            try converter?.append(chunk?.samples, to: &samples)
        }
        guard !samples.isEmpty else { return nil }
        let (count, hasSpeech) = try window.next(samples, detect: detect)
        let start = Duration.seconds(Double(offset) / Double(Engine.sampleRate))
        offset += count
        let end = Duration.seconds(Double(offset) / Double(Engine.sampleRate))
        guard hasSpeech else {
            samples.removeFirst(count)
            return (nil, start..<end)
        }
        let speech = samples.prefix(count)
        let tail = samples.dropFirst(count)
        samples = []
        if !ended { samples.reserveCapacity(AudioWindow.limit + tail.count) }
        samples.append(contentsOf: tail)
        return (speech, start..<end)
    }
}
