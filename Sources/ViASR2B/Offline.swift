import Accelerate
import Foundation
import ViASRInference

struct Offline: OfflinePolicy {
    private static let sampleRate = Engine.sampleRate
    private static let window = 35 * sampleRate
    private static let searchStart = 30 * sampleRate
    private static let energyWindow = sampleRate / 10

    let engine: Engine

    func transcribe(_ audio: any AudioReader) async throws -> [Phrase] {
        var converter: Resampler?
        var samples = [Float]()
        var offset = 0
        var result = [Phrase]()
        while true {
            try Task.checkCancellation()
            let chunk = try await audio.read()
            if let chunk {
                guard chunk.samples.allSatisfy(\.isFinite) else { throw ModelError.invalidAudio }
                if converter == nil { converter = try Resampler(rate: chunk.sampleRate) }
                guard converter?.rate == chunk.sampleRate else { throw ModelError.invalidAudio }
            }
            try converter?.append(chunk?.samples, to: &samples)
            while samples.count > Self.window || (chunk == nil && !samples.isEmpty) {
                try Task.checkCancellation()
                let count = Self.split(samples)
                let text = try await engine.recognize(samples.prefix(count))
                if !text.isEmpty {
                    let start = Duration.seconds(Double(offset) / Double(Self.sampleRate))
                    let end = Duration.seconds(Double(offset + count) / Double(Self.sampleRate))
                    result.append(Phrase(text: text, range: start..<end))
                }
                offset += count
                samples.removeFirst(count)
            }
            if chunk == nil { return result }
        }
    }

    static func split(_ samples: [Float]) -> Int {
        guard samples.count > window else { return samples.count }
        var best = Float.infinity, cut = searchStart
        samples.withUnsafeBufferPointer { buffer in
            for i in stride(from: searchStart, to: window - energyWindow, by: energyWindow) {
                var energy: Float = 0
                vDSP_svesq(buffer.baseAddress! + i, 1, &energy, vDSP_Length(energyWindow))
                if energy < best {
                    cut = i
                    best = energy
                }
            }
        }
        return cut
    }
}
