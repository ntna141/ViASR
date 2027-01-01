import Foundation
import Testing
@testable import ViASR
@testable import ViASR2B

@Test func sileroReferenceProbabilities() throws {
    let vad = try SileroVAD()
    let silence = try SileroVAD()
    let audio = (0..<(8 * 512)).map { Float(($0 * 37) % 251 - 125) / 1024 }
    let expected: [Float] = [0.05797243, 0.04339379, 0.02287176, 0.01798502, 0.01547784, 0.01317042, 0.01076716, 0.00935376]
    let quiet: [Float] = [0.01081964, 0.01365170, 0.01205996, 0.01301515, 0.01740888]
    let zeros = [Float](repeating: 0, count: 512)
    for i in expected.indices {
        let actual = vad.probability(audio[(i * 512)..<((i + 1) * 512)])
        #expect(abs(actual - expected[i]) < 0.00001)
        if i < quiet.count {
            #expect(abs(silence.probability(zeros[...]) - quiet[i]) < 0.00001)
        }
    }
}

@Test(.enabled(if: ProcessInfo.processInfo.environment["VIASR_AUDIO"] != nil))
func sileroSpeechProbabilities() async throws {
    let directory = try #require(ProcessInfo.processInfo.environment["VIASR_AUDIO"])
    let reader = try await FileAudio.open(URL(filePath: directory).appending(path: "dentist.wav"))
    var samples = [Float]()
    while let chunk = try await reader.read() { samples += chunk.samples }
    let vad = try SileroVAD()
    let expected: [Int: Float] = [0: 0.471545, 1: 0.8050312, 2: 0.2035181, 3: 0.8396037,
                                  86: 0.0256659, 88: 0.9287105, 124: 0.3166037, 133: 0.902307, 181: 0.5255477]
    for index in stride(from: 0, to: samples.count, by: 512) {
        let value = vad.probability(samples[index...].prefix(512))
        if let reference = expected[index / 512] {
            #expect(abs(value - reference) < 0.0001)
        }
    }
}
