import AVFoundation
import Foundation
import Testing
import ViASR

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
    let lengths = [1279 * 160, 1280 * 160, 1281 * 160, 560000, 1280 * 160, 16000]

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
