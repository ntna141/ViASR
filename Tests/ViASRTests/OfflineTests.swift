import AVFoundation
import Foundation
import Testing
@testable import ViASR
@testable import ViASR2B

@Test func featureWindowIgnoresSurroundingAudio() throws {
    let features = try Features()
    let samples = (0..<16003).map { sin(Float($0) * 0.03) }
    let padded = [Float](repeating: 1, count: 113) + samples + [0.5, -0.5]
    let window = padded[113..<(113 + samples.count)]
    let isolated = try features.compute(samples[...])
    let sliced = try features.compute(window)
    #expect(sliced == isolated)
}

@Test func quietBoundary() {
    var audio = [Float](repeating: 1, count: 560001)
    audio.replaceSubrange(512000..<513600, with: repeatElement(0, count: 1600))
    #expect(Offline.split(audio) == 512000)
    #expect(Offline.split(Array(audio.dropLast())) == 560000)
}

@Test func sampleReaderBoundaries() async throws {
    let input = [Float](repeating: 0.5, count: 65536) + [0.25]
    let stream = Samples(try .validated(input, sampleRate: 44_100))
    var samples = [Float]()
    while let chunk = await stream.read() {
        #expect(chunk.sampleRate == 44_100)
        #expect(chunk.samples.count <= 32768)
        samples.append(contentsOf: chunk.samples)
    }
    #expect(samples == input)
}

@Test func continuousResampling() throws {
    let input = (0..<88200).map { sin(Float($0) * 0.05) }
    let converter = try Resampler(rate: 44100)
    var samples = [Float]()
    for index in stride(from: 0, to: input.count, by: 32768) {
        try converter.append(Array(input[index...].prefix(32768)), to: &samples)
    }
    try converter.append(nil, to: &samples)
    #expect(abs(samples.count - 32000) <= 1)
    let reference = try Resampler(rate: 44100)
    var full = [Float]()
    try reference.append(input, to: &full)
    try reference.append(nil, to: &full)
    #expect(samples == full)
}

@Test(.enabled(if: ProcessInfo.processInfo.environment["VIASR_MODEL"] != nil
    && ProcessInfo.processInfo.environment["VIASR_AUDIO"] != nil))
func offlineReference() async throws {
    let env = ProcessInfo.processInfo.environment
    guard let model = env["VIASR_MODEL"], let directory = env["VIASR_AUDIO"] else { return }
    let asr = try await Transcriber.load(from: URL(filePath: model))
    let silence = try await asr.transcribe([Float](repeating: 0, count: 16000), sampleRate: 16000)
    #expect(silence.segments.isEmpty)
    let base = URL(filePath: directory)
    let dentist = "Reminder: Your appointment with the dentist is on Tuesday at 3 in the afternoon. Please bring your insurance card."
    let weather = "Tomorrow will be sunny in the morning with clouds and light rain arriving in the evening."
    for (name, expected) in [
        ("weather", weather),
        ("dentist", dentist),
        ("twelve", "Section 1. The library sync runs every night. When a device comes back online, it uploads its changes first, then downloads what other devices wrote while it was away. Section 2. The library sync runs"),
        ("weather-22k-stereo", weather)
    ] {
        let result = try await asr.transcribe(base.appending(path: name + ".wav"))
        #expect(result.text == expected)
    }

    let clip = try AVAudioFile(forReading: base.appending(path: "weather.wav"))
    let buffer = try #require(AVAudioPCMBuffer(pcmFormat: clip.processingFormat, frameCapacity: AVAudioFrameCount(clip.length)))
    try clip.read(into: buffer)
    let data = try #require(buffer.floatChannelData)
    let audio = Array(UnsafeBufferPointer(start: data[0], count: Int(buffer.frameLength)))
    let gap = [Float](repeating: 0, count: 31 * 16000 - audio.count)
    let long = try await asr.transcribe(audio + gap + audio, sampleRate: 16000)
    #expect(long.segments.map(\.text) == [weather, weather])
    #expect(long.segments.first?.range.upperBound == .seconds(30))
    #expect(long.segments.last?.range.lowerBound == .seconds(30))
    async let first = asr.transcribe(audio, sampleRate: 16000)
    async let second = asr.transcribe(base.appending(path: "dentist.wav"))
    let results = try await (first, second)
    #expect(results.0.text == weather)
    #expect(results.1.text == dentist)
}
