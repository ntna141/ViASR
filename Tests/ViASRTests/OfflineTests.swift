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

@Test func offlineSileroBoundary() throws {
    let audio = [Float](repeating: 1, count: AudioWindow.limit + 1)
    var window = AudioWindow()
    let first = try window.next(audio) { frame in
        switch frame.startIndex {
        case 496128: 0.001
        case 512000..<515072: 0.2
        default: 0.95
        }
    }
    #expect(first.count == 513536)
    #expect(first.hasSpeech)
    var exact = AudioWindow()
    let full = try exact.next(Array(audio.dropLast())) { _ in 0.8 }
    #expect(full.count == AudioWindow.limit)
    #expect(full.hasSpeech)

    var continuous = AudioWindow()
    let forced = try continuous.next(audio) { frame in
        frame.startIndex == 528384 ? 0.65 : 0.95
    }
    #expect(forced.count == 528384)
}

@Test func offlineSileroScansEachSampleOnce() throws {
    var audio = [Float](repeating: 1, count: 3 * AudioWindow.limit + 17)
    let total = audio.count
    var analyzed = 0
    var offset = 0
    var window = AudioWindow()
    var decisions = [Bool]()
    while !audio.isEmpty {
        let decision = try window.next(audio) { frame in
            #expect(offset + frame.startIndex == analyzed)
            analyzed += frame.count
            return (31 * 16000 ..< 35 * 16000).contains(analyzed) ? 0.9 : 0.01
        }
        decisions.append(decision.hasSpeech)
        offset += decision.count
        audio.removeFirst(decision.count)
    }
    #expect(analyzed == total)
    #expect(decisions == [false, true, false, false])
}

@Test func offlineSileroStopsAfterSpeechInFinalWindow() throws {
    var window = AudioWindow()
    let samples = [Float](repeating: 0.5, count: 32000)
    var frames = 0
    let decision = try window.next(samples) { _ in
        frames += 1
        return 0.9
    }
    #expect(decision.count == samples.count)
    #expect(decision.hasSpeech)
    #expect(frames == 1)
}

@Test func offlineSileroKeepsUncertainSpeech() throws {
    var window = AudioWindow()
    let samples = [Float](repeating: 0.001, count: 3600)
    let decision = try window.next(samples) { frame in frame.count < 512 ? 0.15 : 0.01 }
    #expect(decision.hasSpeech)
    #expect(decision.count == samples.count)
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
    let leading = [Float](repeating: 0, count: 36 * 16000)
    let delayed = try await asr.transcribe(leading + audio, sampleRate: 16000)
    #expect(delayed.segments.map(\.text) == [weather])
    let range = try #require(delayed.segments.first?.range)
    #expect((Duration.seconds(30)...Duration.seconds(35)).contains(range.lowerBound))
    #expect(range.upperBound == .seconds(Double(leading.count + audio.count) / 16000))
    let soft = try await asr.transcribe(audio.map { $0 * 0.01 }, sampleRate: 16000)
    #expect(soft.text == weather)
    async let first = asr.transcribe(audio, sampleRate: 16000)
    async let second = asr.transcribe(base.appending(path: "dentist.wav"))
    let results = try await (first, second)
    #expect(results.0.text == weather)
    #expect(results.1.text == dentist)
}
