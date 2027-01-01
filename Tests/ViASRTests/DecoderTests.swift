import AVFoundation
import CoreML
import Foundation
import Testing
@testable import ViASR2B

private func loadDecoderModel(_ path: URL, function: String? = nil) throws -> MLModel {
    let config = MLModelConfiguration()
    config.computeUnits = .cpuAndNeuralEngine
    config.functionName = function
    return try MLModel(contentsOf: path, configuration: config)
}

@Test(.enabled(if: ProcessInfo.processInfo.environment["VIASR_DECODERS"] != nil))
func decoderWidths() throws {
    let env = ProcessInfo.processInfo.environment
    let root = URL(filePath: try #require(env["VIASR_MODEL"]))
    let graphs = URL(filePath: try #require(env["VIASR_DECODERS"]))
    let clips = URL(filePath: try #require(env["VIASR_CLIPS"]))
    var files = try FileManager.default.contentsOfDirectory(at: clips, includingPropertiesForKeys: nil)
        .filter { $0.pathExtension == "wav" }.sorted { $0.path < $1.path }
    if let audio = env["VIASR_AUDIO"] {
        files += ["weather", "twelve", "dentist"].map { URL(filePath: audio).appending(path: $0 + ".wav") }
    }
    try #require(!files.isEmpty)
    let encoder = try Encoder { try loadDecoderModel(root.appending(path: $0 + ".mlmodelc")) }
    let features = try Features()
    let names = ["dec", "w8", "split1", "split2", "split4", "split8"]
    let decoders = try names.map { name in
        let url = (name == "dec" ? root : graphs).appending(path: name + ".mlmodelc")
        return try ViASR2B.Decoder(directory: root, tokens: Tokens(directory: root)) { try loadDecoderModel(url, function: $0) }
    }
    let clock = ContinuousClock()
    var totals = Array(repeating: Duration.zero, count: names.count)
    for (index, url) in files.enumerated() {
        try autoreleasepool {
            let file = try AVAudioFile(forReading: url)
            try #require(file.processingFormat.sampleRate == 16000 && file.processingFormat.channelCount == 1)
            try #require((320...560000).contains(file.length))
            let buffer = try #require(AVAudioPCMBuffer(pcmFormat: file.processingFormat, frameCapacity: AVAudioFrameCount(file.length)))
            try file.read(into: buffer)
            let data = try #require(buffer.floatChannelData)
            let samples = Array(UnsafeBufferPointer(start: data[0], count: Int(buffer.frameLength)))
            let encoded = try encoder.encode(features.compute(samples[...]))
            if index == 0 {
                for decoder in decoders { _ = try decoder.decode(encoded) }
            }
            var texts = Array(repeating: "", count: names.count)
            for offset in names.indices {
                let i = (index + offset) % names.count
                let start = clock.now
                texts[i] = try decoders[i].decode(encoded)
                totals[i] += clock.now - start
            }
            for i in names.indices.dropFirst() {
                #expect(texts[i] == texts[0], "\(url.lastPathComponent) \(names[i])")
            }
        }
    }
    for i in names.indices { print(names[i], files.count, totals[i]) }
}

@Test(.enabled(if: ProcessInfo.processInfo.environment["VIASR_CLIPS"] != nil))
func speculativePreviewBenchmark() throws {
    let env = ProcessInfo.processInfo.environment
    let root = URL(filePath: try #require(env["VIASR_MODEL"]))
    let clips = URL(filePath: try #require(env["VIASR_CLIPS"]))
    let files = try FileManager.default.contentsOfDirectory(at: clips, includingPropertiesForKeys: nil)
        .filter { $0.pathExtension == "wav" }.sorted { $0.path < $1.path }
    let encoder = try Encoder { try loadDecoderModel(root.appending(path: $0 + ".mlmodelc")) }
    let decoder = try ViASR2B.Decoder(directory: root, tokens: Tokens(directory: root)) {
        try loadDecoderModel(root.appending(path: "dec.mlmodelc"), function: $0)
    }
    let features = try Features()
    let clock = ContinuousClock()
    var encoding = Duration.zero
    var greedy = Duration.zero
    var speculative = Duration.zero
    var previews = 0
    var differences = 0
    var calls = 0
    var verifiedCalls = 0
    var proposed = 0
    var stable = 0
    for url in files {
        let file = try AVAudioFile(forReading: url)
        try #require(file.processingFormat.sampleRate == 16000 && file.processingFormat.channelCount == 1)
        let frames = AVAudioFrameCount(min(file.length, 98304))
        let buffer = try #require(AVAudioPCMBuffer(pcmFormat: file.processingFormat, frameCapacity: frames))
        try file.read(into: buffer)
        let data = try #require(buffer.floatChannelData)
        let samples = Array(UnsafeBufferPointer(start: data[0], count: Int(buffer.frameLength)))
        var draft = [Int]()
        for count in stride(from: 16384, through: samples.count, by: 8192) {
            try autoreleasepool {
                let audio = samples.prefix(count)
                if previews == 0 {
                    let warm = try encoder.encode(features.compute(audio))
                    _ = try decoder.decode(warm)
                }
                let start = clock.now
                let encoded = try encoder.encode(features.compute(audio))
                encoding += clock.now - start
                func run(_ ids: [Int], _ total: inout Duration) throws -> Hypothesis {
                    let begin = clock.now
                    let result = try decoder.decode(encoded, draft: ids)
                    total += clock.now - begin
                    return result
                }
                let original: Hypothesis
                let revised: Hypothesis
                if previews.isMultiple(of: 2) {
                    original = try run([], &greedy)
                    revised = try run(draft, &speculative)
                } else {
                    revised = try run(draft, &speculative)
                    original = try run([], &greedy)
                }
                if original.ids != revised.ids {
                    differences += 1
                    print("Different preview", url.lastPathComponent, count, original.text, revised.text)
                }
                calls += original.passes
                verifiedCalls += revised.passes
                proposed += draft.count
                stable += zip(draft, original.ids).prefix { $0 == $1 }.count
                draft = revised.ids
                previews += 1
            }
        }
    }
    try #require(previews > 0)
    print("Files", files.count, "previews", previews, "different", differences)
    print("Encoding", encoding, "greedy", greedy, "speculative", speculative)
    print("Calls", calls, "verified calls", verifiedCalls, "draft tokens", proposed, "stable prefix tokens", stable)
}

@Test(.enabled(if: ProcessInfo.processInfo.environment["VIASR_MODEL"] != nil
    && ProcessInfo.processInfo.environment["VIASR_AUDIO"] != nil))
func speculativeDecoderRejectsIncorrectTokens() throws {
    let env = ProcessInfo.processInfo.environment
    let root = URL(filePath: try #require(env["VIASR_MODEL"]))
    let audio = URL(filePath: try #require(env["VIASR_AUDIO"]))
    let file = try AVAudioFile(forReading: audio.appending(path: "weather.wav"))
    let buffer = try #require(AVAudioPCMBuffer(pcmFormat: file.processingFormat, frameCapacity: AVAudioFrameCount(file.length)))
    try file.read(into: buffer)
    let data = try #require(buffer.floatChannelData)
    let samples = Array(UnsafeBufferPointer(start: data[0], count: Int(buffer.frameLength)))
    let encoder = try Encoder { try loadDecoderModel(root.appending(path: $0 + ".mlmodelc")) }
    let encoded = try encoder.encode(Features().compute(samples[...]))
    let tokens = try Tokens(directory: root)
    let url = root.appending(path: "dec.mlmodelc")
    let generation = try loadDecoderModel(url)
    let decoder = try ViASR2B.Decoder(directory: root, tokens: tokens) { function in
        guard let function else { return generation }
        return try loadDecoderModel(url, function: function)
    }
    let baseline = try decoder.decode(encoded, draft: [])
    try #require(baseline.ids.count > 11)
    #expect(baseline.passes == baseline.ids.count + 1)
    let exact = try decoder.decode(encoded, draft: baseline.ids)
    #expect(exact.ids == baseline.ids)
    if generation.modelDescription.outputDescriptionsByName["logits"]?.multiArrayConstraint?.shape.last == 1 {
        #expect(exact.passes == baseline.passes)
    } else {
        #expect(exact.passes == 1 + (baseline.ids.count - 2 + 7) / 8)
    }
    for index in [0, 1, 2, 3, 7, 10, 11] {
        var wrong = baseline.ids
        wrong[index] = tokens.end
        let revised = try decoder.decode(encoded, draft: wrong)
        #expect(revised.ids == baseline.ids)
        #expect(revised.text == baseline.text)
        if index == 0 { #expect(revised.passes == baseline.passes) }
    }
    for draft in [Array(baseline.ids.prefix(4)), baseline.ids + baseline.ids] {
        let revised = try decoder.decode(encoded, draft: draft)
        #expect(revised.ids == baseline.ids)
    }
}
