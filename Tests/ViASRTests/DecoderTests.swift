import AVFoundation
import CoreML
import Foundation
import Testing
@testable import ViASR2B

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
    func load(_ path: URL, function: String? = nil) throws -> MLModel {
        let config = MLModelConfiguration()
        config.computeUnits = .cpuAndNeuralEngine
        config.functionName = function
        return try MLModel(contentsOf: path, configuration: config)
    }
    let encoder = try Encoder { try load(root.appending(path: $0 + ".mlmodelc")) }
    let features = try Features()
    let names = ["dec", "w8", "split1", "split2", "split4", "split8"]
    let decoders = try names.map { name in
        let url = (name == "dec" ? root : graphs).appending(path: name + ".mlmodelc")
        return try ViASR2B.Decoder(directory: root, tokens: Tokens(directory: root)) { try load(url, function: $0) }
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
