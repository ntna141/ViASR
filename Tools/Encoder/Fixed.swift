import AVFoundation
import CoreML
import Foundation

extension Bundle {
    static let module = Bundle.main
}

@main struct Fixed {
    static func readAudio(_ url: URL) throws -> [Float] {
        let file = try AVAudioFile(forReading: url)
        guard file.processingFormat.sampleRate == 16000, file.processingFormat.channelCount == 1,
              let buffer = AVAudioPCMBuffer(pcmFormat: file.processingFormat, frameCapacity: AVAudioFrameCount(file.length))
        else { throw ModelError.invalidAudio }
        try file.read(into: buffer)
        guard let data = buffer.floatChannelData else { throw ModelError.invalidAudio }
        return Array(UnsafeBufferPointer(start: data[0], count: Int(buffer.frameLength)))
    }

    static func main() throws {
        let args = CommandLine.arguments
        guard args.count == 5, ["preview", "final", "adaptive", "profile", "offline", "1", "2", "3"].contains(args[4]) else {
            throw ModelError.invalidAsset("Expected model, encoder, clips and preview, final, adaptive, profile, offline or overlap seconds")
        }
        let root = URL(filePath: args[1])
        let graphs = URL(filePath: args[2])
        let clips = URL(filePath: args[3])
        let mode = args[4]
        let overlap = Int(mode)
        let files = try FileManager.default.contentsOfDirectory(at: clips, includingPropertiesForKeys: nil)
            .filter { $0.pathExtension == "wav" }.sorted { $0.path < $1.path }
        let clock = ContinuousClock()
        func load(_ directory: URL, _ name: String) throws -> MLModel {
            let config = MLModelConfiguration()
            config.computeUnits = .cpuAndNeuralEngine
            return try MLModel(contentsOf: directory.appending(path: name + ".mlmodelc"), configuration: config)
        }
        let names = try FileManager.default.contentsOfDirectory(at: graphs, includingPropertiesForKeys: nil)
            .filter { $0.pathExtension == "mlmodelc" && $0.lastPathComponent.hasPrefix("enc_") }
            .map { $0.deletingPathExtension().lastPathComponent }.sorted()
        guard !names.isEmpty else { throw ModelError.invalidAsset("encoder blocks") }
        let start = clock.now
        let front = try load(graphs, "front")
        let encoder = try Encoder(front: front, blocks: names.map { try load(graphs, $0) })
        let width = encoder.width
        if (mode == "adaptive" || mode == "profile") && (width != 448 || encoder.shortWidth != 128) {
            throw ModelError.invalidAsset("Expected one encoder with widths 128 and 448")
        }
        if overlap != nil && width != 128 {
            throw ModelError.invalidAsset("Expected a fixed 128 encoder")
        }
        let decoder = try Decoder(directory: root, tokens: Tokens(directory: root)) { _ in try load(root, "dec") }
        let features = try Features()
        print("load", width, clock.now - start)
        if mode == "profile" {
            try profile(encoder: encoder, decoder: decoder, features: features, clips: clips, blocks: names)
            return
        }
        let capacity = width * 1280
        let limit = overlap == nil ? min(AudioWindow.limit, capacity) : AudioWindow.limit
        let search = limit == AudioWindow.limit ? AudioWindow.searchStart : limit * 4 / 5
        for (index, url) in files.enumerated() {
            try autoreleasepool {
                let samples = try readAudio(url)
                if index == 0 {
                    let warm = clock.now
                    let encoded = try encoder.encode(features.compute(samples.prefix(16384)))
                    _ = try decoder.decode(encoded)
                    print("warmup", clock.now - warm)
                }
                if mode == "offline" {
                    guard samples.count <= AudioWindow.limit else { throw ModelError.invalidAudio }
                    let begin = clock.now
                    let encoded = try encoder.encode(features.compute(samples[...]))
                    let text = try decoder.decode(encoded)
                    let elapsed = (clock.now - begin) / .milliseconds(1)
                    print("clip", url.lastPathComponent, 0, 1, elapsed, text, separator: "\t")
                } else if mode == "preview" {
                    var draft = [Int]()
                    for count in stride(from: 16384, through: min(samples.count, 98304), by: 8192) {
                        try autoreleasepool {
                            let begin = clock.now
                            let mel = try features.compute(samples.prefix(count))
                            let before = clock.now
                            let encoded = try encoder.encode(mel)
                            let after = clock.now
                            let result = try decoder.decode(encoded, draft: draft)
                            let end = clock.now
                            draft = result.ids
                            print("preview", url.lastPathComponent, count, (after - before) / .milliseconds(1),
                                  (end - begin) / .milliseconds(1), result.text, separator: "\t")
                        }
                    }
                } else {
                    let vad = try SileroVAD()
                    var speech = SpeechBuffer(onPause: nil, limit: limit, searchStart: search)
                    speech.samples = samples
                    var phrases = [String]()
                    var spans = [String]()
                    var joins = 0
                    var unaligned = 0
                    let begin = clock.now
                    while let window = speech.next(finishing: true, detect: vad.probability) {
                        try autoreleasepool {
                            guard window.samples.count <= limit else { throw ModelError.invalidAudio }
                            func recognize(_ audio: ArraySlice<Float>) throws -> String {
                                let encoded = try encoder.encode(features.compute(audio))
                                return try decoder.decode(encoded)
                            }
                            let text: String
                            if let overlap, window.samples.count > capacity {
                                var phrase = Overlap(seconds: overlap)
                                var pending = window.samples
                                while true {
                                    let input = pending.prefix(capacity)
                                    phrase.revise(with: try recognize(input))
                                    if pending.count == input.count { break }
                                    pending = pending.dropFirst(capacity - overlap * Engine.sampleRate)
                                }
                                joins += phrase.joins
                                unaligned += phrase.unaligned
                                text = phrase.text
                            } else {
                                if mode == "adaptive", let short = encoder.shortWidth,
                                   window.samples.count / 160 > short * 8 {
                                    _ = try recognize(window.samples.prefix(short * 1280))
                                    joins += 1
                                }
                                text = try recognize(window.samples)
                            }
                            if !text.isEmpty {
                                phrases.append(text)
                                let range = window.range
                                spans.append("\(range.lowerBound)\t\(range.upperBound)\t\(text)")
                            }
                        }
                    }
                    let elapsed = (clock.now - begin) / .milliseconds(1)
                    for span in spans { print("segment", url.lastPathComponent, span, separator: "\t") }
                    if joins > 0 { print("joins", url.lastPathComponent, joins, unaligned, separator: "\t") }
                    print("clip", url.lastPathComponent, speech.forcedSplits, phrases.count,
                          elapsed, phrases.joined(separator: " "), separator: "\t")
                }
            }
        }
    }
}
