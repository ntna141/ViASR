#if os(macOS)
import AVFoundation
import CoreML
import Darwin
import Foundation
import Testing
@testable import ViASR2B

private func milliseconds() -> Double {
    Double(DispatchTime.now().uptimeNanoseconds) / 1_000_000
}

func peakBytes() throws -> UInt64 {
    var info = rusage_info_v4()
    let status = withUnsafeMutablePointer(to: &info) { pointer in
        pointer.withMemoryRebound(to: rusage_info_t?.self, capacity: 1) {
            proc_pid_rusage(getpid(), RUSAGE_INFO_V4, $0)
        }
    }
    try #require(status == 0)
    return info.ri_lifetime_max_phys_footprint
}

private final class Load: Operation, @unchecked Sendable {
    let url: URL
    private(set) var result: Result<MLModel, Error>?
    private(set) var elapsed = 0.0

    init(_ url: URL) {
        self.url = url
    }

    override func main() {
        let config = MLModelConfiguration()
        config.computeUnits = .cpuAndNeuralEngine
        let start = milliseconds()
        result = Result { try MLModel(contentsOf: url, configuration: config) }
        elapsed = milliseconds() - start
    }
}

@Test(.enabled(if: ProcessInfo.processInfo.environment["VIASR_COMPILE"] != nil))
func graphCompilation() throws {
    let env = ProcessInfo.processInfo.environment
    let root = URL(filePath: try #require(env["VIASR_COMPILE"]))
    let assets = URL(filePath: try #require(env["VIASR_MODEL"]))
    let output = URL(filePath: try #require(env["VIASR_REPORT"]))
    let jobs = try #require(Int(env["VIASR_JOBS"] ?? "1"))
    let paths = try FileManager.default.contentsOfDirectory(atPath: root.path)
    let blocks = paths.filter { $0.hasPrefix("enc_") && $0.hasSuffix(".mlmodelc") }.sorted()
    try #require(!blocks.isEmpty && jobs > 0)
    let names = ["front.mlmodelc"] + blocks + ["dec.mlmodelc"]
    let tasks = names.map { Load(root.appending(path: $0)) }
    let start = milliseconds()
    if jobs == 1 {
        for task in tasks { autoreleasepool { task.start() } }
    } else {
        let queue = OperationQueue()
        queue.maxConcurrentOperationCount = jobs
        queue.addOperations(tasks, waitUntilFinished: true)
    }
    let loaded = milliseconds() - start
    let peak = try peakBytes()
    let models = try tasks.map { try #require($0.result).get() }
    let encoder = try Encoder(front: models[0], blocks: Array(models.dropFirst().dropLast()))
    let decoder = try ViASR2B.Decoder(directory: assets, tokens: Tokens(directory: assets)) { _ in models[models.count - 1] }
    let features = try Features()
    let audio = URL(filePath: try #require(env["VIASR_AUDIO"])).appending(path: "weather.wav")
    let file = try AVAudioFile(forReading: audio)
    try #require(file.processingFormat.sampleRate == 16000 && file.processingFormat.channelCount == 1)
    let buffer = try #require(AVAudioPCMBuffer(pcmFormat: file.processingFormat, frameCapacity: AVAudioFrameCount(file.length)))
    try file.read(into: buffer)
    let data = try #require(buffer.floatChannelData)
    let clip = Array(UnsafeBufferPointer(start: data[0], count: Int(buffer.frameLength)))
    var predictions = [Double]()
    var texts = [String]()
    for copies in [1, 1, 4, 4] {
        let samples = Array(repeating: clip, count: copies).flatMap { $0 }
        let mel = try features.compute(samples[...])
        try autoreleasepool {
            let begin = milliseconds()
            let encoded = try encoder.encode(mel)
            predictions.append(milliseconds() - begin)
            texts.append(try decoder.decode(encoded))
        }
    }
    try #require(texts[0] == "Tomorrow will be sunny in the morning with clouds and light rain arriving in the evening.")
    try #require(texts[0] == texts[1] && texts[2] == texts[3] && !texts[2].isEmpty)
    let report: [String: Any] = [
        "load_ms": loaded, "peak_load_bytes": peak, "peak_bytes": try peakBytes(),
        "model_ms": Dictionary(uniqueKeysWithValues: zip(names, tasks.map(\.elapsed))),
        "encoder_ms": predictions, "text": texts, "jobs": jobs
    ]
    try JSONSerialization.data(withJSONObject: report, options: [.prettyPrinted, .sortedKeys]).write(to: output)
}
#endif
