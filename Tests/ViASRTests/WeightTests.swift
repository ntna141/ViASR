import AVFoundation
import CoreML
import Foundation
import Testing
@testable import ViASR2B

private struct BlockInput {
    let input: MLDictionaryFeatureProvider
    let length: Int

    init(audio: URL, front: MLModel) throws {
        let file = try AVAudioFile(forReading: audio)
        try #require(file.processingFormat.sampleRate == 16000 && file.processingFormat.channelCount == 1)
        try #require((320...560000).contains(file.length))
        let buffer = try #require(AVAudioPCMBuffer(pcmFormat: file.processingFormat, frameCapacity: AVAudioFrameCount(file.length)))
        try file.read(into: buffer)
        let data = try #require(buffer.floatChannelData)
        let samples = Array(UnsafeBufferPointer(start: data[0], count: Int(buffer.frameLength)))
        let features = try Features().compute(samples[...])
        let mel = try MLMultiArray(half: [1, 1, 3584, 128])
        mel.fill()
        mel.withUnsafeMutableBufferPointer(ofType: Float16.self) { dest, _ in
            for i in features.indices { dest[i] = Float16(features[i]) }
        }
        var count = features.count / 128
        let masks = try [1792, 896, 448].map { try MLMultiArray(half: [1, 1, $0, 1]) }
        for mask in masks {
            count = (count + 1) / 2
            mask.mask(valid: count, active: 1, padding: 0)
        }
        length = count
        let provider = try MLDictionaryFeatureProvider(dictionary: [
            "mel": mel, "m1": masks[0], "m2": masks[1], "m3": masks[2]
        ])
        let x = try front.prediction(from: provider).tensor("x_out", channels: 1280, width: 448)
        let rotation = try Rotary(rows: 448, width: 80)
        rotation.update(position: 0, count: 448)
        let attention = try MLMultiArray(half: [1, 1, 1, 448])
        let convolution = try MLMultiArray(half: [1, 1, 1, 448])
        attention.mask(valid: count, active: 0, padding: -10000)
        convolution.mask(valid: count, active: 1, padding: 0)
        input = try MLDictionaryFeatureProvider(dictionary: [
            "x": x, "attn_mask": attention, "conv_mask": convolution,
            "cos": rotation.cosine, "sin": rotation.sine
        ])
    }

    func predict(_ model: MLModel, save: URL?) throws -> Double {
        let start = DispatchTime.now().uptimeNanoseconds
        let result = try model.prediction(from: input)
        let elapsed = Double(DispatchTime.now().uptimeNanoseconds - start) / 1e6
        let x = try result.tensor("x_out", channels: 1280, width: 448)
        if let save {
            let row = x.strides[1].intValue
            let step = x.strides[3].intValue
            var output = [Float16]()
            output.reserveCapacity(1280 * length)
            x.withUnsafeBufferPointer(ofType: Float16.self) { src in
                for i in 0..<1280 {
                    for j in 0..<length { output.append(src[i * row + j * step]) }
                }
            }
            guard output.allSatisfy(\.isFinite) else { throw ModelError.invalidOutput("x_out") }
            try output.withUnsafeBytes { try Data($0).write(to: save) }
        }
        return elapsed
    }
}

@Test(.enabled(if: ProcessInfo.processInfo.environment["VIASR_WEIGHT_BLOCK"] != nil))
func weightRepresentation() async throws {
    let env = ProcessInfo.processInfo.environment
    let block = URL(filePath: try #require(env["VIASR_WEIGHT_BLOCK"]))
    let root = URL(filePath: try #require(env["VIASR_MODEL"]))
    let output = URL(filePath: try #require(env["VIASR_REPORT"]))
    let cpu = env["VIASR_CPU"] == "1"
    let config = MLModelConfiguration()
    config.computeUnits = cpu ? .cpuOnly : .cpuAndNeuralEngine
    let start = DispatchTime.now().uptimeNanoseconds
    let model = try MLModel(contentsOf: block, configuration: config)
    let elapsed = Double(DispatchTime.now().uptimeNanoseconds - start) / 1e6
    var report: [String: Any] = ["load_ms": elapsed]
    #if os(macOS)
    report["peak_load_bytes"] = try peakBytes()
    #endif
    let front = try MLModel(contentsOf: root.appending(path: "front.mlmodelc"), configuration: config)
    let audio = URL(filePath: try #require(env["VIASR_AUDIO"]))
    var clips = [audio.appending(path: "weather.wav")]
    if let directory = env["VIASR_CLIPS"] {
        let files = try FileManager.default.contentsOfDirectory(at: URL(filePath: directory), includingPropertiesForKeys: nil)
        clips += files.filter { $0.pathExtension == "wav" }.sorted { $0.path < $1.path }
    }
    var times = [Double]()
    for (i, url) in clips.enumerated() {
        try autoreleasepool {
            let sample = try BlockInput(audio: url, front: front)
            let save = output.deletingLastPathComponent().appending(path: "\(i).f16")
            let first = try sample.predict(model, save: save)
            if i == 0 {
                report["first_prediction_ms"] = first
                for _ in 0..<(cpu ? 3 : 11) {
                    times.append(try autoreleasepool { try sample.predict(model, save: nil) })
                }
            }
        }
    }
    report["clips"] = clips.map(\.lastPathComponent)
    report["prediction_ms"] = times.sorted()[times.count / 2]
    #if os(macOS)
    report["peak_bytes"] = try peakBytes()
    #endif
    if env["VIASR_PLAN"] == "1" {
        let plan = try await MLComputePlan.load(contentsOf: block, configuration: config)
        guard case .program(let program) = plan.modelStructure else { throw ModelError.invalidAsset("program") }
        let main = try #require(program.functions["main"])
        var ane = 0, other = 0
        for op in main.block.operations {
            guard let usage = plan.deviceUsage(for: op) else { continue }
            if case .neuralEngine = usage.preferred { ane += 1 } else { other += 1 }
        }
        report["preferred_ane"] = ane
        report["preferred_other"] = other
    }
    try JSONSerialization.data(withJSONObject: report, options: [.prettyPrinted, .sortedKeys]).write(to: output)
}
