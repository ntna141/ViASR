import CoreML
import Foundation

extension Fixed {
    static func profile(encoder: Encoder, decoder: Decoder, features: Features, clips: URL, blocks: [String]) throws {
        let inputs = try [(128, "vi_vn01.wav"), (448, "vi_vn05.wav")].map { width, name in
            let samples = try readAudio(clips.appending(path: name))
            let mel = try features.compute(samples[...])
            guard (mel.count <= 1024 * 128) == (width == 128) else { throw ModelError.invalidAudio }
            let text = try decoder.decode(encoder.encode(mel))
            guard !text.isEmpty else { throw ModelError.invalidOutput(name) }
            print("reference", name, text, separator: "\t")
            return (width, mel, text)
        }
        let clock = ContinuousClock()
        let graphs = ["front"] + blocks
        let columns = ["cycle", "width", "pass"] + graphs + ["predictions", "other", "encoder", "decoder"]
        print(columns.joined(separator: "\t"))
        for cycle in 0...24 {
            for (width, mel, expected) in inputs {
                for pass in 1...3 {
                    try autoreleasepool {
                        var times = [Double]()
                        times.reserveCapacity(graphs.count)
                        let start = clock.now
                        let encoded = try encoder.encode(mel) { model, input, options in
                            let begin = clock.now
                            let result = try model.prediction(from: input, options: options)
                            let end = clock.now
                            times.append((end - begin) / .milliseconds(1))
                            return result
                        }
                        let middle = clock.now
                        let text = try decoder.decode(encoded)
                        let end = clock.now
                        guard times.count == graphs.count, text == expected else {
                            throw ModelError.invalidOutput("cycle \(cycle) width \(width) pass \(pass)")
                        }
                        if cycle == 0 { return }
                        let predictions = times.reduce(0, +)
                        let total = (middle - start) / .milliseconds(1)
                        times += [predictions, total - predictions, total, (end - middle) / .milliseconds(1)]
                        print(cycle, width, pass, times.map { String($0) }.joined(separator: "\t"), separator: "\t")
                    }
                }
            }
        }
    }
}
