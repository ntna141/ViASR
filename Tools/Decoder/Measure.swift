import Foundation
import ViASR

@main struct Measure {
    static func main() async throws {
        let arguments = CommandLine.arguments.dropFirst()
        guard let model = arguments.first, let first = arguments.dropFirst().first else {
            throw CocoaError(.fileNoSuchFile)
        }
        let clock = ContinuousClock()
        let start = clock.now
        let asr = try await Transcriber.load(from: URL(filePath: model))
        let loaded = clock.now
        _ = try await asr.transcribe(URL(filePath: first))
        let warmed = clock.now
        for path in arguments.dropFirst() {
            let result = try await asr.transcribe(URL(filePath: path))
            print(URL(filePath: path).lastPathComponent, result.text)
        }
        print("load", loaded - start, "warmup", warmed - loaded, "offline", clock.now - warmed)
    }
}
