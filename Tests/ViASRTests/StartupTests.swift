#if os(macOS)
import Foundation
import Testing
@testable import ViASR
@testable import ViASR2B

@Test(.enabled(if: ProcessInfo.processInfo.environment["VIASR_STARTUP"] != nil))
func cachedStartup() async throws {
    let env = ProcessInfo.processInfo.environment
    let audio = URL(filePath: try #require(env["VIASR_AUDIO"])).appending(path: "weather.wav")
    let output = URL(filePath: try #require(env["VIASR_STARTUP"]))
    let start = DispatchTime.now().uptimeNanoseconds
    let transcriber = try await Transcriber.load()
    let ready = DispatchTime.now().uptimeNanoseconds
    let peak = try peakBytes()
    let transcript = try await transcriber.transcribe(audio)
    let finished = DispatchTime.now().uptimeNanoseconds
    #expect(transcript.text == "Tomorrow will be sunny in the morning with clouds and light rain arriving in the evening.")
    let peakAfterTranscript = try peakBytes()
    let engine = try #require((await transcriber.cache.policies?.offline as? Offline)?.engine)
    let beforeReuse = DispatchTime.now().uptimeNanoseconds
    let reused = try await Transcriber.load()
    let afterReuse = DispatchTime.now().uptimeNanoseconds
    let installed = try await Transcriber.loadIfInstalled()
    #expect((await reused.cache.policies?.offline as? Offline)?.engine === engine)
    #expect((await installed?.cache.policies?.offline as? Offline)?.engine === engine)
    let report: [String: Any] = [
        "load_ms": Double(ready - start) / 1e6,
        "first_transcript_ms": Double(finished - start) / 1e6,
        "peak_load_bytes": peak,
        "peak_bytes": peakAfterTranscript,
        "reuse_ms": Double(afterReuse - beforeReuse) / 1e6
    ]
    try JSONSerialization.data(withJSONObject: report, options: [.prettyPrinted, .sortedKeys]).write(to: output)
}
#endif
