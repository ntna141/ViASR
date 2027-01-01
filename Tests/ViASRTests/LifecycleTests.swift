import Foundation
import Testing
@testable import ViASR
@testable import ViASR2B

@Test func selectsBackend() {
    let automatic = ModelRegistry.resolve(.viASR2B, .automatic)
    let ane = ModelRegistry.resolve(.viASR2B, .ane)
    let cpu = ModelRegistry.resolve(.viASR2B, .cpu)
    #expect(automatic.inference == .ane)
    #expect(automatic.provider as? Backend == .ane)
    #expect(ane.provider as? Backend == .ane)
    #expect(cpu.provider as? Backend == .cpu)
}

@Test(.enabled(if: ProcessInfo.processInfo.environment["VIASR_LIFECYCLE"] != nil))
func installedBackends() async throws {
    let env = ProcessInfo.processInfo.environment
    let audio = URL(filePath: try #require(env["VIASR_AUDIO"])).appending(path: "weather.wav")
    try #require(try await Transcriber.isInstalled())
    try await Transcriber.download(model: .viASR2B, inference: .ane)
    #expect(try await Transcriber.isInstalled(inference: .cpu))
    let first = try await Transcriber.load()
    let other = try await Transcriber.loadIfInstalled(model: .viASR2B, inference: .ane)
    let second = try #require(other)
    #expect(first.model == .viASR2B)
    #expect(first.inference == .ane)
    weak var engine: Engine?
    engine = (await first.cache.policies?.offline as? Offline)?.engine
    #expect(engine != nil)
    #expect((await second.cache.policies?.offline as? Offline)?.engine === engine)
    await first.unload()
    await first.unload()
    #expect(await first.isLoaded == false)
    #expect(await second.isLoaded)
    let reloaded: Transcript
    do {
        let dentist = audio.deletingLastPathComponent().appending(path: "dentist.wav")
        async let weather = first.transcribe(audio)
        async let appointment = second.transcribe(dentist)
        reloaded = try await weather
        let other = try await appointment
        #expect(other.text == "Reminder: Your appointment with the dentist is on Tuesday at 3 in the afternoon. Please bring your insurance card.")
    }
    #expect(await first.isLoaded)
    #expect((await first.cache.policies?.offline as? Offline)?.engine === engine)
    await first.unload()
    let transcript = try await second.transcribe(audio)
    #expect(reloaded == transcript)
    #expect(transcript.text == "Tomorrow will be sunny in the morning with clouds and light rain arriving in the evening.")
    let cpu = try await Transcriber.load(model: .viASR2B, inference: .cpu)
    #expect(cpu.inference == .cpu)
    #expect((await cpu.cache.policies?.offline as? Offline)?.engine !== engine)
    await second.unload()
    #expect(engine == nil)
    let actual = try await cpu.transcribe(audio)
    #expect(actual.text == transcript.text)
    await cpu.unload()
    #expect(try await Transcriber.isInstalled())
    let reopened = try await Transcriber.loadIfInstalled()
    #expect(await reopened?.isLoaded == true)
}

@Test(.enabled(if: ProcessInfo.processInfo.environment["VIASR_LAZY"] != nil))
func oneLineTranscription() async throws {
    let env = ProcessInfo.processInfo.environment
    let audio = URL(filePath: try #require(env["VIASR_AUDIO"])).appending(path: "weather.wav")
    try #require(try await Transcriber.isInstalled())
    let transcript = try await Transcriber.transcribe(audio)
    #expect(transcript.text == "Tomorrow will be sunny in the morning with clouds and light rain arriving in the evening.")
    #expect(await Transcriber.shared.isLoaded)
    await Transcriber.shared.unload()
    #expect(await Transcriber.shared.isLoaded == false)
    let silence = try await Transcriber.transcribe([Float](repeating: 0, count: 16000), sampleRate: 16000)
    await Transcriber.shared.unload()
    #expect(silence.text.isEmpty)
    let asr = Transcriber()
    #expect(await asr.isLoaded == false)
    #expect(try await asr.transcribe(audio) == transcript)
    await asr.unload()
    try await asr.load()
    #expect(await asr.isLoaded)
}
