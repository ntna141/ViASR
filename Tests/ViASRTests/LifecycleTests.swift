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
    engine = (first.policies?.offline as? Offline)?.engine
    #expect(engine != nil)
    #expect((second.policies?.offline as? Offline)?.engine === engine)
    first.unload()
    first.unload()
    #expect(!first.isLoaded)
    #expect(second.isLoaded)
    let reloaded: Transcript
    do {
        let dentist = audio.deletingLastPathComponent().appending(path: "dentist.wav")
        async let weather = first.transcribe(audio)
        async let appointment = second.transcribe(dentist)
        reloaded = try await weather
        let other = try await appointment
        #expect(other.text == "Reminder: Your appointment with the dentist is on Tuesday at 3 in the afternoon. Please bring your insurance card.")
    }
    #expect(first.isLoaded)
    #expect((first.policies?.offline as? Offline)?.engine === engine)
    first.unload()
    let transcript = try await second.transcribe(audio)
    #expect(reloaded == transcript)
    #expect(transcript.text == "Tomorrow will be sunny in the morning with clouds and light rain arriving in the evening.")
    let cpu = try await Transcriber.load(model: .viASR2B, inference: .cpu)
    #expect(cpu.inference == .cpu)
    #expect((cpu.policies?.offline as? Offline)?.engine !== engine)
    second.unload()
    #expect(engine == nil)
    let actual = try await cpu.transcribe(audio)
    #expect(actual.text == transcript.text)
    cpu.unload()
    #expect(try await Transcriber.isInstalled())
    let reopened = try await Transcriber.loadIfInstalled()
    #expect(reopened?.isLoaded == true)
}

@Test(.enabled(if: ProcessInfo.processInfo.environment["VIASR_LAZY"] != nil))
func oneLineTranscription() async throws {
    let env = ProcessInfo.processInfo.environment
    let audio = URL(filePath: try #require(env["VIASR_AUDIO"])).appending(path: "weather.wav")
    try #require(try await Transcriber.isInstalled())
    defer { Transcriber.shared.unload() }
    let transcript = try await Transcriber.transcribe(audio)
    #expect(transcript.text == "Tomorrow will be sunny in the morning with clouds and light rain arriving in the evening.")
    #expect(Transcriber.shared.isLoaded)
    Transcriber.shared.unload()
    #expect(!Transcriber.shared.isLoaded)
    let silence = try await Transcriber.transcribe([Float](repeating: 0, count: 16000), sampleRate: 16000)
    #expect(silence.text.isEmpty)
    let asr = Transcriber()
    #expect(!asr.isLoaded)
    #expect(try await asr.transcribe(audio) == transcript)
    asr.unload()
    try await asr.load()
    #expect(asr.isLoaded)
}
