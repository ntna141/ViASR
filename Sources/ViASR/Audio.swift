import ViASRInference

actor Samples: AudioReader {
    private let audio: PCM
    private var position = 0

    init(_ audio: PCM) {
        self.audio = audio
    }

    func read() -> PCM? {
        guard position < audio.samples.count else { return nil }
        let end = min(position + 32768, audio.samples.count)
        defer { position = end }
        return PCM(Array(audio.samples[position..<end]), sampleRate: audio.sampleRate)
    }
}

public enum AudioError: Error {
    case invalidFormat
    case dictationUnavailable
    case invalidSampleRate
    case sessionClosed
    case concurrentAppend
}

extension PCM {
    static func validated(_ samples: [Float], sampleRate: Double) throws -> PCM {
        guard sampleRate.isFinite, sampleRate > 0 else { throw AudioError.invalidSampleRate }
        return PCM(samples, sampleRate: sampleRate)
    }
}
