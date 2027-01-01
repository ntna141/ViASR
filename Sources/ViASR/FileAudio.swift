import Accelerate
import AVFoundation
import ViASRInference

struct FileAudio: AudioIO {
    @concurrent func open(_ url: URL) async throws -> any AudioReader {
        try FileReader(url: url)
    }

    func microphone(into sink: @escaping @Sendable (PCM) async throws -> Void) async throws -> any Microphone {
        throw AudioError.dictationUnavailable
    }
}

private actor FileReader: AudioReader {
    private let file: AVAudioFile
    private let buffer: AVAudioPCMBuffer

    init(url: URL) throws {
        let file = try AVAudioFile(forReading: url, commonFormat: .pcmFormatFloat32, interleaved: false)
        guard let buffer = AVAudioPCMBuffer(pcmFormat: file.processingFormat, frameCapacity: 32768) else {
            throw AudioError.invalidFormat
        }
        self.file = file
        self.buffer = buffer
    }

    func read() throws -> PCM? {
        guard file.framePosition < file.length else { return nil }
        try file.read(into: buffer, frameCount: buffer.frameCapacity)
        let count = Int(buffer.frameLength)
        guard count > 0 else { return nil }
        let channels = Int(buffer.format.channelCount)
        guard channels > 0, let data = buffer.floatChannelData else { throw AudioError.invalidFormat }
        var mono = Array(UnsafeBufferPointer(start: data[0], count: count))
        if channels > 1 {
            for i in 1..<channels { vDSP_vadd(mono, 1, data[i], 1, &mono, 1, vDSP_Length(count)) }
            var scale = 1 / Float(channels)
            vDSP_vsmul(mono, 1, &scale, &mono, 1, vDSP_Length(count))
        }
        return PCM(mono, sampleRate: buffer.format.sampleRate)
    }
}
