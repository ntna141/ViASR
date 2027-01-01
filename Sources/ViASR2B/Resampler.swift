@preconcurrency import AVFoundation

struct Resampler {
    let rate: Double
    private let converter: AVAudioConverter?
    private let output: AVAudioPCMBuffer?

    init(rate: Double) throws {
        self.rate = rate
        if rate == Double(Engine.sampleRate) {
            converter = nil
            output = nil
            return
        }
        guard (1000...768_000).contains(rate),
              let source = AVAudioFormat(standardFormatWithSampleRate: rate, channels: 1),
              let target = AVAudioFormat(standardFormatWithSampleRate: Double(Engine.sampleRate), channels: 1),
              let converter = AVAudioConverter(from: source, to: target),
              let output = AVAudioPCMBuffer(pcmFormat: target, frameCapacity: 16384)
        else { throw ModelError.invalidAudio }
        converter.sampleRateConverterQuality = AVAudioQuality.max.rawValue
        self.converter = converter
        self.output = output
    }

    func append(_ samples: [Float]?, to result: inout [Float]) throws {
        guard let converter, let output else {
            if let samples { result.append(contentsOf: samples) }
            return
        }
        let input: AVAudioPCMBuffer?
        if let samples {
            guard !samples.isEmpty else { return }
            let count = AVAudioFrameCount(samples.count)
            guard let buffer = AVAudioPCMBuffer(pcmFormat: converter.inputFormat, frameCapacity: count),
                  let channel = buffer.floatChannelData else { throw ModelError.invalidAudio }
            buffer.frameLength = count
            samples.withUnsafeBufferPointer { channel[0].update(from: $0.baseAddress!, count: samples.count) }
            input = buffer
        } else {
            input = nil
        }
        nonisolated(unsafe) var sent = false
        while true {
            try Task.checkCancellation()
            var failure: NSError?
            output.frameLength = 0
            let status = converter.convert(to: output, error: &failure) { _, state in
                guard let input else { state.pointee = .endOfStream; return nil }
                guard !sent else { state.pointee = .noDataNow; return nil }
                sent = true
                state.pointee = .haveData
                return input
            }
            if let failure { throw failure }
            guard status != .error, let channel = output.floatChannelData else { throw ModelError.invalidAudio }
            result.append(contentsOf: UnsafeBufferPointer(start: channel[0], count: Int(output.frameLength)))
            if status != .haveData { return }
            guard output.frameLength > 0 else { throw ModelError.invalidAudio }
        }
    }
}
