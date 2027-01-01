import AVFoundation
import Darwin
import ViASR

private func mono(_ buffer: AVAudioPCMBuffer) throws -> [Float] {
    let count = Int(buffer.frameLength)
    let channels = Int(buffer.format.channelCount)
    guard let data = buffer.floatChannelData, channels > 0, buffer.stride == 1 else {
        throw Failure("Expected non-interleaved Float32 audio")
    }
    var samples = Array(UnsafeBufferPointer(start: data[0], count: count))
    if channels > 1 {
        for channel in 1..<channels {
            for index in samples.indices { samples[index] += data[channel][index] }
        }
        for index in samples.indices { samples[index] /= Float(channels) }
    }
    return samples
}

private struct Recording {
    let file: AVAudioFile

    init?(_ url: URL?, rate: Double) throws {
        guard let url else { return nil }
        guard let format = AVAudioFormat(standardFormatWithSampleRate: rate, channels: 1) else {
            throw Failure("Invalid sample rate")
        }
        try FileManager.default.createDirectory(at: url.deletingLastPathComponent(), withIntermediateDirectories: true)
        let descriptor = open(url.path, O_CREAT | O_EXCL | O_WRONLY, 0o600)
        guard descriptor >= 0 else { throw Failure("Cannot create a new file at \(url.path)") }
        close(descriptor)
        file = try AVAudioFile(forWriting: url, settings: format.settings)
        status("Saving audio to \(url.path)\n")
    }

    func write(_ samples: [Float]) throws {
        let frames = AVAudioFrameCount(samples.count)
        guard let buffer = AVAudioPCMBuffer(pcmFormat: file.processingFormat, frameCapacity: frames),
              let data = buffer.floatChannelData else { throw Failure("Cannot allocate recording buffer") }
        buffer.frameLength = frames
        data[0].update(from: samples, count: samples.count)
        try file.write(from: buffer)
    }
}

func replay(_ url: URL, output: URL?, session: DictationSession) async throws {
    let file = try AVAudioFile(forReading: url, commonFormat: .pcmFormatFloat32, interleaved: false)
    let format = file.processingFormat
    let rate = format.sampleRate
    guard let buffer = AVAudioPCMBuffer(pcmFormat: format, frameCapacity: AVAudioFrameCount(rate / 10)) else {
        throw Failure("Cannot read \(url.path)")
    }
    let recording = try Recording(output, rate: rate)
    defer { recording?.file.close() }
    status("Replaying \(url.path)\n")
    let start = ContinuousClock.now
    while file.framePosition < file.length {
        try file.read(into: buffer, frameCount: buffer.frameCapacity)
        guard buffer.frameLength > 0 else { break }
        let samples = try mono(buffer)
        try await Task.sleep(until: start + .seconds(Double(file.framePosition) / rate), clock: .continuous)
        try recording?.write(samples)
        try await session.append(samples, sampleRate: rate)
    }
}

func record(output: URL?, session: DictationSession) async throws {
    let engine = AVAudioEngine()
    let input = engine.inputNode
    let format = input.outputFormat(forBus: 0)
    let rate = format.sampleRate
    guard rate > 0, format.channelCount > 0 else { throw Failure("No microphone available") }

    let (audio, sink) = AsyncThrowingStream<[Float], Error>.makeStream(bufferingPolicy: .bufferingOldest(256))
    input.installTap(onBus: 0, bufferSize: 2048, format: format) { @Sendable buffer, _ in
        guard buffer.frameLength > 0 else { return }
        do {
            if case .dropped = sink.yield(try mono(buffer)) {
                sink.finish(throwing: Failure("Audio queue full. Recording stopped."))
            }
        } catch {
            sink.finish(throwing: error)
        }
    }
    defer {
        engine.stop()
        input.removeTap(onBus: 0)
        sink.finish()
    }
    let changed = NotificationCenter.default.addObserver(
        forName: .AVAudioEngineConfigurationChange, object: engine, queue: nil
    ) { _ in sink.finish(throwing: Failure("Audio device changed. Start dictation again.")) }
    defer { NotificationCenter.default.removeObserver(changed) }

    let previous = signal(SIGINT, SIG_IGN)
    let interrupt = DispatchSource.makeSignalSource(signal: SIGINT, queue: .main)
    interrupt.setEventHandler { sink.finish() }
    interrupt.resume()
    defer {
        interrupt.cancel()
        signal(SIGINT, previous)
    }
    let keyboard = isatty(STDIN_FILENO) == 1 ? DispatchSource.makeReadSource(fileDescriptor: STDIN_FILENO, queue: .main) : nil
    keyboard?.setEventHandler {
        _ = readLine()
        sink.finish()
    }
    keyboard?.resume()
    defer { keyboard?.cancel() }

    try engine.start()
    let recording = try Recording(output, rate: rate)
    defer { recording?.file.close() }
    status("Listening. Press Return or Ctrl+C to finish.\n")
    for try await samples in audio {
        try recording?.write(samples)
        try await session.append(samples, sampleRate: rate)
    }
}
