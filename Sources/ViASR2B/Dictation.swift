import Foundation
import ViASRInference

struct Dictation: DictationPolicy {
    let engine: Engine

    func start(
        onPause: Duration?,
        emit: @escaping @Sendable (Phrase) async -> Void,
        interim: (@Sendable (Phrase) async -> Void)?,
        onFailure: @escaping @Sendable (Error) -> Void
    ) throws -> any DictationDecoder {
        try PhraseDecoder(
            onPause: onPause, detect: SileroVAD().probability, emit: emit, interim: interim, onFailure: onFailure
        ) {
            try await engine.recognize($0, draft: $1)
        }
    }
}

actor PhraseDecoder: DictationDecoder {
    private let recognize: @Sendable (ArraySlice<Float>, [Int]) async throws -> Hypothesis
    private let detect: (ArraySlice<Float>) -> Float
    private let emit: @Sendable (Phrase) async -> Void
    private let revise: (@Sendable (Phrase) async -> Void)?
    private let onFailure: @Sendable (Error) -> Void
    private var converter: Resampler?
    private var speech: SpeechBuffer
    private var result = [Phrase]()
    private var previewPolicy = PreviewPolicy()
    private var schedule = RecognitionState.idle
    private var previewTask: Task<Hypothesis?, Never>?
    private var finalTask: Task<Void, Never>?
    private var failure: Error?

    init(
        onPause: Duration?, detect: sending @escaping (ArraySlice<Float>) -> Float,
        emit: @escaping @Sendable (Phrase) async -> Void,
        interim: (@Sendable (Phrase) async -> Void)? = nil,
        onFailure: @escaping @Sendable (Error) -> Void = { _ in },
        recognize: @escaping @Sendable (ArraySlice<Float>, [Int]) async throws -> Hypothesis
    ) {
        self.detect = detect
        self.recognize = recognize
        self.emit = emit
        self.revise = interim
        self.onFailure = onFailure
        speech = SpeechBuffer(onPause: onPause)
    }

    deinit {
        previewTask?.cancel()
        finalTask?.cancel()
    }

    func append(_ audio: PCM) async throws {
        try checkActive()
        guard audio.samples.allSatisfy(\.isFinite) else { throw ModelError.invalidAudio }
        guard !audio.samples.isEmpty else { return }
        if converter == nil { converter = try Resampler(rate: audio.sampleRate) }
        guard let converter, converter.rate == audio.sampleRate else { throw ModelError.invalidAudio }
        let size = Int(audio.sampleRate / 2)
        for index in stride(from: 0, to: audio.samples.count, by: size) {
            try checkActive()
            let chunk = audio.samples.count <= size ? audio.samples : Array(audio.samples[index...].prefix(size))
            try converter.append(chunk, to: &speech.samples)
            try await drain(finishing: false)
        }
        await schedulePreview()
    }

    func finish() async throws -> [Phrase] {
        try checkActive()
        try converter?.append(nil, to: &speech.samples)
        try await drain(finishing: true)
        while case .finalizing = schedule, let active = finalTask {
            try await wait(for: active)
        }
        if case .previewing = schedule, let pending = previewTask {
            pending.cancel()
            _ = await pending.value
            if case .previewing = schedule {
                previewTask = nil
                schedule = .idle
            }
        }
        try checkActive()
        return result
    }

    func cancel() async {
        guard failure == nil else { return }
        failure = CancellationError()
        let pendingPreview = previewTask
        let pendingFinal = finalTask
        previewTask = nil
        finalTask = nil
        await apply(.fail)
        pendingPreview?.cancel()
        pendingFinal?.cancel()
        _ = await pendingPreview?.value
        await pendingFinal?.value
    }

    private func checkActive() throws {
        if let failure { throw failure }
        try Task.checkCancellation()
    }

    private func wait(for task: Task<Void, Never>) async throws {
        await withTaskCancellationHandler {
            await task.value
        } onCancel: {
            task.cancel()
        }
        try checkActive()
    }

    private func drain(finishing: Bool) async throws {
        while let window = speech.next(finishing: finishing, detect: detect) {
            while case .finalizing(queued: .some) = schedule, let active = finalTask {
                try await wait(for: active)
            }
            try checkActive()
            let cached = previewPolicy.exactHit(for: window.key)?.text
            let draft = previewPolicy.draft(for: window.key)
            await apply(.finalize(window, cachedText: cached, draft: draft))
        }
    }

    private func schedulePreview() async {
        guard revise != nil, case .idle = schedule,
              let candidate = speech.previewCandidate(after: previewPolicy.next),
              let key = previewPolicy.prepare(candidate: candidate, limit: SpeechBuffer.previewLimit),
              let window = speech.slice(for: key, end: candidate.end)
        else { return }
        let draft = previewPolicy.draft(for: window.key)
        await apply(.requestPreview(window, draft: draft, isPause: candidate.isPause))
    }

    private func apply(_ event: RecognitionEvent) async {
        let (nextState, effects) = RecognitionSchedule.transition(schedule, event)
        schedule = nextState
        for effect in effects {
            await execute(effect)
        }
    }

    private func execute(_ effect: RecognitionEffect) async {
        switch effect {
        case .startPreview(let window, let draft, let isPause):
            previewTask = Task<Hypothesis?, Never>(priority: .utility) { [weak self, recognize] in
                let start = ContinuousClock.now
                let prediction = try? await recognize(window.samples, draft)
                await self?.updatePreview(prediction, window: window, isPause: isPause, elapsed: start.duration(to: .now))
                return prediction
            }

        case .emitCached(let text, let range):
            await deliver(text, range: range)

        case .startFinal(let window, let draft, let handoff):
            let pending = previewTask
            previewTask = nil
            if handoff == .cancel { pending?.cancel() }
            finalTask = Task { [weak self, recognize] in
                do {
                    let text: String
                    switch handoff {
                    case .adopt:
                        let reused = await withTaskCancellationHandler {
                            await pending?.value
                        } onCancel: {
                            pending?.cancel()
                        }
                        try Task.checkCancellation()
                        if let reused {
                            text = reused.text
                        } else {
                            text = try await recognize(window.samples, draft).text
                        }
                    case .cancel:
                        _ = await pending?.value
                        try Task.checkCancellation()
                        text = try await recognize(window.samples, draft).text
                    case .none:
                        try Task.checkCancellation()
                        text = try await recognize(window.samples, draft).text
                    }
                    try Task.checkCancellation()
                    await self?.complete(text, range: window.range)
                } catch {
                    await self?.fail(error)
                }
            }

        case .schedulePreview:
            await schedulePreview()

        case .cancelAll:
            previewTask?.cancel()
            finalTask?.cancel()
        }
    }

    private func updatePreview(
        _ prediction: Hypothesis?, window: SpeechWindow, isPause: Bool, elapsed: Duration
    ) async {
        guard case .previewing(let key) = schedule, key == window.key else { return }
        previewPolicy.markAttempted(window.key)
        if !Task.isCancelled,
           let phrase = previewPolicy.record(prediction, window: window, isPause: isPause, elapsed: elapsed) {
            await revise?(phrase)
        }
        guard case .previewing(let current) = schedule, current == window.key else { return }
        previewTask = nil
        await apply(.previewDone(window.key))
    }

    private func deliver(_ text: String, range: Range<Duration>) async {
        guard failure == nil else { return }
        if let revise, let clear = previewPolicy.finish(text, range: range) {
            await revise(clear)
        }
        guard failure == nil else { return }
        if !text.isEmpty {
            let phrase = Phrase(text: text, range: range)
            result.append(phrase)
            await emit(phrase)
        }
    }

    private func complete(_ text: String, range: Range<Duration>) async {
        guard case .finalizing = schedule else { return }
        await deliver(text, range: range)
        guard case .finalizing = schedule else { return }
        finalTask = nil
        await apply(.finalDone)
    }

    private func fail(_ error: Error) async {
        guard failure == nil else { return }
        failure = error
        await apply(.fail)
        previewTask = nil
        finalTask = nil
        onFailure(error)
    }
}
