import ViASRInference

public enum DictationMode: Sendable {
    case finalOnly
    case interim
}

public enum DictationEvent: Sendable, Equatable {
    case interim(Segment)
    case final(Segment)
}

public struct DictationSession: Sendable {
    let session: Session

    public var events: some AsyncSequence<DictationEvent, any Error> {
        session.output.events
    }

    public var segments: some AsyncSequence<Segment, any Error> {
        session.output.segments
    }

    public func append(_ samples: [Float], sampleRate: Double) async throws {
        try await session.append(.validated(samples, sampleRate: sampleRate))
    }

    public func finish() async throws -> Transcript {
        try await session.finish()
    }

    public func cancel() async {
        await session.stop(CancellationError())
    }
}

actor Session {
    private typealias Decoder = Task<any DictationDecoder, Error>
    private typealias Append = Task<Void, Error>

    private enum State {
        case open(Decoder, pending: Append? = nil)
        case finishing(Decoder, pending: Append?, Task<[Phrase], Error>)
        case closed(Error?)

        var failure: Error? {
            guard case .closed(let error) = self else { return nil }
            return error
        }

        func input() throws -> (Decoder, Append?) {
            guard case .open(let decoder, let pending) = self else { throw failure ?? AudioError.sessionClosed }
            return (decoder, pending)
        }

        @discardableResult
        func cancelWork() -> Decoder? {
            if case .finishing(_, _, let work) = self { work.cancel() }
            switch self {
            case .open(let decoder, let pending), .finishing(let decoder, let pending, _):
                decoder.cancel()
                pending?.cancel()
                return decoder
            case .closed:
                return nil
            }
        }
    }

    nonisolated let output = DictationOutput()
    private let reservation: EngineCache.Reservation
    private let failures: AsyncStream<Error>.Continuation
    private var state: State

    init(cache: EngineCache, mode: DictationMode, onPause: Duration?) {
        let (errors, failures) = AsyncStream<Error>.makeStream(bufferingPolicy: .bufferingOldest(1))
        self.failures = failures
        reservation = EngineCache.Reservation(cache)
        state = .open(Task { [output, reservation] in
            do {
                let policies = try await reservation.resolve()
                try Task.checkCancellation()
                guard let policy = policies.dictation else { throw AudioError.dictationUnavailable }
                let revise: @Sendable (Phrase) async -> Void = { await output.revise($0) }
                return try policy.start(
                    onPause: onPause, emit: { await output.commit($0) },
                    interim: mode == .interim ? revise : nil,
                    onFailure: { failures.yield($0) }
                )
            } catch {
                failures.yield(error)
                throw error
            }
        })
        Task { [weak self] in
            for await error in errors {
                await self?.stop(error)
                break
            }
        }
    }

    deinit {
        failures.finish()
        if let decoder = state.cancelWork() {
            Task { [reservation, output] in
                await output.finish(throwing: CancellationError())
                _ = await decoder.result
                await reservation.release()
            }
        }
    }

    private func wait<T: Sendable>(_ task: Task<T, Error>) async throws -> T {
        do {
            let value = try await withTaskCancellationHandler {
                try await task.value
            } onCancel: { [state] in
                state.cancelWork()
            }
            try Task.checkCancellation()
            if let failure = state.failure { throw failure }
            return value
        } catch {
            await stop(error)
            throw state.failure ?? error
        }
    }

    func append(_ audio: PCM) async throws {
        let (decoder, pending) = try state.input()
        guard pending == nil else { throw AudioError.concurrentAppend }
        let work = Task {
            let processor = try await decoder.value
            try Task.checkCancellation()
            try await processor.append(audio)
        }
        state = .open(decoder, pending: work)
        try await wait(work)
        if case .open = state { state = .open(decoder) }
    }

    func finish() async throws -> Transcript {
        let (decoder, pending) = try state.input()
        let work = Task {
            try await pending?.value
            let processor = try await decoder.value
            try Task.checkCancellation()
            return try await processor.finish()
        }
        state = .finishing(decoder, pending: pending, work)
        let result = try await wait(work)
        guard case .finishing = state else { throw state.failure ?? CancellationError() }
        await stop(nil)
        return Transcript(result)
    }

    fileprivate func stop(_ error: Error?) async {
        guard let decoder = state.cancelWork() else { return }
        state = .closed(error)
        failures.finish()
        if error != nil, let processor = try? await decoder.value { await processor.cancel() }
        await reservation.release()
        await output.finish(throwing: error)
    }
}
