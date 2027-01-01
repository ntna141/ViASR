import ViASRInference

actor DictationOutput {
    private enum Entry: Sendable {
        case preview(Duration)
        case final(Segment)
    }

    private var latest: Segment?
    private let updates = AsyncThrowingStream<Entry, Error>.makeStream()
    private let committed = AsyncThrowingStream<Segment, Error>.makeStream()

    nonisolated var segments: AsyncThrowingStream<Segment, Error> { committed.stream }

    nonisolated var events: some AsyncSequence<DictationEvent, any Error> {
        updates.stream.compactMap { entry in
            switch entry {
            case .final(let segment):
                return DictationEvent.final(segment)
            case .preview(let start):
                return await self.takePreview(start)
            }
        }
    }

    private func takePreview(_ start: Duration) -> DictationEvent? {
        guard let latest, latest.range.lowerBound == start else { return nil }
        self.latest = nil
        return .interim(latest)
    }

    func revise(_ phrase: Phrase) {
        let start = phrase.range.lowerBound
        let notify = latest?.range.lowerBound != start
        latest = Segment(phrase)
        if notify { updates.continuation.yield(.preview(start)) }
    }

    func commit(_ phrase: Phrase) {
        latest = nil
        let segment = Segment(phrase)
        updates.continuation.yield(.final(segment))
        committed.continuation.yield(segment)
    }

    func finish(throwing error: Error?) {
        if error != nil { latest = nil }
        updates.continuation.finish(throwing: error)
        committed.continuation.finish(throwing: error)
    }
}
