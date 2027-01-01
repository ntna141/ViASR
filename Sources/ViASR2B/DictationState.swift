import Foundation
import ViASRInference

struct SliceKey: Equatable, Sendable {
    let offset: Int
    let count: Int
}

struct SpeechWindow: Equatable, Sendable {
    let samples: ArraySlice<Float>
    let range: Range<Duration>
    let key: SliceKey
}

struct PreviewCandidate: Equatable, Sendable {
    let phraseOffset: Int
    let end: Int
    let isPause: Bool
}

enum PreviewHandoff: Equatable, Sendable {
    case none
    case adopt
    case cancel
}

enum RecognitionState: Equatable, Sendable {
    case idle
    case previewing(SliceKey)
    case finalizing(queued: SpeechWindow?)
    case failed
}

enum RecognitionEvent: Equatable, Sendable {
    case requestPreview(SpeechWindow, draft: [Int], isPause: Bool)
    case previewDone(SliceKey)
    case finalize(SpeechWindow, cachedText: String?, draft: [Int])
    case finalDone
    case fail
}

enum RecognitionEffect: Equatable, Sendable {
    case startPreview(SpeechWindow, draft: [Int], isPause: Bool)
    case emitCached(text: String, range: Range<Duration>)
    case startFinal(SpeechWindow, draft: [Int], preview: PreviewHandoff)
    case schedulePreview
    case cancelAll
}

enum RecognitionSchedule {
    static func transition(
        _ state: RecognitionState,
        _ event: RecognitionEvent
    ) -> (RecognitionState, [RecognitionEffect]) {
        switch (state, event) {
        case (.idle, .requestPreview(let window, let draft, let isPause)):
            return (.previewing(window.key), [.startPreview(window, draft: draft, isPause: isPause)])
        case (.previewing(let active), .previewDone(let key)) where active == key:
            return (.idle, [.schedulePreview])
        case (.idle, .finalize(let window, cachedText: let text?, _)):
            return (.idle, [.emitCached(text: text, range: window.range)])
        case (.idle, .finalize(let window, cachedText: nil, let draft)):
            return (.finalizing(queued: nil), [.startFinal(window, draft: draft, preview: .none)])
        case (.previewing(let active), .finalize(let window, _, let draft)):
            let handoff: PreviewHandoff = active == window.key ? .adopt : .cancel
            return (.finalizing(queued: nil), [.startFinal(window, draft: draft, preview: handoff)])
        case (.finalizing(queued: nil), .finalize(let window, _, _)):
            return (.finalizing(queued: window), [])
        case (.finalizing(queued: let next?), .finalDone):
            return (.finalizing(queued: nil), [.startFinal(next, draft: [], preview: .none)])
        case (.finalizing(queued: nil), .finalDone):
            return (.idle, [.schedulePreview])
        case (.failed, .fail):
            return (.failed, [])
        case (_, .fail):
            return (.failed, [.cancelAll])
        default:
            return (state, [])
        }
    }
}

enum PreviewWindow: Equatable, Sendable {
    case wholePhrase
    case tail(anchor: Int, prefix: String)

    var prefix: String {
        guard case .tail(_, let text) = self else { return "" }
        return text
    }

    func startOffset(phraseOffset: Int) -> Int {
        switch self {
        case .wholePhrase: phraseOffset
        case .tail(let anchor, _): anchor
        }
    }
}

struct CachedPreview: Equatable, Sendable {
    let key: SliceKey
    let hypothesis: Hypothesis
}

struct PauseSnapshot: Equatable, Sendable {
    let key: SliceKey
    let text: String
}

struct TailCache: Equatable, Sendable {
    var attempted: SliceKey?
    var latest: CachedPreview?
    var lastPause: PauseSnapshot?
}

struct PreviewPolicy: Equatable, Sendable {
    private(set) var next = Duration.milliseconds(500)
    private(set) var window = PreviewWindow.wholePhrase
    private(set) var tail = TailCache()
    private var previous = ""

    func draft(for key: SliceKey) -> [Int] {
        guard let latest = tail.latest, latest.key.offset == key.offset else { return [] }
        return latest.hypothesis.ids
    }

    func exactHit(for key: SliceKey) -> Hypothesis? {
        guard let latest = tail.latest, latest.key == key else { return nil }
        return latest.hypothesis
    }

    mutating func markAttempted(_ key: SliceKey) {
        tail.attempted = key
    }

    mutating func prepare(candidate: PreviewCandidate, limit: Int) -> SliceKey? {
        rollIfNeeded(candidate: candidate, limit: limit)
        let start = window.startOffset(phraseOffset: candidate.phraseOffset)
        let count = candidate.end - start
        guard count >= 320 else { return nil }
        let key = SliceKey(offset: start, count: count)
        guard key != tail.attempted else { return nil }
        return key
    }

    mutating func rollIfNeeded(candidate: PreviewCandidate, limit: Int) {
        let start = window.startOffset(phraseOffset: candidate.phraseOffset)
        guard candidate.end - start > limit else { return }
        if let pause = tail.lastPause {
            let pauseEnd = pause.key.offset + pause.key.count
            if pauseEnd > start && candidate.end - pauseEnd <= limit {
                window = .tail(anchor: pauseEnd, prefix: Self.join(window.prefix, pause.text))
                tail = TailCache()
                return
            }
        }
        if let latest = tail.latest {
            let latestEnd = latest.key.offset + latest.key.count
            if latestEnd > start && candidate.end - latestEnd <= limit {
                window = .tail(anchor: latestEnd, prefix: Self.join(window.prefix, latest.hypothesis.text))
                tail = TailCache()
                return
            }
            window = .tail(anchor: candidate.end - limit, prefix: Self.join(window.prefix, latest.hypothesis.text))
            tail = TailCache()
            return
        }
        window = .tail(anchor: candidate.end - limit, prefix: window.prefix)
        tail = TailCache()
    }

    mutating func record(
        _ prediction: Hypothesis?, window slice: SpeechWindow, isPause: Bool, elapsed: Duration
    ) -> Phrase? {
        next = slice.range.upperBound - slice.range.lowerBound + max(.milliseconds(300), elapsed * 2)
        guard let prediction else { return nil }
        tail.latest = CachedPreview(key: slice.key, hypothesis: prediction)
        if isPause { tail.lastPause = PauseSnapshot(key: slice.key, text: prediction.text) }
        let combined = Self.join(window.prefix, prediction.text)
        guard combined != previous else { return nil }
        previous = combined
        return Phrase(text: previous, range: slice.range)
    }

    mutating func finish(_ text: String, range: Range<Duration>) -> Phrase? {
        let clear = text.isEmpty && !previous.isEmpty
        self = PreviewPolicy()
        return clear ? Phrase(text: "", range: range) : nil
    }

    private static func join(_ head: String, _ tail: String) -> String {
        if head.isEmpty { return tail }
        if tail.isEmpty { return head }
        return head + " " + tail
    }
}

struct SpeechConfig: Equatable, Sendable {
    let pause: Int
    let trailingKeep: Int
    let preRoll: Int
    let limit: Int
    let searchStart: Int
    let sampleRate: Int
}

enum SpeechPhase: Equatable, Sendable {
    case waiting
    case speaking(scores: [FrameScore])
    case pausing(quiet: Int, scores: [FrameScore])

    func previewCandidate(offset: Int, cursor: Int, after minimum: Duration, config: SpeechConfig) -> PreviewCandidate? {
        switch self {
        case .waiting:
            return nil
        case .speaking:
            guard Duration.seconds(cursor) / config.sampleRate >= minimum else { return nil }
            return PreviewCandidate(phraseOffset: offset, end: offset + cursor, isPause: false)
        case .pausing(let quiet, _):
            guard config.pause > config.trailingKeep, quiet >= config.trailingKeep else { return nil }
            let trimmed = cursor - (quiet - config.trailingKeep)
            return PreviewCandidate(phraseOffset: offset, end: offset + trimmed, isPause: true)
        }
    }

    func step(cursor: Int, count: Int, probability: Float, config: SpeechConfig) -> (SpeechPhase, SpeechStep) {
        switch self {
        case .waiting:
            if probability >= 0.5 {
                let drop = max(0, cursor - config.preRoll)
                let start = cursor - drop
                let frame = FrameScore(start: start, end: start + count, probability: probability)
                return (.speaking(scores: [frame]), drop > 0 ? .discard(drop) : .none)
            }
            let nextCursor = cursor + count
            let drop = nextCursor >= config.sampleRate ? nextCursor - config.preRoll : 0
            return (.waiting, drop > 0 ? .discard(drop) : .none)

        case .speaking(var scores):
            scores.append(FrameScore(start: cursor, end: cursor + count, probability: probability))
            if probability >= 0.35 {
                return (.speaking(scores: scores), .none)
            }
            if count >= config.pause {
                return (.waiting, .emit(count: cursor + count, trim: max(0, count - config.trailingKeep), forced: false))
            }
            return (.pausing(quiet: count, scores: scores), .none)

        case .pausing(let quiet, var scores):
            scores.append(FrameScore(start: cursor, end: cursor + count, probability: probability))
            if probability >= 0.35 {
                return (.speaking(scores: scores), .none)
            }
            let nextQuiet = quiet + count
            if nextQuiet >= config.pause {
                return (.waiting, .emit(count: cursor + count, trim: max(0, nextQuiet - config.trailingKeep), forced: false))
            }
            return (.pausing(quiet: nextQuiet, scores: scores), .none)
        }
    }

    func split(cursor: Int, config: SpeechConfig) -> (SpeechPhase, SpeechStep) {
        let scores: [FrameScore]
        switch self {
        case .waiting:
            scores = []
        case .speaking(let current), .pausing(_, let current):
            scores = current
        }
        let cut = AudioWindow.bestCut(in: scores, searchStart: config.searchStart)
        let shifted = scores.compactMap { entry -> FrameScore? in
            guard entry.end > cut else { return nil }
            return FrameScore(start: max(0, entry.start - cut), end: entry.end - cut, probability: entry.probability)
        }
        let remaining = cursor - cut
        let nextPhase: SpeechPhase
        switch self {
        case .pausing(let quiet, _) where remaining > quiet:
            nextPhase = .pausing(quiet: quiet, scores: shifted)
        case .speaking where remaining > 0:
            nextPhase = .speaking(scores: shifted)
        default:
            nextPhase = .waiting
        }
        return (nextPhase, .emit(count: cut, trim: 0, forced: true))
    }

    func finish(cursor: Int, config: SpeechConfig) -> (SpeechPhase, SpeechStep?) {
        switch self {
        case .waiting:
            return (.waiting, nil)
        case .speaking:
            return (.waiting, .emit(count: cursor, trim: 0, forced: false))
        case .pausing(let quiet, _):
            return (.waiting, .emit(count: cursor, trim: max(0, quiet - config.trailingKeep), forced: false))
        }
    }
}

enum SpeechStep: Equatable, Sendable {
    case none
    case discard(Int)
    case emit(count: Int, trim: Int, forced: Bool)
}

struct SpeechBuffer {
    static let defaultPause = Duration.seconds(6)
    static let previewLimit = 1024 * 160
    private static let frame = SileroVAD.frameSize
    private static let preRoll = Engine.sampleRate / 5
    private static let trailingKeep = 12 * SileroVAD.frameSize

    private let config: SpeechConfig
    private var offset = 0
    private var cursor = 0
    private var phase = SpeechPhase.waiting
    private(set) var forcedSplits = 0
    var samples = [Float]()

    init(onPause: Duration?, limit: Int = AudioWindow.limit, searchStart: Int = AudioWindow.searchStart) {
        let duration = min(.seconds(35), max(.milliseconds(32), onPause ?? Self.defaultPause))
        let pause = Int((duration / .milliseconds(32)).rounded(.up)) * Self.frame
        config = SpeechConfig(
            pause: pause, trailingKeep: Self.trailingKeep, preRoll: Self.preRoll,
            limit: limit, searchStart: searchStart, sampleRate: Engine.sampleRate
        )
    }

    func previewCandidate(after minimum: Duration) -> PreviewCandidate? {
        phase.previewCandidate(offset: offset, cursor: cursor, after: minimum, config: config)
    }

    func slice(for key: SliceKey, end: Int) -> SpeechWindow? {
        let relativeStart = key.offset - offset
        let relativeEnd = relativeStart + key.count
        guard relativeStart >= 0, relativeEnd <= samples.count else { return nil }
        let start = Duration.seconds(offset) / config.sampleRate
        let upper = Duration.seconds(end) / config.sampleRate
        return SpeechWindow(samples: samples[relativeStart..<relativeEnd], range: start..<upper, key: key)
    }

    mutating func next(
        finishing: Bool, detect: (ArraySlice<Float>) -> Float
    ) -> SpeechWindow? {
        while cursor < samples.count {
            let count = min(Self.frame, samples.count - cursor)
            if cursor + count > config.limit {
                let (nextPhase, action) = phase.split(cursor: cursor, config: config)
                phase = nextPhase
                if case .emit(let cut, let trim, let forced) = action {
                    if forced { forcedSplits += 1 }
                    return take(cut, trim: trim)
                }
            }
            if count < Self.frame && !finishing { break }
            let probability = detect(samples[cursor..<(cursor + count)])
            let (nextPhase, action) = phase.step(cursor: cursor, count: count, probability: probability, config: config)
            phase = nextPhase
            cursor += count
            switch action {
            case .none:
                break
            case .discard(let drop):
                discard(drop)
            case .emit(let takeCount, let trim, let forced):
                if forced { forcedSplits += 1 }
                return take(takeCount, trim: trim)
            }
        }
        if finishing {
            let (nextPhase, action) = phase.finish(cursor: cursor, config: config)
            phase = nextPhase
            if case .emit(let takeCount, let trim, _) = action {
                return take(takeCount, trim: trim)
            }
        }
        return nil
    }

    private mutating func discard(_ count: Int) {
        guard count > 0 else { return }
        samples.removeFirst(count)
        offset += count
        cursor -= count
    }

    private mutating func take(_ count: Int, trim: Int) -> SpeechWindow {
        let length = count - trim
        let start = Duration.seconds(offset) / config.sampleRate
        let end = Duration.seconds(offset + length) / config.sampleRate
        let audio = SpeechWindow(
            samples: samples.prefix(length), range: start..<end,
            key: SliceKey(offset: offset, count: length)
        )
        samples = Array(samples.dropFirst(count))
        offset += count
        cursor -= count
        return audio
    }
}
