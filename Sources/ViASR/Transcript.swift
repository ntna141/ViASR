import ViASRInference

public struct Segment: Sendable, Equatable {
    public let text: String
    public let range: Range<Duration>

    init(_ phrase: Phrase) {
        text = phrase.text
        range = phrase.range
    }
}

public struct Transcript: Sendable, Equatable {
    public let segments: [Segment]

    public var text: String {
        segments.map(\.text).joined(separator: " ")
    }

    init(_ phrases: [Phrase]) {
        segments = phrases.map(Segment.init)
    }
}
