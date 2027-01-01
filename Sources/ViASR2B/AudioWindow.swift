struct FrameScore: Equatable, Sendable {
    let start: Int
    let end: Int
    let probability: Float
}

struct AudioWindow {
    static let limit = 35 * Engine.sampleRate
    static let searchStart = 30 * Engine.sampleRate
    private static let frame = SileroVAD.frameSize
    private static let possibleSpeech: Float = 0.1
    private var scores = [Float]()
    private var firstFrameOffset = 0

    mutating func next(_ samples: [Float], detect: (ArraySlice<Float>) -> Float) throws -> (count: Int, hasSpeech: Bool) {
        var cursor = scores.count * Self.frame - firstFrameOffset
        if samples.count <= Self.limit {
            if scores.contains(where: { $0 >= Self.possibleSpeech }) { return (samples.count, true) }
            while cursor < samples.count {
                try Task.checkCancellation()
                let frame = samples[cursor...].prefix(Self.frame)
                if detect(frame) >= Self.possibleSpeech { return (samples.count, true) }
                cursor += frame.count
            }
            return (samples.count, false)
        }
        while cursor + Self.frame <= Self.limit {
            try Task.checkCancellation()
            scores.append(detect(samples[cursor..<(cursor + Self.frame)]))
            cursor += Self.frame
        }
        let count = split()
        let end = firstFrameOffset + count
        let included = (end + Self.frame - 1) / Self.frame
        let hasSpeech = scores.prefix(included).contains { $0 >= Self.possibleSpeech }
        scores.removeFirst(end / Self.frame)
        firstFrameOffset = end % Self.frame
        return (count, hasSpeech)
    }

    private func split() -> Int {
        Self.bestCut(
            in: scores.enumerated().map {
                let start = $0.offset * Self.frame - firstFrameOffset
                return FrameScore(start: start, end: start + Self.frame, probability: $0.element)
            },
            searchStart: Self.searchStart
        )
    }

    static func bestCut(
        in frames: some Sequence<FrameScore>,
        searchStart: Int
    ) -> Int {
        var cut = searchStart
        var best = Float.infinity
        var quietStart = 0
        var margin = 0
        for frame in frames {
            if frame.probability < 0.35 {
                guard frame.end > searchStart else { continue }
                let middle = max(searchStart, (quietStart + frame.end) / 2)
                let space = min(middle - quietStart, frame.end - middle)
                if space > margin {
                    margin = space
                    cut = middle
                }
            } else {
                quietStart = frame.end
                if margin == 0, frame.start >= searchStart, frame.probability < best {
                    best = frame.probability
                    cut = frame.start
                }
            }
        }
        return cut
    }
}
