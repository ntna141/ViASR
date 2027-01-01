package struct PCM: Sendable {
    package let samples: [Float]
    package let sampleRate: Double

    package init(_ samples: [Float], sampleRate: Double) {
        self.samples = samples
        self.sampleRate = sampleRate
    }
}

package struct Phrase: Sendable {
    package let text: String
    package let range: Range<Duration>

    package init(text: String, range: Range<Duration>) {
        self.text = text
        self.range = range
    }
}
