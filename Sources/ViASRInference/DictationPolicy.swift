package protocol DictationPolicy: Sendable {
    func start(onPause: Duration?) -> any DictationDecoder
}

package protocol DictationDecoder: Sendable {
    var phrases: AsyncThrowingStream<Phrase, any Error> { get }
    func append(_ audio: PCM) async throws
    func finish() async throws -> [Phrase]
    func cancel() async
}
