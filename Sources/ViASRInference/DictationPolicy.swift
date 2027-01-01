package protocol DictationPolicy: Sendable {
    func start(
        onPause: Duration?,
        emit: @escaping @Sendable (Phrase) async -> Void,
        interim: (@Sendable (Phrase) async -> Void)?,
        onFailure: @escaping @Sendable (Error) -> Void
    ) throws -> any DictationDecoder
}

package protocol DictationDecoder: Sendable {
    func append(_ audio: PCM) async throws
    func finish() async throws -> [Phrase]
    func cancel() async
}
