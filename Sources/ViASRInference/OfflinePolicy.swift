package protocol AudioReader: Sendable {
    func read() async throws -> PCM?
}

package protocol OfflinePolicy: Sendable {
    func transcribe(_ audio: any AudioReader) async throws -> [Phrase]
}
