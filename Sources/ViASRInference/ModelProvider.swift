import Foundation

package struct Policies: Sendable {
    package let offline: any OfflinePolicy
    package let dictation: (any DictationPolicy)?

    package init(offline: any OfflinePolicy, dictation: (any DictationPolicy)? = nil) {
        self.offline = offline
        self.dictation = dictation
    }
}

package protocol ModelProvider: Sendable {
    func isInstalled() async throws -> Bool
    func download() async throws
    func load() async throws -> Policies
    func loadIfInstalled() async throws -> Policies?
    func load(from directory: URL) async throws -> Policies
}
