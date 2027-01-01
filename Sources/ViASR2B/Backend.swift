import Foundation
import ViASRInference

package enum Backend: ModelProvider {
    case ane
    case cpu

    package func isInstalled() async throws -> Bool {
        try await ModelStore.shared.installed() != nil
    }

    package func download() async throws {
        try await ModelStore.shared.download()
    }

    package func load() async throws -> Policies {
        try await Policies(engine: ModelStore.shared.prepare(using: self))
    }

    package func loadIfInstalled() async throws -> Policies? {
        guard let engine = try await ModelStore.shared.prepareIfInstalled(using: self) else { return nil }
        return Policies(engine: engine)
    }

    package func load(from directory: URL) async throws -> Policies {
        try await ModelStore.shared.verify(directory)
        return try await Policies(engine: Engine(directory: directory, backend: self))
    }
}

private extension Policies {
    init(engine: Engine) {
        self.init(offline: Offline(engine: engine), dictation: Dictation(engine: engine))
    }
}
