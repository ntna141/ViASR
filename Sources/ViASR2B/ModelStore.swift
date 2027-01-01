import CryptoKit
import Foundation
import ViASRInference

enum ModelError: Error {
    case invalidAsset(String)
    case invalidOutput(String)
    case invalidAudio
    case tokenLimit
}

package actor ModelStore {
    package static let shared = ModelStore()
    private static let revision = "13717686b2e191c86da3ed1378c9aec3910bf46d"
    private let directory: URL
    private let fetchAsset: @Sendable (URL) async throws -> URL
    private let transfer = SharedWork<Void>()
    private var engines = [Backend: Slot]()

    private struct Slot {
        weak var engine: Engine?
        let loading = SharedWork<Engine>()
    }

    init(directory: URL? = nil, download: @escaping @Sendable (URL) async throws -> URL = ModelStore.fetch) {
        self.directory = directory ?? URL.applicationSupportDirectory.appending(path: "ViASR/\(Self.revision)-128-448")
        self.fetchAsset = download
    }

    private struct Asset: Decodable, Sendable {
        struct Variant: Decodable, Sendable {
            let size: Int
            let sha256: String
        }

        let split: Variant?
        let flexible: Variant?
        let streaming: Variant?
        let path: String
        let size: Int
        let sha256: String

        func matchesSize(at file: URL) -> Bool {
            (try? file.resourceValues(forKeys: [.fileSizeKey]).fileSize) == (streaming?.size ?? size)
        }

        func verify(_ file: URL, variant: Variant? = nil) throws {
            let bytes = try file.resourceValues(forKeys: [.fileSizeKey]).fileSize
            guard bytes == (variant?.size ?? size) else { throw ModelError.invalidAsset(path) }
            let input = try FileHandle(forReadingFrom: file)
            defer { try? input.close() }
            var hash = SHA256()
            while let data = try autoreleasepool(invoking: { try input.read(upToCount: 1 << 20) }), !data.isEmpty {
                try Task.checkCancellation()
                hash.update(data: data)
            }
            guard hash.finalize().map({ String(format: "%02x", $0) }).joined() == (variant?.sha256 ?? sha256) else {
                throw ModelError.invalidAsset(path)
            }
        }
    }

    private var assets: [Asset] {
        get throws {
            guard let url = Bundle.module.url(forResource: "Assets", withExtension: "json") else {
                throw ModelError.invalidAsset("Assets.json")
            }
            return try JSONDecoder().decode([Asset].self, from: Data(contentsOf: url))
        }
    }

    package func verify(_ url: URL) throws {
        let files = try assets
        func matches(_ path: String, _ key: KeyPath<Asset, Asset.Variant?>) throws -> Bool {
            guard let asset = files.first(where: { $0.path == path }), let variant = asset[keyPath: key] else {
                return false
            }
            do {
                try asset.verify(url.appending(path: path), variant: variant)
                return true
            } catch ModelError.invalidAsset {
                return false
            }
        }
        let split = try matches("dec.mlmodelc/model.mil", \.split)
        let front = "front.mlmodelc/model.mil"
        let streaming = try matches(front, \.streaming)
        let flexible = try !streaming && matches(front, \.flexible)
        for asset in files {
            let decoder = split ? asset.split : nil
            let encoder = streaming ? asset.streaming : (flexible ? asset.flexible : nil)
            try asset.verify(url.appending(path: asset.path), variant: decoder ?? encoder)
        }
    }

    package func installed() throws -> URL? {
        let root = directory
        guard FileManager.default.fileExists(atPath: root.appending(path: ".ready").path),
              try assets.allSatisfy({ $0.matchesSize(at: root.appending(path: $0.path)) })
        else { return nil }
        return root
    }

    func download() async throws {
        try Task.checkCancellation()
        guard try installed() == nil else { return }
        try await transfer.run { try await self.install() }
    }

    func prepareIfInstalled(using backend: Backend = .ane) async throws -> Engine? {
        guard try installed() != nil else { return nil }
        return try await open(backend)
    }

    func prepare(using backend: Backend = .ane) async throws -> Engine {
        try Task.checkCancellation()
        if let engine = engines[backend]?.engine { return engine }
        try await download()
        return try await open(backend)
    }

    private func open(_ backend: Backend) async throws -> Engine {
        try Task.checkCancellation()
        if let engine = engines[backend]?.engine { return engine }
        let slot = engines[backend] ?? Slot()
        engines[backend] = slot
        return try await slot.loading.run { try await self.createEngine(backend) }
    }

    private func createEngine(_ backend: Backend) async throws -> Engine {
        if let engine = engines[backend]?.engine { return engine }
        let engine = try await Engine(directory: directory, backend: backend)
        engines[backend]?.engine = engine
        return engine
    }

    private static func fetch(_ url: URL) async throws -> URL {
        let (temp, response) = try await URLSession.shared.download(from: url)
        guard (response as? HTTPURLResponse)?.statusCode == 200 else {
            try? FileManager.default.removeItem(at: temp)
            throw URLError(.badServerResponse)
        }
        return temp
    }

    private func install() async throws {
        guard try installed() == nil else { return }
        var root = directory
        let manager = FileManager.default
        try manager.createDirectory(at: root, withIntermediateDirectories: true)
        var values = URLResourceValues()
        values.isExcludedFromBackup = true
        try root.setResourceValues(values)
        let ready = root.appending(path: ".ready")
        if manager.fileExists(atPath: ready.path) { try manager.removeItem(at: ready) }
        let base = URL(string: "https://huggingface.co/nl1cs/vi-asr-2b/resolve/\(Self.revision)/ane/")!
        guard let archive = Bundle.module.url(forResource: "Encoder128", withExtension: "deflate") else {
            throw ModelError.invalidAsset("Encoder128.deflate")
        }
        let data = try (Data(contentsOf: archive) as NSData).decompressed(using: .zlib)
        let graphs = try PropertyListDecoder().decode([String: Data].self, from: data as Data)
        for asset in try assets {
            try Task.checkCancellation()
            if let variant = asset.streaming {
                guard let graph = graphs[asset.path] else { throw ModelError.invalidAsset(asset.path) }
                let file = root.appending(path: asset.path)
                try manager.createDirectory(at: file.deletingLastPathComponent(), withIntermediateDirectories: true)
                try graph.write(to: file, options: .atomic)
                try asset.verify(file, variant: variant)
            } else {
                try await transfer(asset, from: base, to: root)
            }
        }
        try Task.checkCancellation()
        try Data().write(to: ready, options: .atomic)
    }

    private func transfer(_ asset: Asset, from base: URL, to root: URL) async throws {
        try Task.checkCancellation()
        let file = root.appending(path: asset.path)
        if (try? asset.verify(file)) != nil { return }
        try Task.checkCancellation()
        let temp = try await fetchAsset(base.appending(path: asset.path))
        let manager = FileManager.default
        defer { try? manager.removeItem(at: temp) }
        try asset.verify(temp)
        try Task.checkCancellation()
        try manager.createDirectory(at: file.deletingLastPathComponent(), withIntermediateDirectories: true)
        if manager.fileExists(atPath: file.path) {
            _ = try manager.replaceItemAt(file, withItemAt: temp)
        } else {
            try manager.moveItem(at: temp, to: file)
        }
    }
}
