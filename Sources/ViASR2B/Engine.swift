import CoreML
import Foundation

actor Engine {
    static let sampleRate = 16_000

    private let features: Features
    private let encoder: Encoder
    private let decoder: Decoder

    init(directory: URL, backend: Backend) async throws {
        var models = [String: MLModel]()
        let blocks = Encoder.blockNames
        let size = (blocks.count + 2) / 3
        async let first = backend.batch(blocks.prefix(size), from: directory)
        async let middle = backend.batch(blocks.dropFirst(size).prefix(size), from: directory)
        async let last = backend.batch(blocks.dropFirst(2 * size), from: directory)
        let tokens = try Tokens(directory: directory)
        models["front"] = try await backend.load("front", from: directory)
        models["dec"] = try await backend.load("dec", from: directory)
        for batch in try await [first, middle, last] {
            models.merge(batch) { model, _ in model }
        }
        try Task.checkCancellation()
        guard let step = models["dec"] else { throw ModelError.invalidAsset("dec") }
        let split = step.modelDescription.outputDescriptionsByName["logits"]?.multiArrayConstraint?.shape.last == 1
        let prompt = if split {
            try await backend.load("dec", from: directory, function: "prefill")
        } else {
            step
        }
        try Task.checkCancellation()
        features = try Features()
        encoder = try Encoder { name in
            guard let model = models[name] else { throw ModelError.invalidAsset(name) }
            return model
        }
        decoder = try Decoder(directory: directory, tokens: tokens) { $0 == nil ? step : prompt }
    }

    func recognize(_ samples: ArraySlice<Float>, draft: [Int] = []) throws -> Hypothesis {
        try Task.checkCancellation()
        guard samples.count >= 320, samples.contains(where: { $0 != 0 }) else {
            return Hypothesis(text: "", ids: [], passes: 0)
        }
        return try autoreleasepool {
            let mel = try features.compute(samples)
            return try decoder.decode(encoder.encode(mel), draft: draft)
        }
    }
}

private extension Backend {
    func load(_ name: String, from directory: URL, function: String? = nil) async throws -> sending MLModel {
        try Task.checkCancellation()
        let config = MLModelConfiguration()
        config.computeUnits = self == .cpu ? .cpuOnly : .cpuAndNeuralEngine
        config.functionName = function
        let url = directory.appending(path: name + ".mlmodelc")
        return try await MLModel.load(contentsOf: url, configuration: config)
    }

    func batch(_ names: ArraySlice<String>, from directory: URL) async throws -> sending [String: MLModel] {
        var models = [String: MLModel]()
        for name in names {
            models[name] = try await load(name, from: directory)
        }
        return models
    }
}
