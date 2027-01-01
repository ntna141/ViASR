import CoreML
import Foundation

struct Decoder {
    private let prompt: Pass
    private let generation: Pass
    private let tokens: Tokens
    private let embeddings: Embeddings
    private let keys: MLMultiArray
    private let values: MLMultiArray

    init(directory: URL, tokens: Tokens, load: (String?) throws -> MLModel) throws {
        generation = try Pass(model: load(nil))
        prompt = try generation.outputWidth == 1 ? Pass(model: load("prefill")) : generation
        self.tokens = tokens
        guard prompt.width == 8, tokens.prompt.count == 6 else { throw ModelError.invalidAsset("prefill") }
        embeddings = try Embeddings(directory: directory)
        keys = try MLMultiArray.sharedAttention(channels: 4096, width: 512) ?? MLMultiArray(half: [1, 4096, 1, 512])
        values = try MLMultiArray.sharedAttention(channels: 4096, width: 512) ?? MLMultiArray(half: [1, 4096, 1, 512])
    }

    func decode(_ audio: Encoded) throws -> String {
        keys.fill()
        values.fill()
        let first = try prompt.provider(audio, keys: keys, values: values)
        let rest = try generation.model === prompt.model
            ? first : generation.provider(audio, keys: keys, values: values)
        var ids = tokens.prompt
        var position = 0
        for _ in 0..<500 {
            try Task.checkCancellation()
            let count = ids.count - position
            let pass = position == 0 ? prompt : generation
            let provider = position == 0 ? first : rest
            pass.prepare(ids[position...], at: position, embeddings: embeddings)
            let next = try autoreleasepool {
                let output = try pass.model.prediction(from: provider)
                let logits = try output.tensor("logits", channels: 16384, width: pass.outputWidth)
                let token = try select(logits, row: pass.outputWidth == 1 ? 0 : count - 1, history: ids)
                if token == tokens.end { return token }
                try append(output.tensor("k_new", channels: 4096, width: pass.width), to: keys, at: position, count: count)
                try append(output.tensor("v_new", channels: 4096, width: pass.width), to: values, at: position, count: count)
                return token
            }
            if next == tokens.end { return tokens.text(Array(ids.dropFirst(tokens.prompt.count))) }
            position = ids.count
            ids.append(next)
        }
        throw ModelError.tokenLimit
    }

    private func append(_ source: MLMultiArray, to cache: MLMultiArray, at position: Int, count: Int) {
        let stride = source.strides[1].intValue, step = source.strides[3].intValue
        source.withUnsafeBufferPointer(ofType: Float16.self) { src in
            cache.withUnsafeMutableBufferPointer(ofType: Float16.self) { dest, _ in
                for i in 0..<4096 {
                    for j in 0..<count { dest[i * 512 + position + j] = src[i * stride + j * step] }
                }
            }
        }
    }

    private func select(_ logits: MLMultiArray, row: Int, history: [Int]) throws -> Int {
        var banned: [Int] = []
        if history.count >= 8 {
            let prefix = history.suffix(7)
            for i in 7..<history.count where history[i - 7..<i].elementsEqual(prefix) {
                banned.append(history[i])
            }
        }
        let stride = logits.strides[1].intValue, offset = row * logits.strides[3].intValue
        return try logits.withUnsafeBufferPointer(ofType: Float16.self) { scores in
            var best = -Float16.infinity
            var token = -1
            for id in 0..<16384 {
                let score = scores[id * stride + offset]
                if score > best && !banned.contains(id) {
                    best = score
                    token = id
                }
            }
            guard token >= 0 else { throw ModelError.invalidOutput("logits") }
            return token
        }
    }
}

private struct Pass {
    let model: MLModel
    let width: Int
    let outputWidth: Int
    private let input: MLMultiArray
    private let selfMask: MLMultiArray
    private let crossMask: MLMultiArray
    private let rotation: Rotary

    init(model: MLModel) throws {
        self.model = model
        let description = model.modelDescription
        guard let size = description.inputDescriptionsByName["x"]?.multiArrayConstraint?.shape.last?.intValue,
              let logits = description.outputDescriptionsByName["logits"]?.multiArrayConstraint?.shape.last?.intValue,
              [1, 2, 4, 8].contains(size), logits == 1 || logits == size
        else { throw ModelError.invalidAsset("decoder shape") }
        width = size
        outputWidth = logits
        input = try MLMultiArray(half: [1, 1024, 1, width])
        selfMask = try MLMultiArray(half: [1, 1, 2 * width, 512 + width])
        crossMask = try MLMultiArray(half: [1, 1, width, 448])
        rotation = try Rotary(rows: width, width: 64)
    }

    func provider(_ audio: Encoded, keys: MLMultiArray, values: MLMultiArray) throws -> MLDictionaryFeatureProvider {
        crossMask.withUnsafeMutableBufferPointer(ofType: Float16.self) { buffer, _ in
            for i in buffer.indices { buffer[i] = i % 448 < audio.length ? 0 : -10000 }
        }
        return try MLDictionaryFeatureProvider(dictionary: [
            "x": input, "sk": keys, "sv": values, "ck": audio.keys, "cv": audio.values,
            "smask": selfMask, "cmask": crossMask, "cos": rotation.cosine, "sin": rotation.sine
        ])
    }

    func prepare(_ ids: ArraySlice<Int>, at position: Int, embeddings: Embeddings) {
        input.withUnsafeMutableBufferPointer(ofType: Float16.self) { buffer, _ in
            buffer.update(repeating: 0)
            for (column, id) in ids.enumerated() {
                let row = embeddings.lookup(id)
                for i in row.indices { buffer[i * width + column] = row[i] }
            }
        }
        selfMask.withUnsafeMutableBufferPointer(ofType: Float16.self) { mask, _ in
            mask.update(repeating: -10000)
            for row in 0..<(2 * width) {
                let index = row % width
                let base = row * (512 + width)
                mask[base + 512 + index] = 0
                if index < ids.count {
                    for j in 0..<position { mask[base + j] = 0 }
                    for j in 0..<index { mask[base + 512 + j] = 0 }
                }
            }
        }
        rotation.update(position: position, count: ids.count)
    }
}
