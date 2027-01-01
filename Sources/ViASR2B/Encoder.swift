import CoreML
import CoreVideo
import Foundation

extension MLMultiArray {
    convenience init(half shape: [Int]) throws {
        try self.init(shape: shape.map(NSNumber.init), dataType: .float16)
    }

    static func sharedAttention(channels: Int, width: Int) -> MLMultiArray? {
        let attributes = [kCVPixelBufferIOSurfacePropertiesKey as String: [:]] as CFDictionary
        var buffer: CVPixelBuffer?
        guard CVPixelBufferCreate(nil, width, channels, kCVPixelFormatType_OneComponent16Half,
                                  attributes, &buffer) == kCVReturnSuccess,
              let buffer, CVPixelBufferGetBytesPerRow(buffer) == width * MemoryLayout<Float16>.stride
        else { return nil }
        return MLMultiArray(pixelBuffer: buffer, shape: [1, NSNumber(value: channels), 1, NSNumber(value: width)])
    }

    func fill(_ value: Float16 = 0) {
        withUnsafeMutableBufferPointer(ofType: Float16.self) { buffer, _ in
            buffer.update(repeating: value)
        }
    }

    func mask(valid: Int, active: Float16, padding: Float16) {
        withUnsafeMutableBufferPointer(ofType: Float16.self) { buffer, _ in
            for i in buffer.indices { buffer[i] = i < valid ? active : padding }
        }
    }
}

extension MLFeatureProvider {
    func tensor(_ key: String, channels: Int, width: Int) throws -> MLMultiArray {
        guard let array = featureValue(for: key)?.multiArrayValue, array.dataType == .float16,
              array.shape.map(\.intValue) == [1, channels, 1, width] else {
            throw ModelError.invalidOutput(key)
        }
        return array
    }
}

struct Rotary {
    let cosine: MLMultiArray
    let sine: MLMultiArray

    init(rows: Int, width: Int) throws {
        cosine = try MLMultiArray(half: [1, 1, rows, width])
        sine = try MLMultiArray(half: [1, 1, rows, width])
    }

    func update(position: Int, count: Int) {
        let width = cosine.shape[3].intValue
        cosine.withUnsafeMutableBufferPointer(ofType: Float16.self) { cosines, _ in
            sine.withUnsafeMutableBufferPointer(ofType: Float16.self) { sines, _ in
                cosines.update(repeating: 0)
                sines.update(repeating: 0)
                for i in 0..<width {
                    let factor = 1 / pow(Float(10_000), Float(i) / Float(width))
                    for row in 0..<count {
                        let angle = Float(position + row) * factor
                        cosines[row * width + i] = Float16(cos(angle))
                        sines[row * width + i] = Float16(sin(angle))
                    }
                }
            }
        }
    }
}

struct Encoded {
    let keys: MLMultiArray
    let values: MLMultiArray
    let length: Int
}

struct Encoder {
    static let blockNames = ["enc_00", "enc_08", "enc_16", "enc_24", "enc_32", "enc_40"]

    private let front: MLModel
    private let blocks: [MLModel]
    private let full: Window
    private let short: Window?

    init(load: (String) throws -> MLModel) throws {
        try self.init(front: load("front"), blocks: Self.blockNames.map(load))
    }

    init(front: MLModel, blocks: [MLModel]) throws {
        self.front = front
        self.blocks = blocks
        full = try Window(width: 448)
        let constraint = front.modelDescription.inputDescriptionsByName["mel"]?.multiArrayConstraint
        let flexible = constraint?.shapeConstraint.enumeratedShapes.contains([1, 1, 1280, 128]) == true
        short = try flexible ? Window(width: 160) : nil
    }

    func encode(_ features: [Float]) throws -> Encoded {
        let window = short.flatMap { features.count <= $0.mel.count ? $0 : nil } ?? full
        let length = try window.prepare(features)
        var output = try front.prediction(from: window.input, options: window.scratch[0])
        for (index, block) in blocks.enumerated() {
            try Task.checkCancellation()
            output = try autoreleasepool {
                let input = try window.provider(output)
                let options = index == blocks.count - 1 ? window.final : window.scratch[(index + 1) % 2]
                return try block.prediction(from: input, options: options)
            }
        }
        let keys = try output.tensor("cross_k", channels: 8192, width: window.width)
        let values = try output.tensor("cross_v", channels: 8192, width: window.width)
        if window.width == full.width {
            return Encoded(keys: keys, values: values, length: length)
        }
        try full.pad(keys, into: full.keys)
        try full.pad(values, into: full.values)
        return Encoded(keys: full.keys, values: full.values, length: length)
    }
}

private struct Window {
    let width: Int
    let mel: MLMultiArray
    let input: MLDictionaryFeatureProvider
    let scratch = [MLPredictionOptions(), MLPredictionOptions()]
    let final = MLPredictionOptions()
    let keys: MLMultiArray
    let values: MLMultiArray
    private let masks: [MLMultiArray]
    private let attention: MLMultiArray
    private let convolution: MLMultiArray
    private let rotation: Rotary

    init(width: Int) throws {
        func buffer(_ channels: Int) throws -> MLMultiArray {
            try MLMultiArray.sharedAttention(channels: channels, width: width)
                ?? MLMultiArray(half: [1, channels, 1, width])
        }
        self.width = width
        mel = try MLMultiArray(half: [1, 1, width * 8, 128])
        masks = try [width * 4, width * 2, width].map { try MLMultiArray(half: [1, 1, $0, 1]) }
        input = try MLDictionaryFeatureProvider(dictionary: [
            "mel": mel, "m1": masks[0], "m2": masks[1], "m3": masks[2]
        ])
        attention = try MLMultiArray(half: [1, 1, 1, width])
        convolution = try MLMultiArray(half: [1, 1, 1, width])
        rotation = try Rotary(rows: width, width: 80)
        rotation.update(position: 0, count: width)
        keys = try buffer(8192)
        values = try buffer(8192)
        final.outputBackings = ["cross_k": keys, "cross_v": values]
        for options in scratch { options.outputBackings = ["x_out": try buffer(1280)] }
    }

    func prepare(_ features: [Float]) throws -> Int {
        guard features.count <= mel.count, features.count.isMultiple(of: 128) else { throw ModelError.invalidAudio }
        mel.withUnsafeMutableBufferPointer(ofType: Float16.self) { buffer, _ in
            buffer.update(repeating: 0)
            for i in features.indices { buffer[i] = Float16(features[i]) }
        }
        var length = features.count / 128
        for mask in masks {
            length = (length + 1) / 2
            mask.mask(valid: length, active: 1, padding: 0)
        }
        attention.mask(valid: length, active: 0, padding: -10000)
        convolution.mask(valid: length, active: 1, padding: 0)
        return length
    }

    func provider(_ output: MLFeatureProvider) throws -> MLDictionaryFeatureProvider {
        try MLDictionaryFeatureProvider(dictionary: [
            "x": output.tensor("x_out", channels: 1280, width: width),
            "attn_mask": attention, "conv_mask": convolution,
            "cos": rotation.cosine, "sin": rotation.sine
        ])
    }

    func pad(_ source: MLMultiArray, into target: MLMultiArray) throws {
        let count = source.shape[3].intValue
        let stride = source.strides[1].intValue
        guard source.strides[3] == 1, stride >= count, count <= width else {
            throw ModelError.invalidOutput("cross attention")
        }
        try source.withUnsafeBufferPointer(ofType: Float16.self) { src in
            guard src.count >= 8191 * stride + count else { throw ModelError.invalidOutput("cross attention") }
            target.withUnsafeMutableBufferPointer(ofType: Float16.self) { dest, _ in
                dest.update(repeating: 0)
                for row in 0..<8192 {
                    (dest.baseAddress! + row * width).update(from: src.baseAddress! + row * stride, count: count)
                }
            }
        }
    }
}
