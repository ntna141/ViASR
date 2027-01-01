import Accelerate
import Foundation

final class SileroVAD {
    static let frameSize = 512
    private static let shared = Result { try Weights() }

    private let weights: Weights
    private var audio = [Float](repeating: 0, count: 640)
    private var patches = [Float](repeating: 0, count: 129 * 3 * 4)
    private var features = [Float](repeating: 0, count: 258 * 4)
    private var hidden = [Float](repeating: 0, count: 128)
    private var cell = [Float](repeating: 0, count: 128)
    private var gates = [Float](repeating: 0, count: 512)

    init() throws {
        weights = try Self.shared.get()
    }

    func probability(_ samples: ArraySlice<Float>) -> Float {
        precondition(samples.count <= Self.frameSize)
        audio.withUnsafeMutableBufferPointer { buffer in
            for (i, value) in samples.enumerated() { buffer[64 + i] = value }
            for i in (64 + samples.count)..<576 { buffer[i] = 0 }
            for i in 0..<64 { buffer[576 + i] = buffer[574 - i] }
        }
        for i in 0..<256 {
            for frame in 0..<4 { patches[4 * i + frame] = audio[128 * frame + i] }
        }
        for i in 0..<64 { audio[i] = audio[512 + i] }
        vDSP_mmul(weights.basis, 1, patches, 1, &features, 1, 258, 4, 256)
        for i in 0..<516 {
            let real = features[i], imaginary = features[i + 516]
            features[i] = sqrt(real * real + imaginary * imaginary)
        }
        for layer in weights.layers { convolve(layer) }
        return recurrent()
    }

    private func convolve(_ layer: Layer) {
        let width = layer.width
        let outputWidth = width / layer.stride
        for channel in 0..<layer.inputs {
            for tap in 0..<3 {
                let row = (channel * 3 + tap) * outputWidth
                for t in 0..<outputWidth {
                    let index = t * layer.stride + tap - 1
                    patches[row + t] = (0..<width).contains(index) ? features[channel * width + index] : 0
                }
            }
        }
        vDSP_mmul(layer.weight, 1, patches, 1, &features, 1,
                  vDSP_Length(layer.bias.count), vDSP_Length(outputWidth), vDSP_Length(layer.inputs * 3))
        for channel in layer.bias.indices {
            for t in 0..<outputWidth {
                let index = channel * outputWidth + t
                features[index] = max(0, features[index] + layer.bias[channel])
            }
        }
    }

    private func recurrent() -> Float {
        vDSP_mmul(weights.input, 1, features, 1, &gates, 1, 512, 1, 128)
        vDSP_mmul(weights.recurrent, 1, hidden, 1, &patches, 1, 512, 1, 128)
        for i in gates.indices { gates[i] += patches[i] + weights.bias[i] }
        var score = weights.outputBias
        for i in 0..<128 {
            cell[i] = sigmoid(gates[i + 128]) * cell[i] + sigmoid(gates[i]) * tanh(gates[i + 256])
            hidden[i] = sigmoid(gates[i + 384]) * tanh(cell[i])
            score += max(0, hidden[i]) * weights.output[i]
        }
        return sigmoid(score)
    }

    private func sigmoid(_ x: Float) -> Float { 1 / (1 + exp(-x)) }
}

private struct Layer {
    let inputs: Int
    let width: Int
    let stride: Int
    let weight: [Float]
    let bias: [Float]
}

private struct Weights {
    let basis: [Float]
    let layers: [Layer]
    let input: [Float]
    let recurrent: [Float]
    let bias: [Float]
    let output: [Float]
    let outputBias: Float

    private struct Tensor: Decodable {
        let dtype: String
        let shape: [Int]
        let data_offsets: [Int]
    }

    init() throws {
        guard let file = Bundle.module.url(forResource: "silero_vad_16k", withExtension: "safetensors")
        else { throw ModelError.invalidAsset("silero_vad_16k.safetensors") }
        let data = try Data(contentsOf: file, options: .mappedIfSafe)
        guard data.count >= 8 else { throw ModelError.invalidAsset(file.lastPathComponent) }
        let size = data.withUnsafeBytes { $0.loadUnaligned(as: UInt64.self) }
        guard size <= data.count - 8 else { throw ModelError.invalidAsset(file.lastPathComponent) }
        let start = 8 + Int(size)
        let tensors = try JSONDecoder().decode([String: Tensor].self, from: data[8..<start])
        func read(_ name: String, _ shape: [Int]) throws -> [Float] {
            let count = shape.reduce(1, *)
            guard let tensor = tensors[name], tensor.dtype == "F32", tensor.shape == shape,
                  tensor.data_offsets.count == 2, let offset = tensor.data_offsets.first,
                  offset >= 0, offset <= data.count - start - count * 4,
                  tensor.data_offsets[1] == offset + count * 4
            else { throw ModelError.invalidAsset(name) }
            var values = [Float](repeating: 0, count: count)
            let index = start + offset
            _ = values.withUnsafeMutableBytes { data.copyBytes(to: $0, from: index..<(index + count * 4)) }
            return values
        }
        basis = try read("stft_conv.weight", [258, 1, 256])
        func layer(_ n: Int, _ inputs: Int, _ outputs: Int, width: Int, stride: Int) throws -> Layer {
            try Layer(inputs: inputs, width: width, stride: stride,
                      weight: read("conv\(n).weight", [outputs, inputs, 3]), bias: read("conv\(n).bias", [outputs]))
        }
        layers = try [
            layer(1, 129, 128, width: 4, stride: 1),
            layer(2, 128, 64, width: 4, stride: 2),
            layer(3, 64, 64, width: 2, stride: 2),
            layer(4, 64, 128, width: 1, stride: 1)
        ]
        input = try read("lstm_cell.weight_ih", [512, 128])
        recurrent = try read("lstm_cell.weight_hh", [512, 128])
        bias = try zip(read("lstm_cell.bias_ih", [512]), read("lstm_cell.bias_hh", [512])).map(+)
        output = try read("final_conv.weight", [1, 128, 1])
        outputBias = try read("final_conv.bias", [1])[0]
    }
}
