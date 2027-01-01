import Accelerate
import Foundation

final class Features {
    private let fft: OpaquePointer
    private let window: [Float] = (0..<400).map { Float(0.5 - 0.5 * cos(Double.pi * 2 * Double($0) / 399)) }
    private let filters: [Float]

    init() throws {
        guard let setup = vDSP_DFT_zrop_CreateSetup(nil, 512, .FORWARD) else { throw ModelError.invalidAudio }
        fft = setup
        let step = log(6.4) / 27
        let points = (0..<130).map { index -> Double in
            let mel = (15 + log(8) / step) * Double(index) / 129
            return mel < 15 ? mel * (200.0 / 3) : 1000 * exp((mel - 15) * step)
        }
        var matrix = [Float](repeating: 0, count: 257 * 128)
        for i in 0..<128 {
            let low = points[i], mid = points[i + 1], high = points[i + 2]
            for j in 0...256 {
                let hz = Double(j) * 31.25
                let weight = min((hz - low) / (mid - low), (high - hz) / (high - mid))
                matrix[j * 128 + i] = Float(max(0, weight) * 2 / (high - low))
            }
        }
        filters = matrix
    }

    deinit { vDSP_DFT_DestroySetup(fft) }

    func compute(_ samples: ArraySlice<Float>) throws -> [Float] {
        let frames = samples.count / 160
        guard frames >= 2, frames <= 3584 else { throw ModelError.invalidAudio }
        var padded = [Float](repeating: 0, count: samples.count + 400)
        padded.withUnsafeMutableBufferPointer { buffer in
            Dither.fill(UnsafeMutableBufferPointer(rebasing: buffer[200..<(200 + samples.count)]))
        }
        var previous: Float = 0
        for (i, sample) in samples.enumerated() {
            let current = sample + padded[200 + i] * 1e-5
            padded[200 + i] = current - 0.97 * previous
            previous = current
        }

        var even = [Float](repeating: 0, count: 256), odd = even, real = even, imaginary = even
        var power = [Float](repeating: 0, count: frames * 257)
        for frame in 0..<frames {
            if frame.isMultiple(of: 128) { try Task.checkCancellation() }
            let start = frame * 160
            for i in 0..<200 {
                let j = i * 2
                even[i] = padded[start + j] * window[j]
                odd[i] = padded[start + j + 1] * window[j + 1]
            }
            vDSP_DFT_Execute(fft, even, odd, &real, &imaginary)
            let offset = frame * 257
            power[offset] = real[0] * real[0] * 0.25
            power[offset + 256] = imaginary[0] * imaginary[0] * 0.25
            for i in 1..<256 {
                power[offset + i] = (real[i] * real[i] + imaginary[i] * imaginary[i]) * 0.25
            }
        }
        var mel = [Float](repeating: 0, count: frames * 128)
        vDSP_mmul(power, 1, filters, 1, &mel, 1, vDSP_Length(frames), 128, 257)
        var epsilon: Float = 1 / 16_777_216
        vDSP_vsadd(mel, 1, &epsilon, &mel, 1, vDSP_Length(mel.count))
        var count = Int32(mel.count)
        vvlogf(&mel, mel, &count)
        for bin in 0..<128 {
            var sum = 0.0
            for i in stride(from: bin, to: mel.count, by: 128) { sum += Double(mel[i]) }
            let mean = Float(sum / Double(frames))
            var variance = 0.0
            for i in stride(from: bin, to: mel.count, by: 128) {
                mel[i] -= mean
                variance += Double(mel[i] * mel[i])
            }
            let scale = 1 / (Float(variance / Double(frames - 1)).squareRoot() + 1e-5)
            for i in stride(from: bin, to: mel.count, by: 128) { mel[i] *= scale }
        }
        return mel
    }
}

private struct Dither {
    private var state = [UInt32](repeating: 0, count: 624)
    private var index = 0

    init(seed: Int) {
        state[0] = UInt32(seed)
        for i in 1..<624 {
            let last = state[i - 1]
            state[i] = 1_812_433_253 &* (last ^ (last >> 30)) &+ UInt32(i)
        }
    }

    mutating func uniform() -> Float {
        let next = (index + 1) % 624
        let y = (state[index] & 0x80000000) | (state[next] & 0x7fffffff)
        var x = state[(index + 397) % 624] ^ (y >> 1) ^ (y & 1 == 0 ? 0 : 0x9908b0df)
        state[index] = x
        index = next
        x ^= x >> 11
        x ^= (x << 7) & 0x9d2c5680
        x ^= (x << 15) & 0xefc60000
        x ^= x >> 18
        return Float(x & 0xffffff) / 16_777_216
    }

    static func fill(_ values: UnsafeMutableBufferPointer<Float>) {
        let count = values.count
        var random = Dither(seed: count)
        for i in values.indices { values[i] = random.uniform() }
        for start in stride(from: 0, to: count, by: 16) {
            let offset = min(start, count - 16)
            if offset != start {
                for j in offset..<count { values[j] = random.uniform() }
            }
            for j in offset..<(offset + 8) {
                let r = sqrt(-2 * log(1 - values[j]))
                let angle = 2 * Float.pi * values[j + 8]
                values[j] = r * cos(angle)
                values[j + 8] = r * sin(angle)
            }
        }
    }
}
