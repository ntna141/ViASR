import Foundation

struct Tokens {
    let prompt: [Int]
    let end: Int
    private let pieces: [[UInt8]]

    init(directory: URL) throws {
        struct Tokenizer: Decodable {
            struct Model: Decodable { let vocab: [String: Int] }
            let model: Model
        }
        let file = directory.appending(path: "assets/tokenizer.json")
        let vocab = try JSONDecoder().decode(Tokenizer.self, from: Data(contentsOf: file)).model.vocab
        guard vocab.count == 16384, let eos = vocab["<|endoftext|>"] else {
            throw ModelError.invalidAsset("tokenizer.json")
        }
        end = eos
        prompt = try ["▁", "<|startofcontext|>", "<|startoftranscript|>", "<|pnc|>", "<|verbatim|>", "<|unklang|>"].map {
            guard let id = vocab[$0] else { throw ModelError.invalidAsset($0) }
            return id
        }
        var pieces = [[UInt8]](repeating: [], count: vocab.count)
        for (piece, id) in vocab {
            guard pieces.indices.contains(id) else { throw ModelError.invalidAsset("tokenizer.json") }
            switch id {
            case 0..<255: continue
            case 255..<511: pieces[id] = [UInt8(id - 255)]
            default: pieces[id] = Array(piece.replacingOccurrences(of: "▁", with: " ").utf8)
            }
        }
        self.pieces = pieces
    }

    func text(_ ids: [Int]) -> String {
        String(decoding: ids.flatMap { pieces[$0] }, as: UTF8.self).trimmingCharacters(in: .whitespacesAndNewlines)
    }
}

struct Embeddings {
    private let weights: Data
    private let offset: Int
    private let scales: [Float]
    private let levels: [Float]
    private let signs: [Float]

    init(directory: URL) throws {
        struct BundleInfo: Decodable {
            struct Blob: Decodable { let data_offset: Int }
            let emb_blob: Blob
        }
        let info = try Data(contentsOf: directory.appending(path: "bundle.json"))
        offset = try JSONDecoder().decode(BundleInfo.self, from: info).emb_blob.data_offset
        weights = try Data(contentsOf: directory.appending(path: "dec.mlmodelc/weights/weight.bin"), options: .alwaysMapped)
        guard offset >= 0, offset <= weights.count - 16384 * 768 else {
            throw ModelError.invalidAsset("decoder weights")
        }

        let tables = try Data(contentsOf: directory.appending(path: "host_tables.npz"))
        func read<T: BinaryFloatingPoint>(_ name: String, _ type: T.Type, count: Int) throws -> [Float] {
            guard let entry = tables.range(of: Data((name + ".npy").utf8)),
                  let header = tables.range(of: Data([0x93] + Array("NUMPY".utf8)), in: entry.upperBound..<tables.count),
                  header.upperBound + 4 <= tables.count else { throw ModelError.invalidAsset(name) }
            return try tables.withUnsafeBytes { raw in
                let length = raw.loadUnaligned(fromByteOffset: header.upperBound + 2, as: UInt16.self)
                let start = header.upperBound + 4 + Int(length)
                guard start + count * MemoryLayout<T>.size <= raw.count else { throw ModelError.invalidAsset(name) }
                return (0..<count).map {
                    Float(raw.loadUnaligned(fromByteOffset: start + $0 * MemoryLayout<T>.size, as: T.self))
                }
            }
        }
        scales = try read("emb_scale", Float16.self, count: 16384)
        levels = try read("emb_levels", Float.self, count: 64)
        signs = try read("emb_signs", Float16.self, count: 1024)
    }

    func lookup(_ id: Int) -> [Float16] {
        let base = offset + id * 768
        var row = [Float](repeating: 0, count: 1024)
        weights.withUnsafeBytes { (raw: UnsafeRawBufferPointer) in
            for group in 0..<256 {
                let i = base + group * 3
                let packed = Int(raw[i]) | (Int(raw[i + 1]) << 8) | (Int(raw[i + 2]) << 16)
                for j in 0..<4 { row[group * 4 + j] = levels[(packed >> (6 * j)) & 63] }
            }
        }
        var width = 1
        while width < 128 {
            for block in stride(from: 0, to: 1024, by: 2 * width) {
                for j in block..<(block + width) {
                    let a = row[j], b = row[j + width]
                    row[j] = a + b
                    row[j + width] = a - b
                }
            }
            width *= 2
        }
        let scale = scales[id] / sqrt(128)
        return row.indices.map { Float16(row[$0] * scale * signs[$0]) }
    }
}
