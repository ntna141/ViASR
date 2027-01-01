import Foundation

struct Overlap {
    let seconds: Int
    private(set) var text = ""
    private(set) var joins = 0
    private(set) var unaligned = 0

    init(seconds: Int) {
        self.seconds = seconds
    }

    mutating func revise(with next: String) {
        guard !text.isEmpty else { text = next; return }
        guard !next.isEmpty else { return }
        joins += 1
        let left = text.split(whereSeparator: \.isWhitespace)
        let right = next.split(whereSeparator: \.isWhitespace)
        let bound = seconds * 8 + 2
        let suffix = left.suffix(bound)
        let prefix = right.prefix(bound)
        let matches = Self.align(suffix, prefix)
        guard !matches.isEmpty else {
            unaligned += 1
            text += " " + next
            return
        }
        let (i, j) = matches[matches.count / 2]
        let cut = i == left.count - 1 && j > 0 ? 0 : 1
        text = (left.prefix(i + cut) + right.dropFirst(j + cut)).joined(separator: " ")
    }

    private struct Alignment {
        var score = 0
        var matches = [(Int, Int)]()

        func penalized() -> Self {
            Self(score: score - 1, matches: matches)
        }
    }

    private static func align(_ left: ArraySlice<Substring>, _ right: ArraySlice<Substring>) -> [(Int, Int)] {
        func normalize(_ word: Substring) -> String {
            word.lowercased().filter { $0.isLetter || $0.isNumber }
        }
        let words = right.map(normalize)
        var row = (0...words.count).map { Alignment(score: -$0) }
        for i in left.indices {
            let word = normalize(left[i])
            var next = [Alignment()]
            for j in words.indices {
                var cell = row[j]
                if !word.isEmpty && word == words[j] {
                    cell.score += 2
                    cell.matches.append((i, j))
                } else {
                    cell.score -= 1
                }
                if row[j + 1].score - 1 > cell.score { cell = row[j + 1].penalized() }
                if next[j].score - 1 > cell.score { cell = next[j].penalized() }
                next.append(cell)
            }
            row = next
        }
        guard let best = row.max(by: { $0.score < $1.score }), best.score > 0 else { return [] }
        return best.matches
    }
}
