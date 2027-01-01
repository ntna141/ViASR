import argparse
import re
import statistics
from pathlib import Path

from score import read


def compare(directory, layers):
    def report(size, mode):
        return directory / f"{size}-{mode}.txt"

    def entries(path, prefix):
        return [line for line in path.read_text().splitlines() if line.startswith(prefix + "\t")]

    def peak(path):
        stats = path.with_suffix(".time").read_text()
        footprint = int(re.search(r"(\d+)\s+peak memory footprint", stats)[1]) / 2**20
        resident = int(re.search(r"(\d+)\s+maximum resident set size", stats)[1]) / 2**20
        return f"peak footprint {footprint:.1f} MiB, peak RSS {resident:.1f} MiB"

    def load_time(path):
        return float(path.read_text().splitlines()[0].split()[2])

    baseline = report(8, "final")
    segments = entries(baseline, "segment")
    references = entries(report(8, "profile"), "reference")
    if not segments or len(references) != 2:
        raise ValueError("Missing baseline data")
    for size in (8, layers):
        initial = report(size, "final")
        profile = report(size, "profile")
        if entries(profile, "reference") != references:
            raise ValueError(f"Different profile transcripts for {size} layers")
        blocks = entries(profile, "cycle")[0].split("\t")
        if blocks[4:blocks.index("predictions")] != [f"enc_{i:02}" for i in range(0, 48, size)]:
            raise ValueError(f"Unexpected encoder layout for {size} layers")
        print(f"{size} layers: first load {load_time(initial):.3f} s, {peak(initial)}")
        warm = [load_time(report(size, mode)) for mode in ("profile", "offline", "repeat", "preview")]
        print(f"  median cached load {statistics.median(warm):.3f} s")
        print(f"  profile: {peak(profile)}")
        for mode in ("final", "repeat", "offline", "preview"):
            path = report(size, mode)
            expected = read(report(8, mode) if mode in ("offline", "preview") else baseline)
            actual = read(path)
            if not expected or actual.keys() != expected.keys():
                raise ValueError(f"Missing or unexpected samples in {path}")
            changes = [key for key in expected if expected[key][3] != actual[key][3]]
            if changes:
                raise ValueError(f"Different transcripts in {path}: {changes}")
            if mode in ("final", "repeat") and entries(path, "segment") != segments:
                raise ValueError(f"Different segments in {path}")
            times = [row[2] for row in actual.values()]
            print(f"  {mode}: {len(times)} inputs, {sum(times) / 1000:.3f} s, "
                  f"mean {statistics.mean(times):.2f} ms, {peak(path)}")
    print(f"Matched all transcripts and {len(segments)} final segments including timestamps")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("directory", type=Path)
    parser.add_argument("layers", type=int, choices=(16, 24, 48))
    args = parser.parse_args()
    compare(args.directory, args.layers)
