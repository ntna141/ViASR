import argparse
import json
import re
import statistics
import unicodedata
from pathlib import Path


def words(text):
    return re.findall(r"[^\W_]+", unicodedata.normalize("NFC", text).casefold())


def edits(reference, prediction):
    previous = list(range(len(prediction) + 1))
    for i, left in enumerate(reference, 1):
        row = [i]
        for j, right in enumerate(prediction, 1):
            row.append(min(row[-1] + 1, previous[j] + 1, previous[j - 1] + (left != right)))
        previous = row
    return previous[-1]


def read(path):
    rows = {}
    for line in path.read_text().splitlines():
        if line.startswith(("clip\t", "preview\t")):
            kind, name, count, value, ms, text = line.split("\t", 5)
            key = (name, int(count)) if kind == "preview" else name
            rows[key] = (int(count), float(value), float(ms), text)
    return rows


def revision_run(path, refs):
    clips = read(path)
    if not refs or clips.keys() != refs.keys():
        raise ValueError(f"Missing or unexpected clips in {path}")
    segments = {name: [] for name in refs}
    joins = unaligned = 0
    for line in path.read_text().splitlines():
        if line.startswith("segment\t"):
            _, name, start, end, text = line.split("\t", 4)
            segments[name].append((start, end, text))
        if line.startswith("joins\t"):
            _, name, count, rejected = line.split("\t")
            joins += int(count)
            unaligned += int(rejected)
    for name, parts in segments.items():
        if len(parts) != clips[name][1] or " ".join(part[2] for part in parts) != clips[name][3]:
            raise ValueError(f"Incomplete segment record for {name} in {path}")
    errors = sum(edits(refs[k], words(row[3])) for k, row in clips.items())
    duration = sum(row[2] for row in clips.values())
    print(path.stem, "edits", errors, "boundaries", joins, "unaligned", unaligned, "ms", round(duration))
    return segments, unaligned


def compare_revisions(directory, refs, require):
    baseline, _ = revision_run(directory / "448-baseline.txt", refs)
    print("recordings", len(refs), "segments", sum(map(len, baseline.values())), "words", sum(map(len, refs.values())))
    for variant in ("128-overlap-1", "128-overlap-2", "128-overlap-3", "flex-revision"):
        segments, unaligned = revision_run(directory / f"{variant}.txt", refs)
        changed = [name for name in refs if segments[name] != baseline[name]]
        print("different segments in", changed)
        if variant == require and (changed or unaligned):
            raise SystemExit(f"{variant} failed exact 448 parity")


def fixed(directory, refs):
    baseline = read(directory / "448-repeat.txt")
    previews = read(directory / "448-preview.txt")
    if not previews or not refs or set(refs) != set(baseline):
        raise ValueError("Missing reference or baseline data")
    for width in [448, 160, 128]:
        final = read(directory / f"{width}-repeat.txt")
        live = read(directory / f"{width}-preview.txt")
        if final.keys() != baseline.keys() or live.keys() != previews.keys():
            raise ValueError("Mismatched inputs")
        errors = {k: edits(refs[k], words(row[3])) for k, row in final.items()}
        print(width, "clips", len(final), "forced splits", sum(r[0] for r in final.values()),
              "affected clips", sum(r[0] > 0 for r in final.values()))
        print("changed final texts", sum(row[3] != baseline[k][3] for k, row in final.items()))
        total = sum(map(len, refs.values()))
        print("reference edits", sum(errors.values()), "words", total, "WER", sum(errors.values()) / total)
        print("previews", len(live), "changed", sum(row[3] != previews[k][3] for k, row in live.items()))
        print("mean encoder ms", statistics.mean(r[1] for r in live.values()))
        print("mean preview ms", statistics.mean(r[2] for r in live.values()))
        print("total final ms", sum(r[2] for r in final.values()))
        first = read(directory / f"{width}-first.txt")
        print("repeat differences", sum(row[3] != first[k][3] for k, row in final.items()))
        for mode in ("preview", "repeat"):
            stats = (directory / f"{width}-{mode}.time").read_text()
            peak = re.search(r"(\d+)\s+peak memory footprint", stats)
            if peak:
                print(mode, "peak MiB", int(peak[1]) / 2**20)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("directory", type=Path)
    parser.add_argument("references", type=Path)
    parser.add_argument("--require", choices=("128-overlap-1", "128-overlap-2", "128-overlap-3", "flex-revision"))
    args = parser.parse_args()
    refs = {k: words(v) for k, v in json.loads(args.references.read_text()).items()}
    if args.require:
        compare_revisions(args.directory, refs, args.require)
    else:
        fixed(args.directory, refs)
