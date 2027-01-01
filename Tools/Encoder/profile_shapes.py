import argparse
import csv
import statistics
from pathlib import Path


def summarize(path):
    with path.open() as stream:
        rows = csv.DictReader((line for line in stream if not line.startswith(("load ", "reference\t"))), delimiter="\t")
        records = list(rows)
    if not records or len(records) % 6:
        raise ValueError("Incomplete profile")
    columns = list(records[0])[3:]
    groups = {128: [], 448: []}
    for index, row in enumerate(records):
        width = 128 if index % 6 < 3 else 448
        key = tuple(int(row[field]) for field in ("cycle", "width", "pass"))
        if key != (index // 6 + 1, width, index % 3 + 1):
            raise ValueError(f"Unexpected profile order at {key}")
        row["blocks"] = float(row["predictions"]) - float(row["front"])
        row["combined"] = float(row["encoder"]) + float(row["decoder"])
        groups[width].append(row)

    for width, samples in groups.items():
        print(f"Width {width}, {len(samples) // 3} cycles, median milliseconds")
        print(f"{'stage':14} {'switch':>9} {'repeat':>9} {'extra':>9} {'control':>9}")
        for column in columns + ["blocks", "combined"]:
            values = [float(row[column]) for row in samples]
            first, second, third = (values[i::3] for i in range(3))
            extra = statistics.median(a - b for a, b in zip(first, second))
            control = statistics.median(b - c for b, c in zip(second, third))
            print(f"{column:14} {statistics.median(first):9.3f} {statistics.median(second):9.3f} {extra:9.3f} {control:9.3f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("profile", type=Path)
    summarize(parser.parse_args().profile)
