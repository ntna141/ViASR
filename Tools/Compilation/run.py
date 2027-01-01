import argparse
import json
import os
import shutil
import statistics
import subprocess
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def measure(root, jobs, output, env, build=False):
    command = ["swift", "test", "-c", "release", "--filter", "graphCompilation"]
    if not build:
        command.append("--skip-build")
    config = dict(env, VIASR_COMPILE=str(root), VIASR_JOBS=str(jobs), VIASR_REPORT=str(output))
    subprocess.run(command, cwd=ROOT, env=config, check=True)
    return json.loads(output.read_text())


def run(source, jobs, folder, env, build, passes):
    folder.mkdir()
    with tempfile.TemporaryDirectory(dir=folder) as temp:
        for model in source.glob("*.mlmodelc"):
            shutil.copytree(model, Path(temp) / model.name)
        reports = [measure(temp, jobs, folder / "first.json", env, build)]
        for index in range(1, passes + 1):
            reports.append(measure(temp, jobs, folder / f"repeat-{index}.json", env))
    return reports


def summarize(reports):
    first, *repeats = reports
    cached = statistics.median(item["load_ms"] for item in repeats)
    return {
        "first_ms": first["load_ms"],
        "cached_ms": cached,
        "peak_load_mib": first["peak_load_bytes"] / 2**20,
        "peak_process_mib": first["peak_bytes"] / 2**20,
        "encoder_ms": first["encoder_ms"],
        "distinct_load_times": first["load_ms"] > 2 * cached,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("model", type=Path)
    parser.add_argument("audio", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--variant", type=Path, action="append", default=[])
    parser.add_argument("--jobs", nargs="+", type=int, choices=(1, 2, 4), default=[1, 2])
    parser.add_argument("--cached-passes", type=int, default=3)
    args = parser.parse_args()
    sources = [args.model, *args.variant]
    if args.cached_passes < 1 or not (args.audio / "weather.wav").is_file():
        parser.error("Expected at least one cached pass and a directory containing weather.wav")
    for source in sources:
        if not all((source / f"{name}.mlmodelc").is_dir() for name in ("front", "enc_00", "dec")):
            parser.error(f"Missing Core ML models in {source}")
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    env = dict(os.environ, VIASR_MODEL=str(args.model.resolve()), VIASR_AUDIO=str(args.audio.resolve()))
    reference = None
    summary = {}
    for index, source in enumerate(sources):
        for jobs in dict.fromkeys(args.jobs):
            name = f"{index}-{source.name}-{jobs}"
            reports = run(source, jobs, output / name, env, not summary, args.cached_passes)
            if reference is None:
                reference = reports[0]["text"]
            if any(report["text"] != reference for report in reports):
                raise ValueError(f"{name} changed a transcript")
            summary[name] = summarize(reports)
            print(name, summary[name], flush=True)
            (output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")


if __name__ == "__main__":
    main()
