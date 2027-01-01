import argparse
import json
import os
import shutil
import subprocess
import tempfile
from pathlib import Path
from statistics import median

import numpy as np

from run import ROOT


def measure(source, folder, env, clips, plan, build):
    folder.mkdir(parents=True)
    with tempfile.TemporaryDirectory(dir=folder) as temp:
        block = Path(temp) / "enc_00.mlmodelc"
        shutil.copytree(source, block)
        for name in ("first", "repeat"):
            path = folder / name
            path.mkdir()
            report = path / "report.json"
            config = dict(env, VIASR_WEIGHT_BLOCK=str(block), VIASR_REPORT=str(report),
                          VIASR_PLAN=str(int(plan and name == "repeat")))
            config.pop("VIASR_CLIPS", None)
            if clips and name == "first":
                config["VIASR_CLIPS"] = str(clips.resolve())
            command = ["swift", "test", "-c", "release", "--filter", "weightRepresentation"]
            if not build or name == "repeat":
                command.append("--skip-build")
            with (path / "log").open("w") as log:
                subprocess.run(command, cwd=ROOT, env=config, stdout=log, stderr=subprocess.STDOUT, check=True)
            print(path, round(json.loads(report.read_text())["load_ms"], 2), flush=True)


def compare(reference, candidate):
    def clips(path):
        return json.loads((path / "report.json").read_text())["clips"]

    names = clips(reference)
    if names != clips(candidate):
        raise ValueError("Different inputs")
    error = energy = worst = 0.0
    exact = 0
    for i in range(len(names)):
        a, b = [np.fromfile(path / f"{i}.f16", dtype="<f2").astype(np.float64)
                for path in (reference, candidate)]
        if not a.size or a.shape != b.shape or not np.isfinite(b).all():
            raise ValueError(f"Invalid output for {names[i]}")
        exact += int(np.array_equal(a, b))
        diff = float(np.sum((a - b) ** 2))
        norm = float(np.sum(a ** 2))
        error += diff
        energy += norm
        worst = max(worst, (diff / norm) ** 0.5)
    return dict(clips=len(names), exact=exact, relative_l2=(error / energy) ** 0.5, worst_relative_l2=worst)


def summarize(output, rounds, cpu):
    sizes = json.loads((output / "sizes.json").read_text())
    result = {"compute": "cpu" if cpu else "cpuAndNeuralEngine", "rounds": rounds, "models": {}}
    for key, size in sizes.items():
        first, repeat = [[json.loads((output / str(i) / key / name / "report.json").read_text())
                          for i in range(rounds)] for name in ("first", "repeat")]
        metrics = dict(
            weight_bytes=size,
            first_ms=median(r["load_ms"] for r in first),
            repeat_ms=median(r["load_ms"] for r in repeat),
            first_prediction_ms=median(r["first_prediction_ms"] for r in first),
            prediction_ms=median(r["prediction_ms"] for r in first),
            peak_load_mib=median(r["peak_load_bytes"] for r in first) / 2**20,
            peak_process_mib=median(r["peak_bytes"] for r in first) / 2**20,
            output=compare(output / "0/stock/first", output / "0" / key / "first"),
        )
        if not cpu:
            metrics.update({k: repeat[0][k] for k in ("preferred_ane", "preferred_other")})
        result["models"][key] = metrics
    (output / "summary.json").write_text(json.dumps(result, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("model", type=Path)
    parser.add_argument("audio", type=Path)
    parser.add_argument("exports", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--clips", type=Path)
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("--cpu", action="store_true")
    args = parser.parse_args()
    if args.rounds < 1 or not (args.audio / "weather.wav").is_file():
        parser.error("Expected positive rounds and audio with weather.wav")
    sources = {"stock": args.model / "enc_00.mlmodelc"}
    for name in ("mixed", "aligned", "lut4", "lut8", "fp16"):
        sources[name] = args.exports / f"{name}.mlmodelc"
    sizes = {key: (source / "weights/weight.bin").stat().st_size for key, source in sources.items()}
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    (output / "sizes.json").write_text(json.dumps(sizes, indent=2) + "\n")
    env = dict(os.environ, VIASR_MODEL=str(args.model.resolve()), VIASR_AUDIO=str(args.audio.resolve()),
               VIASR_CPU=str(int(args.cpu)))
    for index in range(args.rounds):
        order = list(sources)
        if index % 2:
            order.reverse()
        for key in order:
            folder = output / str(index) / key
            measure(sources[key], folder, env, args.clips if index == 0 else None,
                    not args.cpu and index == 0, index == 0 and key == "stock")
    summarize(output, args.rounds, args.cpu)


if __name__ == "__main__":
    main()
