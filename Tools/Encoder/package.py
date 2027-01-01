import argparse
import hashlib
import json
import plistlib
import zlib
from pathlib import Path


def package(directory, destination):
    manifest = destination / "Assets.json"
    files = json.loads(manifest.read_text())
    graphs = {}
    for asset in files:
        name = asset["path"]
        if not name.startswith(("front.mlmodelc/", "enc_")):
            continue
        content = (directory / name).read_bytes()
        digest = hashlib.sha256(content).hexdigest()
        if name.endswith("weights/weight.bin"):
            if digest != asset["sha256"]:
                raise ValueError(f"Unexpected weights for {name}")
            continue
        if name.endswith("model.mil"):
            signature = content.splitlines()[3]
            shapes = (b'"mel", [1, 1, 1024, 128]', b'"mel", [1, 1, 3584, 128]') if name.startswith("front.") else (
                b'"x", [1, 1280, 1, 128]', b'"x", [1, 1280, 1, 448]'
            )
            if b"EnumeratedShapes" not in signature or not all(shape in signature for shape in shapes):
                raise ValueError(f"Expected 128 and 448 positions for {name}")
        asset["streaming"] = {"size": len(content), "sha256": digest}
        graphs[name] = content
    archive = plistlib.dumps(graphs, fmt=plistlib.FMT_BINARY)
    compressor = zlib.compressobj(level=9, wbits=-15)
    (destination / "Encoder128.deflate").write_bytes(compressor.compress(archive) + compressor.flush())
    manifest.write_text(json.dumps(files, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("graphs", type=Path)
    args = parser.parse_args()
    package(args.graphs, Path(__file__).resolve().parents[2] / "Sources/ViASR2B")
