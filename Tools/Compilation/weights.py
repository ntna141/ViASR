import argparse
import json
import tempfile
from pathlib import Path

import numpy as np
from coremltools.libmilstoragepython import _BlobStorageReader, _BlobStorageWriter
from coremltools.proto import MIL_pb2 as mil

from partition import read
from graph import compile_model


def palette(reader, value):
    if value.HasField("blobFileValue"):
        return reader.read_fp16_data(value.blobFileValue.offset).view(np.float16)
    return np.frombuffer(value.immediateValue.tensor.bytes.values, dtype=np.float16)


def reduce_palette(indices, values, size):
    if values.size <= size:
        return indices, np.pad(values, (0, size - values.size), mode="edge")
    counts = np.bincount(indices, minlength=len(values))
    order = np.argsort(values)
    x = values[order].astype(np.float64)
    w = counts[order]
    mass, total, squares = [np.r_[0, np.cumsum(a)] for a in (w, w * x, w * x * x)]
    cost = np.full((size + 1, len(x) + 1), np.inf)
    split = np.zeros_like(cost, dtype=int)
    cost[0, 0] = 0
    for k in range(1, size + 1):
        for end in range(k, len(x) + 1):
            starts = slice(k - 1, end)
            n = mass[end] - mass[starts]
            s = total[end] - total[starts]
            errors = squares[end] - squares[starts] - s * s / np.maximum(n, 1)
            candidate = cost[k - 1, starts] + errors
            split[k, end] = k - 1 + np.argmin(candidate)
            cost[k, end] = candidate.min()
    table = np.empty(size, dtype=np.float16)
    mapping = np.empty(len(x), dtype=np.uint8)
    end = len(x)
    for k in range(size, 0, -1):
        start = split[k, end]
        table[k - 1] = (total[end] - total[start]) / max(1, mass[end] - mass[start])
        mapping[order[start:end]] = k - 1
        end = start
    return mapping[indices], table


def write_fp16(writer, value, data):
    value.blobFileValue.fileName = "@model_path/weights/weight.bin"
    value.blobFileValue.offset = writer.write_fp16_data(data.view(np.uint16))


def repack(spec, source, destination, name, width):
    reader = _BlobStorageReader(str(source / "weights/weight.bin"))
    writer = _BlobStorageWriter(str(destination / "weights/weight.bin"))
    main = spec.mlProgram.functions["main"]
    changed = []
    for op in main.block_specializations[main.opset].operations:
        if op.type == "const":
            value = op.attributes["val"]
            if value.HasField("blobFileValue"):
                if value.type.tensorType.dataType != mil.FLOAT16:
                    raise ValueError("Expected FP16 constants")
                write_fp16(writer, value, palette(reader, value))
        if op.type != "constexpr_lut_to_dense":
            continue
        code = op.inputs["indices"].arguments[0].value
        lut = op.inputs["lut"].arguments[0].value
        dtype = mil.DataType.Name(code.type.tensorType.dataType).lower()
        indices = getattr(reader, f"read_{dtype}_data")(code.blobFileValue.offset)
        values = palette(reader, lut)
        original = int(dtype[4:])
        bits = width or {1: 1, 2: 2, 3: 4, 4: 4, 6: 8}[original]
        if len(values) != 1 << original:
            raise ValueError("Expected one scalar palette per tensor")
        if bits == 16:
            data = values[indices]
            op.type = "const"
            op.ClearField("inputs")
            value = op.attributes["val"]
            value.type.CopyFrom(op.outputs[0].type)
            write_fp16(writer, value, data)
        else:
            remapped, table = reduce_palette(indices, values, 1 << bits)
            if not np.array_equal(table[remapped], values[indices]):
                changed.append(op.outputs[0].name)
            code.type.tensorType.dataType = mil.DataType.Value(f"UINT{bits}")
            code.blobFileValue.offset = getattr(writer, f"write_uint{bits}_data")(remapped)
            lut.type.tensorType.dimensions[-2].constant.size = len(table)
            write_fp16(writer, lut, table)
    if name != "lut4" and changed:
        raise ValueError(f"Unexpected weight changes in {name}: {changed}")
    print(f"{name}, tensors with changed values: {changed}", flush=True)


def export(root, output):
    source = root / "enc_00.mlmodelc"
    output.mkdir(parents=True, exist_ok=False)
    compile_model(read(source), source, output, "mixed")
    for name, bits in (("lut4", 4), ("lut8", 8), ("fp16", 16), ("aligned", None)):
        spec = read(source)
        with tempfile.TemporaryDirectory() as directory:
            scratch = Path(directory)
            (scratch / "weights").mkdir()
            repack(spec, source, scratch, name, bits)
            compile_model(spec, scratch, output, name)
    for metadata in output.glob("*.mlmodelc/metadata.json"):
        target = json.loads(metadata.read_text())[0]["availability"]["iOS"]
        if tuple(map(int, target.split("."))) > (18, 0):
            raise ValueError(f"{metadata.parent.name} requires iOS {target}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("model", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    export(args.model, args.output)
