import argparse
import shutil
import struct
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from graph import Model_pb2, check_source, compile_model, feature, function, literal, set_type


def read(source):
    check_source(source)
    spec = Model_pb2.Model(specificationVersion=9)
    spec.mlProgram.version = 1
    function(spec.mlProgram, spec.description, (source / "model.mil").read_text().splitlines())
    return spec


def references(op):
    for binding in op.inputs.values():
        yield from binding.arguments


def select(operations, start, end):
    needed = {"cross_k", "cross_v"} if end == 48 else {f"x4_{end - 1}"}
    incoming = "x" if start % 8 == 0 else f"x4_{start - 1}"
    selected = []
    for op in reversed(operations):
        names = {value.name for value in op.outputs}
        if incoming in names:
            continue
        if needed & names:
            selected.append(op)
            needed -= names
            needed.update(arg.name for arg in references(op) if arg.name)
    if needed != {incoming, "cos", "sin", "attn_mask", "conv_mask"}:
        raise ValueError(f"Unexpected inputs for layers {start} to {end}: {needed}")
    return incoming, reversed(selected)


def move_weights(op, weights, packed, offsets):
    blobs = [arg.value for arg in references(op) if arg.HasField("value")]
    blobs.extend(op.attributes.values())
    for value in blobs:
        if not value.HasField("blobFileValue"):
            continue
        blob = value.blobFileValue
        key = (weights.name, blob.offset)
        if key not in offsets:
            weights.seek(blob.offset)
            header = bytearray(weights.read(64))
            magic, _, size, position = struct.unpack_from("<IIQQ", header)
            if magic != 0xDEADBEEF or position != blob.offset + 64:
                raise ValueError("Unexpected weight header")
            payload = weights.read(size)
            if len(payload) != size:
                raise ValueError("Truncated weight")
            offsets[key] = packed.tell()
            struct.pack_into("<Q", header, 16, packed.tell() + 64)
            packed.write(header)
            packed.write(payload)
            packed.write(bytes(-size % 64))
        blob.offset = offsets[key]


def partition(root, graphs, start, end, scratch):
    spec = Model_pb2.Model(specificationVersion=9)
    spec.mlProgram.version = 1
    spec.description.input.extend(graphs[0].description.input)
    main = spec.mlProgram.functions["main"]
    main.opset = "CoreML8"
    main.inputs.extend(graphs[0].mlProgram.functions["main"].inputs)
    block = main.block_specializations[main.opset]
    names = {value.name: value.name for value in main.inputs}
    previous = "x"
    offsets = {}
    with (scratch / "weights/weight.bin").open("wb") as packed:
        packed.write(bytes(64))
        for base in range(start // 8 * 8, end, 8):
            graph = graphs[base].mlProgram.functions["main"]
            stop = min(end, base + 8)
            incoming, selected = select(graph.block_specializations[graph.opset].operations, max(base, start), stop)
            rename = dict(names)
            rename[incoming] = previous
            prefix = f"b{base}_"
            with (root / f"enc_{base:02d}.mlmodelc/weights/weight.bin").open("rb") as weights:
                for item in selected:
                    op = block.operations.add()
                    op.CopyFrom(item)
                    label = op.attributes["name"].immediateValue.tensor.strings.values
                    label[0] = prefix + label[0]
                    for arg in references(op):
                        if arg.name:
                            arg.name = rename[arg.name]
                    for value in op.outputs:
                        key = value.name
                        rename[key] = key if key in ("cross_k", "cross_v") else prefix + key
                        value.name = rename[key]
                    move_weights(op, weights, packed, offsets)
            if stop != 48:
                previous = rename[f"x4_{stop - 1}"]
        packed.seek(0)
        packed.write(struct.pack("<II", len(offsets), 2))
    if end == 48:
        spec.description.output.extend(graphs[40].description.output)
        block.outputs.extend(["cross_k", "cross_v"])
    else:
        op = block.operations.add(type="identity")
        literal(op.attributes["name"], 'string("x_out")')
        op.inputs["x"].arguments.add(name=previous)
        shape = [1, 1280, 1, 448]
        set_type(op.outputs.add(name="x_out").type, "fp16", shape)
        feature(spec.description.output, "x_out", shape)
        block.outputs.append("x_out")
    return spec


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--layers", type=int, choices=[2, 4, 8, 12, 16, 24, 48], required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    graphs = {i: read(args.source / f"enc_{i:02d}.mlmodelc") for i in range(0, 48, 8)}
    for name in ("front.mlmodelc", "dec.mlmodelc"):
        check_source(args.source / name)
        shutil.copytree(args.source / name, args.output / name)
    for start in range(0, 48, args.layers):
        with tempfile.TemporaryDirectory() as temp:
            scratch = Path(temp)
            (scratch / "weights").mkdir()
            spec = partition(args.source, graphs, start, start + args.layers, scratch)
            compile_model(spec, scratch, args.output, f"enc_{start:02d}")


if __name__ == "__main__":
    main()
