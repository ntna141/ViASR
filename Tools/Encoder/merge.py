import argparse
import shutil
import tempfile
from pathlib import Path

from export import MODELS, compile_model, specification


def merge(sources, output):
    with tempfile.TemporaryDirectory(dir=output) as temp:
        package = Path(temp)
        weights = package / "weights"
        weights.mkdir()
        previous = None
        for index, source in enumerate(sources):
            spec = specification(source, short=128)
            fn = spec.mlProgram.functions["main"]
            block = fn.block_specializations[fn.opset]
            if index == 0:
                result = spec
                target = block
            elif fn.inputs != result.mlProgram.functions["main"].inputs:
                raise ValueError(f"Incompatible inputs in {source}")

            filename = source.stem + ".bin"
            shutil.copyfile(source / "weights/weight.bin", weights / filename)
            names = {v.name: v.name for v in fn.inputs}
            if previous is not None:
                names["x"] = previous
            final = index == len(sources) - 1
            for op in block.operations:
                for arg in op.inputs.values():
                    for binding in arg.arguments:
                        if binding.name:
                            binding.name = names[binding.name]
                        elif binding.value.HasField("blobFileValue"):
                            binding.value.blobFileValue.fileName = "@model_path/weights/" + filename
                for value in op.attributes.values():
                    if value.HasField("blobFileValue"):
                        value.blobFileValue.fileName = "@model_path/weights/" + filename
                for value in op.outputs:
                    key = value.name
                    if not final or key not in block.outputs:
                        value.name = source.stem + "_" + key
                    names[key] = value.name
                op.attributes["name"].immediateValue.tensor.strings.values[0] = op.outputs[0].name
            if index:
                target.operations.extend(block.operations)
            if not final:
                if list(block.outputs) != ["x_out"] or target.operations[-1].type != "identity":
                    raise ValueError(f"Unexpected output in {source}")
                previous = target.operations[-1].inputs["x"].arguments[0].name
                del target.operations[-1]
            else:
                del target.outputs[:]
                target.outputs.extend(block.outputs)
                result.description.CopyFrom(spec.description)
        compile_model(result, package, output, sources[0].stem)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--layers", choices=(8, 16, 24, 48), type=int, default=16)
    args = parser.parse_args()
    args.output.mkdir(parents=True)
    front = args.source / "front.mlmodelc"
    compile_model(specification(front, short=128), front, args.output, "front")
    blocks = [args.source / (name + ".mlmodelc") for name in MODELS[1:]]
    count = args.layers // 8
    for start in range(0, len(blocks), count):
        if count == 1:
            block = blocks[start]
            compile_model(specification(block, short=128), block, args.output, block.stem)
        else:
            merge(blocks[start:start + count], args.output)
    for name in ("dec.mlmodelc", "assets"):
        shutil.copytree(args.source / name, args.output / name)
    for name in ("bundle.json", "host_tables.npz"):
        shutil.copyfile(args.source / name, args.output / name)


if __name__ == "__main__":
    main()
