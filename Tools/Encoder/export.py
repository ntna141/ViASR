import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from graph import Model_pb2, bundle, check_source, compile_model, function

MODELS = ("front", "enc_00", "enc_08", "enc_16", "enc_24", "enc_32", "enc_40")
WIDTHS = (448, 160)
TIME_AXES = (448, 896, 1792, 3584)


def variable_time(value):
    for dimension in value.type.tensorType.dimensions:
        if dimension.constant.size in TIME_AXES:
            dimension.unknown.variadic = False


def export(source, output):
    check_source(source)
    lines = (source / "model.mil").read_text().splitlines()
    spec = Model_pb2.Model(specificationVersion=9)
    spec.mlProgram.version = 1
    function(spec.mlProgram, spec.description, lines)
    main = spec.mlProgram.functions["main"]
    for value in main.inputs:
        variable_time(value)
    for item in spec.description.input:
        tensor = item.type.multiArrayType
        for width in WIDTHS:
            shape = tensor.enumeratedShapes.shapes.add().shape
            shape.extend(n * width // 448 if n in TIME_AXES else n for n in tensor.shape)
    for item in spec.description.output:
        del item.type.multiArrayType.shape[:]
    for op in main.block_specializations[main.opset].operations:
        for value in op.outputs:
            variable_time(value)
        if op.type == "const" and "_shape_" in op.outputs[0].name:
            shape = op.attributes["val"].immediateValue.tensor.ints.values
            if shape[-1] != 448:
                raise ValueError(f"Unexpected reshape in {source}")
            shape[-1] = -1
    compile_model(spec, source, output, source.stem)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--bundle", type=Path)
    args = parser.parse_args()
    if args.output.resolve() == args.source.resolve():
        parser.error("Choose a separate output directory")
    args.output.mkdir(parents=True, exist_ok=True)
    replacements = {}
    for name in MODELS:
        model = name + ".mlmodelc"
        export(args.source / model, args.output)
        replacements[model] = args.output / model
    if args.bundle:
        bundle(args.source, replacements, "flexible", args.bundle)


if __name__ == "__main__":
    main()
