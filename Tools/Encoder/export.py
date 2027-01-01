import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from graph import Model_pb2, bundle, check_source, compile_model, function

MODELS = ("front", "enc_00", "enc_08", "enc_16", "enc_24", "enc_32", "enc_40")
TIME_AXES = (448, 896, 1792, 3584)


def resized(shape, width):
    return [n * width // 448 if n in TIME_AXES else n for n in shape]


def resize_time(value, width):
    for dimension in value.type.tensorType.dimensions:
        if dimension.constant.size in TIME_AXES:
            if width:
                dimension.constant.size = dimension.constant.size * width // 448
            else:
                dimension.unknown.variadic = False


def specification(source, fixed=None, short=160):
    check_source(source)
    lines = (source / "model.mil").read_text().splitlines()
    spec = Model_pb2.Model(specificationVersion=9)
    spec.mlProgram.version = 1
    function(spec.mlProgram, spec.description, lines)
    main = spec.mlProgram.functions["main"]
    for value in main.inputs:
        resize_time(value, fixed)
    if fixed:
        for item in [*spec.description.input, *spec.description.output]:
            tensor = item.type.multiArrayType
            tensor.shape[:] = resized(tensor.shape, fixed)
    else:
        for item in spec.description.input:
            tensor = item.type.multiArrayType
            for width in (448, short):
                shape = tensor.enumeratedShapes.shapes.add().shape
                shape.extend(resized(tensor.shape, width))
        for item in spec.description.output:
            del item.type.multiArrayType.shape[:]
    for op in main.block_specializations[main.opset].operations:
        for value in op.outputs:
            resize_time(value, fixed)
        if op.type == "const" and "_shape_" in op.outputs[0].name:
            shape = op.attributes["val"].immediateValue.tensor.ints.values
            if shape[-1] != 448:
                raise ValueError(f"Unexpected reshape in {source}")
            shape[-1] = fixed or -1
    return spec


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--bundle", type=Path)
    mode.add_argument("--fixed", type=int, choices=(128, 160))
    mode.add_argument("--short", type=int, choices=(128, 160), default=160)
    args = parser.parse_args()
    if args.output.resolve() == args.source.resolve():
        parser.error("Choose a separate output directory")
    args.output.mkdir(parents=True, exist_ok=True)
    replacements = {}
    for name in MODELS:
        model = name + ".mlmodelc"
        spec = specification(args.source / model, args.fixed, args.short)
        compile_model(spec, args.source / model, args.output, name)
        replacements[model] = args.output / model
    if args.bundle:
        bundle(args.source, replacements, "flexible", args.bundle)


if __name__ == "__main__":
    main()
