import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from graph import Model_pb2, bundle, check_source, compile_model, function


def export(source, output, width, split):
    lines = (source / "model.mil").read_text().splitlines()
    spec = Model_pb2.Model(specificationVersion=9)
    spec.mlProgram.version = 1
    if split:
        spec.description.defaultFunctionName = "decode"
        for name, size, index in (("prefill", 8, 5), ("decode", width, 0 if width > 1 else None)):
            desc = spec.description.functions.add(name=name)
            function(spec.mlProgram, desc, lines, name, size, index)
    else:
        function(spec.mlProgram, spec.description, lines, "main", width)
    prefix = "split" if split else "w"
    compile_model(spec, source, output, f"{prefix}{width}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--split", action="store_true")
    parser.add_argument("--widths", nargs="+", type=int, choices=(1, 2, 4, 8), default=None)
    parser.add_argument("--bundle", type=Path)
    args = parser.parse_args()
    if args.widths is None:
        args.widths = [1, 2, 4, 8] if args.split else [8]
    if not args.split and args.widths != [8]:
        parser.error("The six-token prompt requires width 8 or --split")
    if args.bundle and (not args.split or 1 not in args.widths):
        parser.error("--bundle requires --split and width 1")
    if args.source.name != "dec.mlmodelc":
        parser.error("Expected dec.mlmodelc")
    check_source(args.source)
    args.output.mkdir(parents=True, exist_ok=True)
    for width in args.widths:
        export(args.source, args.output, width, args.split)
    if args.bundle:
        bundle(args.source.parent, {"dec.mlmodelc": args.output / "split1.mlmodelc"}, "split", args.bundle)


if __name__ == "__main__":
    main()
