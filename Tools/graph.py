import hashlib
import json
import re
import shutil
import struct
import subprocess
import tempfile
from pathlib import Path

from coremltools.models.utils import save_spec
from coremltools.proto import FeatureTypes_pb2, MIL_pb2 as mil, Model_pb2

MANIFEST = Path(__file__).resolve().parents[1] / "Sources/ViASR2B/Assets.json"
ASSETS = {asset["path"]: asset for asset in json.loads(MANIFEST.read_text())}
TYPES = {"fp16": mil.FLOAT16, "int32": mil.INT32, "bool": mil.BOOL, "string": mil.STRING}
DECL = re.compile(r"(tensor<\w+, \[[\d, ]+\]>|\w+) (\w+)")


def resize(shape, width):
    if width != 8 and len(shape) == 4 and shape[0] == 1:
        shape[2] = {8: width, 16: width * 2}.get(shape[2], shape[2])
        shape[3] = {8: width, 520: 512 + width}.get(shape[3], shape[3])
    return shape


def set_type(target, dtype, shape):
    tensor = target.tensorType
    tensor.dataType = TYPES[dtype] if dtype in TYPES else mil.DataType.Value(dtype.upper())
    tensor.rank = len(shape)
    for dim in shape:
        tensor.dimensions.add().constant.size = dim


def parse_type(text):
    if text.startswith("tensor"):
        dtype, shape = text[7:-1].split(", ", 1)
        return dtype, json.loads(shape)
    return text, []


def literal(target, expression, width=8):
    kind, data = expression[:-1].split("(", 1)
    dtype, shape = parse_type(kind)
    set_type(target.type, dtype, shape)
    if data.startswith("BLOBFILE"):
        target.blobFileValue.fileName = "@model_path/weights/weight.bin"
        target.blobFileValue.offset = int(re.search(r"uint64\((\d+)\)", data)[1])
        return
    tensor = target.immediateValue.tensor
    if dtype == "fp16":
        numbers = [float.fromhex(v) for v in data.replace("[", "").replace("]", "").split(",")]
        tensor.bytes.values = struct.pack(f"<{len(numbers)}e", *numbers)
    elif dtype == "int32":
        tensor.ints.values.extend(resize(json.loads(data), width) if shape else [int(data)])
    elif dtype == "bool":
        tensor.bools.values.append(json.loads(data))
    elif dtype == "string":
        tensor.strings.values.append(json.loads(data))
    else:
        raise ValueError(expression)


def feature(items, name, shape):
    item = items.add(name=name)
    tensor = item.type.multiArrayType
    tensor.dataType = FeatureTypes_pb2.ArrayFeatureType.FLOAT16
    tensor.shape.extend(shape)


def select_position(block, position):
    for key, values in (("begin", [0, 0, 0, position]), ("size", [1, 1024, 1, 1])):
        op = block.operations.add(type="const")
        literal(op.attributes["name"], f'string("head_{key}")')
        literal(op.attributes["val"], f"tensor<int32, [4]>({values})")
        set_type(op.outputs.add(name=f"head_{key}").type, "int32", [4])
    op = block.operations.add(type="slice_by_size")
    literal(op.attributes["name"], 'string("head_input")')
    set_type(op.outputs.add(name="head_input").type, "fp16", [1, 1024, 1, 1])
    for key, value in (("x", "x3_7"), ("begin", "head_begin"), ("size", "head_size")):
        op.inputs[key].arguments.add(name=value)


def function(program, desc, lines, name="main", width=8, position=None):
    results = lines[-2].split("-> (", 1)[1].removesuffix(");").split(", ")
    fn = program.functions[name]
    fn.opset = "CoreML8"
    block = fn.block_specializations[fn.opset]
    for kind, key in DECL.findall(lines[3].split("(", 1)[1]):
        dtype, shape = parse_type(kind)
        shape = resize(shape, width)
        set_type(fn.inputs.add(name=key).type, dtype, shape)
        feature(desc.input, key, shape)
    head = False
    for line in lines[4:-2]:
        outputs, body = line.strip().split(" = ", 1)
        call, attrs = body[:-2].split(")[name = ", 1)
        opcode, inputs = call.split("(", 1)
        if position is not None and " nf_abs" in outputs:
            head = True
            select_position(block, position)
        if " logits" in outputs and opcode != "identity":
            raise ValueError("Unexpected head")
        if " k_cat_axis" in outputs:
            head = False
        op = block.operations.add(type=opcode)
        label, _, val = attrs.partition(", val = ")
        literal(op.attributes["name"], label)
        for kind, key in DECL.findall(outputs):
            dtype, shape = parse_type(kind)
            shape = resize(shape, 1 if head else width)
            set_type(op.outputs.add(name=key).type, dtype, shape)
            if key in results:
                feature(desc.output, key, shape)
                block.outputs.append(key)
        if opcode == "const":
            literal(op.attributes["val"], val, width if "_shape_" in key else 8)
        elif opcode == "constexpr_lut_to_dense":
            indices, lut = inputs.removeprefix("indices = ").split(", lut = ")
            for k, value in (("indices", indices), ("lut", lut)):
                literal(op.inputs[k].arguments.add().value, value)
        else:
            for arg in re.split(r", (?=\w+ = )", inputs):
                key, value = arg.split(" = ")
                for variable in value.strip("()").split(", "):
                    if head and variable == "x3_7":
                        variable = "head_input"
                    op.inputs[key].arguments.add(name=variable)


def compile_model(spec, source, output, name):
    with tempfile.TemporaryDirectory() as temp:
        path = Path(temp) / f"{name}.mlpackage"
        save_spec(spec, str(path), weights_dir=str(source / "weights"))
        proto = path / "Data/com.apple.CoreML/model.mlmodel"
        proto.write_bytes(spec.SerializeToString(deterministic=True))
        subprocess.run(["xcrun", "coremlcompiler", "compile", path, output], check=True)


def check_source(source):
    for path in ("model.mil", "weights/weight.bin"):
        digest = ASSETS[f"{source.name}/{path}"]["sha256"]
        with (source / path).open("rb") as handle:
            if hashlib.file_digest(handle, "sha256").hexdigest() != digest:
                raise ValueError(f"Unsupported model file {source / path}")


def bundle(root, replacements, variant, destination):
    if destination.exists():
        raise FileExistsError(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=destination.parent) as temp:
        staged = Path(temp) / "ane"
        for name, asset in ASSETS.items():
            path = Path(name)
            source = replacements.get(path.parts[0], root / path.parts[0]) / path.relative_to(path.parts[0])
            target = staged / path
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(source, target)
            expected = asset.get(variant, asset)
            with target.open("rb") as handle:
                if hashlib.file_digest(handle, "sha256").hexdigest() != expected["sha256"]:
                    raise ValueError(f"Unexpected file {path}. Check model revision and coremlcompiler version.")
        staged.rename(destination)
