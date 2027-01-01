"""Inspect the pinned public ProWorld object checkpoint as inert data.

Read the pickle opcodes as metadata. No unpickling, imports from the archive,
external callbacks or execution of the serialized model. Only this exact file
and its contiguous native storage layout are supported. Output is a private
numeric NPZ for later comparison with a separately constructed model.
"""
import argparse
import hashlib
from io import BytesIO
import math
from pathlib import Path
import pickletools
import zipfile

import numpy as np


REVISION = "26eef828d49d7319bfc1798d3138773830a49c8a"
DIGEST = "6a7c67530e2c3b83f411b207181da76cfa0dbd92811fd7a3085db7ab62c707cc"
PREFIX = "lewm_hyperbolic_epoch_100_object/"


def check(condition, detail):
    if not condition:
        raise ValueError(detail)


def metadata(raw):
    # A GLOBAL stays a string. NEWOBJ and BUILD only record attribute maps.
    stack, markers, memo = [], [], {}
    for op, arg, pos in pickletools.genops(raw):
        name = op.name
        if name == "PROTO":
            check(arg == 2, "protocol")
        elif name in ("GLOBAL", "BINUNICODE", "BININT", "BININT1", "BININT2", "BINFLOAT", "NONE"):
            stack.append(arg)
        elif name in ("NEWTRUE", "NEWFALSE"):
            stack.append(name == "NEWTRUE")
        elif name in ("EMPTY_DICT", "EMPTY_LIST", "EMPTY_TUPLE"):
            stack.append({"EMPTY_DICT": {}, "EMPTY_LIST": [], "EMPTY_TUPLE": ()}[name])
        elif name in ("BINPUT", "LONG_BINPUT"):
            memo[arg] = stack[-1]
        elif name in ("BINGET", "LONG_BINGET"):
            stack.append(memo[arg])
        elif name == "MARK":
            markers.append(len(stack))
        elif name in ("SETITEMS", "TUPLE", "APPENDS"):
            start = markers.pop()
            values = stack[start:]
            del stack[start:]
            if name == "TUPLE":
                stack.append(tuple(values))
            elif name == "SETITEMS":
                check(len(values) % 2 == 0, "odd key count")
                stack[-1].update(zip(values[::2], values[1::2]))
            else:
                stack[-1].extend(values)
        elif name in ("TUPLE1", "TUPLE2", "TUPLE3"):
            n = int(name[-1])
            stack[-n:] = [tuple(stack[-n:])]
        elif name == "SETITEM":
            value, key = stack.pop(), stack.pop()
            stack[-1][key] = value
        elif name == "BINPERSID":
            check(stack[-1][0] == "storage", "unknown storage")
        elif name == "NEWOBJ":
            args, kind = stack.pop(), stack.pop()
            check(not args, "unexpected constructor arguments")
            stack.append({"class_name": kind})
        elif name == "BUILD":
            attributes = stack.pop()
            stack[-1].update(attributes)
        elif name == "REDUCE":
            args, kind = stack.pop(), stack.pop()
            if kind == "collections OrderedDict" and not args:
                stack.append({})
            elif kind == "__builtin__ set":
                stack.append(set(args[0]))
            elif kind in ("torch._utils _rebuild_parameter", "torch_npu.npu._format Format"):
                stack.append(args[0])
            elif kind == "torch_npu.utils.storage _rebuild_npu_tensor":
                stack.append(args)
            else:
                raise ValueError(f"unsupported metadata at {pos}: {kind}")
        elif name == "STOP":
            check(len(stack) == 1 and not markers, "incomplete metadata")
            return stack[0]
        else:
            raise ValueError(f"unexpected opcode at {pos}: {name}")
    raise ValueError("missing end of metadata")


def tensors(module, prefix=""):
    for collection in ("_parameters", "_buffers"):
        for name, tensor in module[collection].items():
            if tensor is not None and name not in module["_non_persistent_buffers_set"]:
                yield prefix + name, tensor
    for name, child in module["_modules"].items():
        if child is not None:
            yield from tensors(child, prefix + name + ".")


def inspect(path):
    raw = path.read_bytes()
    check(hashlib.sha256(raw).hexdigest() == DIGEST, "unexpected checkpoint digest")
    arrays, used = {}, set()
    with zipfile.ZipFile(BytesIO(raw)) as archive:
        check(archive.read(PREFIX + "byteorder") == b"little", "byte order")
        obj = metadata(archive.read(PREFIX + "data.pkl"))
        check(obj["class_name"] == "__main__ HyperbolicJEPA", "model type")
        for name, record in tensors(obj):
            storage, offset, shape, stride, _, _, layout = record
            _, kind, key, device, count = storage
            # The image patch convolution is stored in NCHW, others in ND.
            expected = 0 if name == "encoder.embeddings.patch_embeddings.projection.weight" else 2
            check(device == "cpu" and layout == expected and offset == 0, name + " layout")
            check(math.prod(shape) == count and key not in used and name not in arrays, name)
            dtype = {"torch FloatStorage": "<f4", "torch LongStorage": "<i8"}[kind]
            data = np.frombuffer(archive.read(PREFIX + "data/" + key), dtype=dtype).reshape(shape)
            check(tuple(s // data.itemsize for s in data.strides) == stride, name + " stride")
            check(np.isfinite(data).all(), name + " nonfinite")
            arrays[name] = data
            used.add(key)
        available = {p.split("/")[-1] for p in archive.namelist() if p.startswith(PREFIX + "data/")}
        check(used == available and len(used) == 310, "unaccounted storage")
    return arrays


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--out", type=Path, help="New, local-only numeric .npz")
    args = parser.parse_args()
    arrays = inspect(args.checkpoint)
    print("Verified", len(arrays), "arrays, including buffers, revision", REVISION)
    print("Action projection:", arrays["action_encoder.patch_embed.weight"].shape)
    if args.out:
        check(args.out.suffix == ".npz", "expected .npz")
        with args.out.open("xb") as out:
            np.savez(out, **arrays)
        with np.load(args.out, allow_pickle=False) as restored:
            check(set(restored.files) == set(arrays), "key mismatch")
            for name, data in arrays.items():
                item = restored[name]
                check(item.shape == data.shape and item.dtype == data.dtype and
                      item.tobytes() == data.tobytes(), name)
        print("Verified exact NPZ round trip.")


if __name__ == "__main__":
    main()
