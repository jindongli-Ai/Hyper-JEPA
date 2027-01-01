"""Count tasks in the four published H-JEPA archives without loading tensors.

Only the first 128 KiB of each pinned file is needed. This checks the CRC of
data.pkl, not the checksum of the full archive. No pickle object is executed.
"""
from collections import Counter
import json
import pickletools
import struct
from urllib.request import Request, urlopen
import zlib


BASE = ("https://huggingface.co/datasets/jepa-world-models/h-jepa/resolve/"
        "0ce30a1343a46483e680a012c9328675fb57f87c/eval_trajs/")
FILES = {
    "cube": ("ogbench/goal_offset_20_pickup_val.pt", 0x8bfbd3f7),
    "pusht": ("pusht/goal_offset_75_val.pt", 0x6d9d1931),
    "fourroom": ("fourroom/fourroom_tp35_cross2_goal75_n50_d1.pt", 0xb37a0781),
    "ant": ("ant/expert_grid_d3_n50.pt", 0x1463ffb7),
}
LIMIT = 128 * 1024


def read_metadata(prefix, expected_crc):
    """Read the first, uncompressed PyTorch ZIP member and its descriptor."""
    if len(prefix) < 30 or not prefix.startswith(b'PK\x03\x04'):
        raise ValueError("Missing ZIP local header")
    flags, compression = struct.unpack_from("<HH", prefix, 6)
    name_len, extra_len = struct.unpack_from("<HH", prefix, 26)
    if (compression or not flags & 8
            or not prefix[30:30 + name_len].endswith(b'/data.pkl')):
        raise ValueError("Unexpected first ZIP member")
    start = 30 + name_len + extra_len
    end = prefix.find(b'PK\x07\x08', start)
    if end < 0 or end + 16 > len(prefix):
        raise ValueError("Missing ZIP descriptor")
    crc, size, raw = struct.unpack_from("<III", prefix, end + 4)
    data = prefix[start:end]
    if not (size == raw == len(data) and expected_crc == crc == zlib.crc32(data)):
        raise ValueError("Unexpected metadata size or CRC")
    return data


def integer_list(ops, key):
    """Only accept the flat literal integer lists in this specific release."""
    positions = [i for i, (op, arg) in enumerate(ops)
                 if op == "BINUNICODE" and arg == key]
    if len(positions) != 1:
        raise ValueError(f"Expected exactly one {key} field")
    values = []
    for op, arg in ops[positions[0] + 1:]:
        if op in {"BINPUT", "LONG_BINPUT", "EMPTY_LIST", "MARK"}:
            continue
        if op in {"BININT1", "BININT2", "BININT"}:
            values.append(arg)
        elif op == "APPENDS" and values:
            return values
        else:
            raise ValueError(f"Unexpected {op} inside {key}")
    raise ValueError(f"Incomplete {key}")


def summarize(prefix, expected_crc):
    data = read_metadata(prefix, expected_crc)
    ops = [(op.name, arg) for op, arg, _ in pickletools.genops(data)]
    episodes = integer_list(ops, "episodes_idx")
    starts = integer_list(ops, "start_steps")
    if len(episodes) != len(starts):
        raise ValueError("Episode and start counts differ")
    counts = Counter(episodes)
    return dict(tasks=len(episodes), unique_pairs=len(set(zip(episodes, starts))),
                episode_ids=len(counts), tasks_per_id_histogram=dict(Counter(counts.values())),
                metadata_bytes=len(data), metadata_crc32=f"{expected_crc:08x}")


def main():
    for env, (path, crc) in FILES.items():
        request = Request(BASE + path, headers={"Range": f"bytes=0-{LIMIT - 1}"})
        with urlopen(request, timeout=30) as response:
            prefix = response.read(LIMIT)
        print(env, json.dumps(summarize(prefix, crc), sort_keys=True))


if __name__ == "__main__":
    main()
