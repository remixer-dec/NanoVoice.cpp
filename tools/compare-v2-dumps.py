#!/usr/bin/env python3
"""Compare saved immutable v2 goldens with native C++ debug dumps.

No PyTorch, ONNX, or eSpeak dependency is used. Set INFLECT_DUMP_DIR for a
native run; that directory's v2_manifest.tsv is the candidate contract.
"""

from __future__ import annotations

import argparse
import array
import json
import math
from pathlib import Path
import sys


def candidate_manifest(root: Path) -> dict[str, dict[str, object]]:
    result = {}
    for line in (root / "v2_manifest.tsv").read_text(encoding="utf-8").splitlines():
        if not line:
            continue
        name, dtype, shape, count, file = line.split("\t")
        result[name] = {
            "dtype": dtype,
            "shape": shape,
            "count": int(count),
            "file": file,
        }
    vocoder_manifest = root / "manifest.txt"
    if vocoder_manifest.is_file():
        for line in vocoder_manifest.read_text(encoding="utf-8").splitlines():
            fields = line.split()
            if len(fields) != 4 or not fields[3].startswith("count="):
                continue
            native_name, dtype, shape, count_field = fields
            mapped = None
            if native_name == "vocoder_conv_pre":
                mapped = "decoder/pre_convolution"
            elif native_name.startswith("vocoder_upsample_"):
                mapped = "decoder/upsample_" + native_name.rsplit("_", 1)[1]
            elif native_name.startswith("vocoder_resblock_avg_"):
                mapped = "decoder/stage_" + native_name.rsplit("_", 1)[1] + "_average"
            elif native_name.startswith("vocoder_resblock_"):
                parts = native_name.split("_")
                mapped = f"decoder/stage_{parts[-2]}_residual_{parts[-1]}"
            elif native_name == "vocoder_post_activation":
                mapped = "decoder/post_activation"
            elif native_name == "vocoder_conv_post":
                mapped = "decoder/final_convolution"
            elif native_name == "vocoder_tanh":
                mapped = "decoder/waveform"
            if mapped:
                result[mapped] = {
                    "dtype": dtype,
                    "shape": shape,
                    "count": int(count_field.removeprefix("count=")),
                    "file": native_name + "." + dtype,
                }
    return result


def read_values(path: Path, typecode: str) -> array.array:
    values = array.array(typecode)
    with path.open("rb") as source:
        values.fromfile(source, path.stat().st_size // values.itemsize)
    if sys.byteorder != "little":
        values.byteswap()
    return values


def correlation(left: array.array, right: array.array) -> float:
    count = len(left)
    if count == 0:
        return 1.0
    mean_left = math.fsum(left) / count
    mean_right = math.fsum(right) / count
    covariance = math.fsum(
        (a - mean_left) * (b - mean_right) for a, b in zip(left, right)
    )
    norm_left = math.fsum((a - mean_left) ** 2 for a in left)
    norm_right = math.fsum((b - mean_right) ** 2 for b in right)
    denominator = math.sqrt(norm_left * norm_right)
    return covariance / denominator if denominator else float(left == right)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("golden", type=Path)
    parser.add_argument("candidate", type=Path)
    parser.add_argument("--max-abs", type=float, default=1e-4)
    parser.add_argument("--waveform-correlation", type=float, default=0.99999)
    args = parser.parse_args(argv)
    golden_manifest = json.loads(
        (args.golden / "manifest.json").read_text(encoding="utf-8")
    )["tensors"]
    candidates = candidate_manifest(args.candidate)
    failures = 0
    compared = 0
    for name, candidate in candidates.items():
        if name not in golden_manifest:
            print(f"skip {name}: absent from golden")
            continue
        golden = golden_manifest[name]
        if golden["dtype"] != candidate["dtype"] or golden["count"] != candidate["count"]:
            print(
                f"FAIL {name}: dtype/count golden={golden['dtype']}/{golden['count']} "
                f"candidate={candidate['dtype']}/{candidate['count']}"
            )
            failures += 1
            continue
        typecode = {"f32": "f", "i32": "i"}[golden["dtype"]]
        left = read_values(args.golden / golden["file"], typecode)
        right = read_values(args.candidate / candidate["file"], typecode)
        if typecode == "i":
            mismatch = sum(a != b for a, b in zip(left, right))
            ok = mismatch == 0
            print(f"{'ok' if ok else 'FAIL'} {name}: mismatches={mismatch}")
        else:
            maximum = max((abs(a - b) for a, b in zip(left, right)), default=0.0)
            corr = correlation(left, right)
            is_waveform = name.endswith("waveform")
            ok = corr >= args.waveform_correlation if is_waveform else maximum <= args.max_abs
            print(
                f"{'ok' if ok else 'FAIL'} {name}: "
                f"max_abs={maximum:.8g} correlation={corr:.8g}"
            )
        failures += not ok
        compared += 1
    if compared == 0:
        raise SystemExit("no matching candidate tensors were found")
    print(f"compared {compared} tensors; failures={failures}")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
