#!/usr/bin/env python3
"""Compare Inflect-Nano Python golden tensors with C++ debug dumps."""

from __future__ import annotations

import argparse
from pathlib import Path



def cosine(a: np.ndarray, b: np.ndarray) -> float:
    import numpy as np
    denom = float(np.linalg.norm(a) * np.linalg.norm(b)) + 1e-12
    return float(np.dot(a.reshape(-1), b.reshape(-1)) / denom)


def compare_f32(name: str, golden: Path, candidate: Path) -> str:
    import numpy as np
    a = np.fromfile(golden, dtype="<f4")
    b = np.fromfile(candidate, dtype="<f4")
    if a.shape != b.shape:
        return f"{name}: shape mismatch {a.shape[0]} != {b.shape[0]}"
    diff = np.abs(a - b)
    max_i = int(np.argmax(diff))
    cos = cosine(a, b)
    lines = [
        f"{name}: count={a.size} max_abs={float(diff.max(initial=0.0)):.6g} "
        f"mean_abs={float(diff.mean() if diff.size else 0.0):.6g} cosine={cos:.9f}",
    ]
    lines.append(f"  max_diff at [{max_i}]: golden={float(a.flat[max_i]):.6g} candidate={float(b.flat[max_i]):.6g} diff={float(diff.flat[max_i]):.6g}")
    lines.append(f"  golden first: {a.flat[:5]}")
    lines.append(f"  candidate first: {b.flat[:5]}")
    return "\n".join(lines)


def compare_i32(name: str, golden: Path, candidate: Path) -> str:
    import numpy as np
    a = np.fromfile(golden, dtype="<i4")
    b = np.fromfile(candidate, dtype="<i4")
    if a.shape != b.shape:
        return f"{name}: shape mismatch {a.shape[0]} != {b.shape[0]}"
    mismatches = int(np.count_nonzero(a != b))
    first = ""
    if mismatches:
        idx = int(np.flatnonzero(a != b)[0])
        first = f" first_mismatch={idx} golden={int(a[idx])} candidate={int(b[idx])}"
    return f"{name}: count={a.size} mismatches={mismatches}{first}"


def legacy_main() -> None:
    parser = argparse.ArgumentParser(description="Compare Python and C++ tensor dumps.")
    parser.add_argument("--golden", type=Path, required=True)
    parser.add_argument("--candidate", type=Path, required=True)
    args = parser.parse_args()

    names = [
        "phone_ids.i32",
        "tone_ids.i32",
        "lang_ids.i32",
        "encoded.f32",
        "log_durations.f32",
        "energy.f32",
        "bright.f32",
        "pitch.f32",
        "regulated.f32",
        "mel.f32",
        "vocoder_conv_pre.f32",
        "vocoder_upsample_0.f32",
        "vocoder_resblock_0_0.f32",
        "vocoder_resblock_0_1.f32",
        "vocoder_resblock_0_2.f32",
        "vocoder_resblock_avg_0.f32",
        "vocoder_upsample_1.f32",
        "vocoder_resblock_1_0.f32",
        "vocoder_resblock_1_1.f32",
        "vocoder_resblock_1_2.f32",
        "vocoder_resblock_avg_1.f32",
        "vocoder_upsample_2.f32",
        "vocoder_resblock_2_0.f32",
        "vocoder_resblock_2_1.f32",
        "vocoder_resblock_2_2.f32",
        "vocoder_resblock_avg_2.f32",
        "vocoder_upsample_3.f32",
        "vocoder_resblock_3_0.f32",
        "vocoder_resblock_3_1.f32",
        "vocoder_resblock_3_2.f32",
        "vocoder_resblock_avg_3.f32",
        "vocoder_conv_post.f32",
        "vocoder_tanh.f32",
        "audio_raw.f32",
        "audio_normalized.f32",
    ]

    for filename in names:
        golden = args.golden / filename
        candidate = args.candidate / filename
        if not golden.exists() or not candidate.exists():
            print(f"{filename}: missing")
            continue
        name = filename.rsplit(".", 1)[0]
        if filename.endswith(".f32"):
            print(compare_f32(name, golden, candidate))
        else:
            print(compare_i32(name, golden, candidate))



# Atom comparisons deliberately use only the standard library, so the target
# workspace can verify host-generated goldens without installing PyTorch/NumPy.
def atom_read_values(path: Path, dtype: str, count: int | None = None):
    import array
    import sys
    codes = {"f32": "f", "f64": "d", "i32": "i"}
    values = array.array(codes[dtype])
    raw = path.read_bytes()
    if len(raw) % values.itemsize:
        raise ValueError(f"truncated {dtype} file: {path}")
    values.frombytes(raw)
    if sys.byteorder != "little":
        values.byteswap()
    if count is not None and len(values) != count:
        raise ValueError(f"{path}: count {len(values)} != expected {count}")
    return values


def atom_snr(reference, candidate) -> float:
    import math
    if len(reference) != len(candidate) or not reference:
        raise ValueError("SNR requires equal, nonempty arrays")
    if not all(math.isfinite(v) for a in (reference, candidate) for v in a):
        raise ValueError("non-finite SNR input")
    power = math.fsum(float(v) ** 2 for v in reference)
    error = math.fsum((float(a) - float(b)) ** 2 for a, b in zip(reference, candidate))
    return math.inf if error == 0 else (10 * math.log10(power / error) if power else -math.inf)


def atom_compare_weights(manifest_path: Path, candidate: Path) -> list[dict]:
    import hashlib
    import json
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    expected = manifest["tensors"]
    results = []
    for name, info in expected.items():
        path = candidate / "weights" / (name + ".f32")
        try:
            atom_read_values(path, "f32", info["count"])
            ok = hashlib.sha256(path.read_bytes()).hexdigest() == info["sha256"]
            results.append(dict(name="weights/" + name, ok=ok, hash_match=ok))
        except (OSError, ValueError) as error:
            results.append(dict(name="weights/" + name, ok=False, error=str(error)))
    actual = len(list((candidate / "weights").glob("*.f32")))
    results.append(dict(name="weight_tensor_count", ok=actual == len(expected),
                        count=actual, expected=len(expected)))
    return results


def atom_compare_case(golden: Path, candidate: Path, stage="all", max_abs=1e-4,
                      min_snr=60.0) -> list[dict]:
    import hashlib
    import json
    import math
    manifest = json.loads((golden / "manifest.json").read_text(encoding="utf-8"))
    if manifest.get("schema") != "atom-golden-v1":
        raise ValueError("not an Atom golden manifest")
    network = ("tokens", "encoded", "durations", "log_duration", "token_pitch",
               "f0_norm", "voiced_logits", "harmonic_log", "noise_log",
               "frame_lengths", "speaker_ids")
    dsp = ("noise", "harmonic", "noise_wave", "audio")
    names = network if stage == "network" else dsp if stage == "dsp" else network + dsp
    results = []
    for name in names:
        info = manifest["tensors"][name]
        try:
            source = golden / info["file"]
            if hashlib.sha256(source.read_bytes()).hexdigest() != info["sha256"]:
                raise ValueError(f"golden hash mismatch: {source}")
            dtype = info["dtype"]
            path = candidate / (name + "." + dtype)
            a = atom_read_values(source, info["dtype"], info["count"])
            b = atom_read_values(path, dtype, info["count"])
            if not a or not all(math.isfinite(v) for values in (a, b) for v in values):
                raise ValueError("empty/non-finite tensor")
            if dtype == "i32" or name == "noise":
                mismatches = sum(x != y for x, y in zip(a, b))
                results.append(dict(name=name, ok=mismatches == 0, mismatches=mismatches))
            else:
                maximum = max(abs(x - y) for x, y in zip(a, b))
                if name in ("harmonic", "noise_wave", "audio"):
                    snr = atom_snr(a, b)
                    results.append(dict(name=name, ok=snr >= min_snr, max_abs=maximum,
                                        snr_db=snr if math.isfinite(snr) else None, identical=snr == math.inf))
                else:
                    results.append(dict(name=name, ok=maximum <= max_abs, max_abs=maximum))
        except (OSError, ValueError) as error:
            results.append(dict(name=name, ok=False, error=str(error)))
    return results


def main() -> int:
    import json
    import sys
    if "atom" not in sys.argv or "--model-family" not in sys.argv:
        legacy_main()
        return 0
    parser = argparse.ArgumentParser(description="Atom tensor hashes, network gates and DSP SNR.")
    parser.add_argument("--model-family", choices=("atom",), required=True)
    parser.add_argument("--golden", type=Path)
    parser.add_argument("--candidate", type=Path, required=True)
    parser.add_argument("--stage", choices=("network", "dsp", "all", "weights"), default="all")
    parser.add_argument("--weights-manifest", type=Path)
    parser.add_argument("--max-abs", type=float, default=1e-4)
    parser.add_argument("--min-snr", type=float, default=60.0)
    parser.add_argument("--json", type=Path)
    args = parser.parse_args()
    if args.stage == "weights":
        if args.weights_manifest is None:
            parser.error("--stage weights requires --weights-manifest")
        results = atom_compare_weights(args.weights_manifest, args.candidate)
    else:
        if args.golden is None:
            parser.error("--golden is required")
        results = atom_compare_case(args.golden, args.candidate, args.stage, args.max_abs, args.min_snr)
    for item in results:
        print(("ok " if item["ok"] else "FAIL ") + json.dumps(item))
    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps(results, indent=2, allow_nan=False) + "\n")
    return 0 if results and all(item["ok"] for item in results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
