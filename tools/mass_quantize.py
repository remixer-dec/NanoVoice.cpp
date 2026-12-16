#!/usr/bin/env python3
"""Convert a selected set of quantization variants.

This is a thin batch wrapper around tools/convert.py. It is intentionally
small: variant quality testing should live in separate scripts.
"""

import argparse
import shutil
import subprocess
import sys
from pathlib import Path

from convert import QUANT_MAP


def split_csv(value):
    return [item.strip() for item in value.split(",") if item.strip()]


def run(cmd, cwd):
    print("+ " + " ".join(str(x) for x in cmd), flush=True)
    subprocess.run(cmd, cwd=cwd, check=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description="Mass-convert selected quantization variants.")
    parser.add_argument("--acoustic", required=True, type=Path, help="Path to acoustic .pt checkpoint.")
    parser.add_argument("--vocoder", required=True, type=Path, help="Path to vocoder .pt checkpoint.")
    parser.add_argument("--out-dir", required=True, type=Path, help="Directory that will contain one subdir per variant.")
    parser.add_argument(
        "--variants",
        required=True,
        help="Comma-separated variants to convert, e.g. q8_0,q4_0,q4_k,q2_k. Use none for unquantized acoustic.",
    )
    parser.add_argument(
        "--vocoder-quantize",
        default=None,
        choices=sorted(QUANT_MAP.keys()),
        help="Override vocoder quantization for all variants. Defaults to each acoustic variant.",
    )
    parser.add_argument(
        "--vocoder-quantize-scope",
        default="all",
        choices=["all", "resblocks", "no_post", "pre_post"],
    )
    parser.add_argument("--acoustic-quantize-override", action="append", default=[], metavar="PATTERN=TYPE")
    parser.add_argument("--vocoder-quantize-override", action="append", default=[], metavar="PATTERN=TYPE")
    parser.add_argument("--fp16-biases", action="store_true", help="Pass --fp16-biases to tools/convert.py.")
    parser.add_argument("--quantize-final-layers", action="store_true", help="Pass --quantize-final-layers to tools/convert.py.")
    parser.add_argument("--clean", action="store_true", help="Delete each variant output directory before converting.")
    args = parser.parse_args(argv)

    tts_dir = Path(__file__).resolve().parents[1]
    convert_script = tts_dir / "tools" / "convert.py"
    args.out_dir.mkdir(parents=True, exist_ok=True)

    variants = split_csv(args.variants)
    invalid = [v for v in variants if v != "none" and v not in QUANT_MAP]
    if invalid:
        raise SystemExit(f"invalid variant(s): {', '.join(invalid)}")

    for variant in variants:
        variant_dir = args.out_dir / variant
        if args.clean:
            shutil.rmtree(variant_dir, ignore_errors=True)
        variant_dir.mkdir(parents=True, exist_ok=True)

        cmd = [
            sys.executable,
            str(convert_script),
            "--acoustic",
            str(args.acoustic),
            "--vocoder",
            str(args.vocoder),
            "--out_dir",
            str(variant_dir),
            "--vocoder-quantize-scope",
            args.vocoder_quantize_scope,
        ]
        if variant != "none":
            cmd += ["--quantize", variant]
        if args.vocoder_quantize:
            cmd += ["--vocoder-quantize", args.vocoder_quantize]
        if args.fp16_biases:
            cmd += ["--fp16-biases"]
        if args.quantize_final_layers:
            cmd += ["--quantize-final-layers"]
        for override in args.acoustic_quantize_override:
            cmd += ["--acoustic-quantize-override", override]
        for override in args.vocoder_quantize_override:
            cmd += ["--vocoder-quantize-override", override]

        run(cmd, tts_dir)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
