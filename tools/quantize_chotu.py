#!/usr/bin/env python3
"""Derive lossy Chotu GGUFs from the lossless F32 GGUF (tools/convert_chotu.py).

Q8_0 and Q4_0 follow the other models' q4_0_E profile (published simply as
q4_0). The duration path stays F16: the phoneme embedding, the encoder and
the duration head. exp + round turns their small errors into whole-frame
changes. A Q4 encoder changed 29 of 196 golden phoneme durations, against 2
with the encoder in F16.

Q2_K trades durations for size. The encoder goes to Q4_0, and every matrix
that Q4_0 quantizes goes to Q2_K except the most sensitive ones (Q2K_AS_Q4,
--q4), which stay Q4_0.

Block layout, padding, calibration (--stats) and refinement (--refine) are
shared with Atom: see tools/gguf_quantize.py.

Everything else is biased towards F16 rather than F32. RoPE frequencies, the
synthesis window, voices and scalars stay F32. With --fp16-biases, biases are
F16 too.
"""
from __future__ import annotations

import argparse
from pathlib import Path

from gguf_quantize import fits, requantize

KEEP_F32 = ("enc.rope_freq", "dec.rope_freq", "voc.window", "voices")
DURATION = ("emb", "dur.")  # always F16
ENCODER = ("enc.",)  # F16 for Q8_0/Q4_0, Q4_0 for Q2_K
# Most Q2_K-sensitive matrices, kept Q4_0 in the Q2_K file. Measured one group
# at a time (median predictor-feature SNR vs F32, everything else Q2_K):
# dec.in +2.4 dB, head +1.8 dB, voc.head2 +1.1 dB (vocoder head), voc.head0
# +0.5 dB, for 31 KB together. No other group gained over 0.7 dB.
Q2K_AS_Q4 = ("dec.in.", "head.", "voc.head0.", "voc.head2.")
# Row tables that are not ".weight" but are applied like matrices.
TABLES = ("emb", "voc.phi", "voc.bap", "voc.noise_re", "voc.noise_im", "voc.creak_re", "voc.creak_im")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--in", dest="source", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--type", choices=("q8_0", "q4_0", "q2_k"), required=True)
    parser.add_argument("--fp16-biases", action="store_true", help="store biases as F16 instead of F32")
    parser.add_argument("--keep-f16", action="append", default=[], metavar="PREFIX",
                        help="store matching tensors as F16 instead of quantizing them")
    parser.add_argument("--quantize", action="append", default=[], metavar="PREFIX",
                        help="quantize matching matrices even on the duration path")
    parser.add_argument("--q4", action="append", default=[], metavar="PREFIX",
                        help="with --type q2_k, keep matching matrices Q4_0")
    parser.add_argument("--stats", type=Path, help="input statistics from build/quant-calibrate")
    parser.add_argument("--refine", action="store_true", help="with --stats, refine Q4_0/Q2_K codes and scales")
    args = parser.parse_args()
    label = " ".join([args.type] + (["--fp16-biases"] if args.fp16_biases else [])
                     + [f"--keep-f16 {p}" for p in args.keep_f16]
                     + [f"--quantize {p}" for p in args.quantize]
                     + [f"--q4 {p}" for p in args.q4]
                     + (["--stats", "--refine"][:1 + args.refine] if args.stats else []))

    def choose(name, matrix):
        if matrix.ndim != 2 or not (name.endswith(".weight") or name in TABLES):
            return None
        width = matrix.shape[-1]
        forced = name.startswith(tuple(args.quantize))
        if not forced and name.startswith(DURATION + tuple(args.keep_f16)):
            return None
        if args.type != "q2_k":
            if not forced and name.startswith(ENCODER):
                return None
            return args.type if fits(width, args.type) else None
        if name.startswith(ENCODER + Q2K_AS_Q4 + tuple(args.q4)):
            return "q4_0" if fits(width, "q4_0") else None
        return "q2_k" if fits(width, "q4_0") else None  # Q2_K wherever Q4_0 would be used

    def keep_f32(name, array):
        return name in KEEP_F32 or array.size == 1 or (
            array.ndim == 1 and not (args.fp16_biases and name.endswith(".bias")))

    requantize(args.source, args.out, "chotu", label, choose, keep_f32, args.stats, args.refine)


if __name__ == "__main__":
    main()
