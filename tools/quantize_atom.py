#!/usr/bin/env python3
"""Derive lossy Atom GGUFs from the lossless F32 GGUF (tools/convert_atom.py).

Q4_0 follows the other models' q4_0_E profile (published simply as q4_0):
the duration path stays F16 (phoneme and speaker embeddings, encoder, GRU
and duration predictor), because exp + round turns its small errors into
whole-frame changes. The decoder, pitch predictor and output heads are Q4_0.

Q2_K trades durations for size: the encoder convolution, decoder, pitch
predictor and heads (61% of the weights) go to Q2_K, the rest of the
duration path (Q2K_AS_Q4, --q4) to Q4_0.

Biases, norms and depthwise convolutions are F16; the f0 statistics, the
regulator width, harmonic phases, the synthesis FIR and scalars stay F32.
Block layout, calibration (--stats) and refinement (--refine) are shared with
Chotu: see tools/gguf_quantize.py.
"""
from __future__ import annotations

import argparse
from pathlib import Path

from gguf_quantize import fits, requantize

KEEP_F32 = ("regulator_sigma", "theta", "fir", "f0_mean", "f0_std")
DURATION = ("phoneme.", "speaker.", "speaker_projection.", "encoder_", "gru_projection.", "duration_predictor.")
# Kept Q4_0 in the Q2_K file. Measured against F32 (tools/test_parity.py
# --atom-quantize-probe, 11,280 durations; tools/tts_quality.py, 48 WAVs):
#   all Q2_K, 0.075 MB: 52% durations changed, MCD 1.62 dB, F0 RMSE 12.5 Hz
#   these Q4_0, 0.087 MB: 26%, 1.42 dB, 7.1 Hz
#   duration path Q4_0, 0.097 MB: 19%, 1.35 dB, 6.0 Hz
# No single matrix dominates the all-Q2_K damage.
Q2K_AS_Q4 = ("phoneme.", "encoder_ffn.", "encoder_gru.", "gru_projection.", "duration_predictor.")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--in", dest="source", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--type", choices=("q4_0", "q2_k"), required=True)
    parser.add_argument("--keep-f16", action="append", default=[], metavar="PREFIX",
                        help="store matching tensors as F16 instead of quantizing them")
    parser.add_argument("--q4", action="append", default=[], metavar="PREFIX",
                        help="with --type q2_k, keep matching matrices Q4_0")
    parser.add_argument("--stats", type=Path, help="input statistics from build/quant-calibrate")
    parser.add_argument("--refine", action="store_true", help="with --stats, refine Q4_0/Q2_K codes and scales")
    args = parser.parse_args()
    label = " ".join([args.type] + [f"--keep-f16 {p}" for p in args.keep_f16]
                     + [f"--q4 {p}" for p in args.q4]
                     + (["--stats", "--refine"][:1 + args.refine] if args.stats else []))

    def choose(name, matrix):
        width = matrix.shape[-1]
        if name.startswith(tuple(args.keep_f16)) or not fits(width, "q4_0"):
            return None
        if args.type == "q4_0":
            return None if name.startswith(DURATION) else "q4_0"
        return "q4_0" if name.startswith(Q2K_AS_Q4 + tuple(args.q4)) else "q2_k"

    def keep_f32(name, array):
        return name in KEEP_F32 or array.size == 1

    requantize(args.source, args.out, "atom", label, choose, keep_f32, args.stats, args.refine)


if __name__ == "__main__":
    main()
