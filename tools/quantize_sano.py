#!/usr/bin/env python3
"""Derive lossy Sano GGUFs from the lossless F32 GGUF (nano and tiny:
tools/convert_sano_dsp.py; Piperlite: tools/convert_sano.py --quantize f32).

Q8_0 follows Atom and Chotu: the duration path stays F16, because exp + round
turns its small errors into whole-frame changes (the nano duration front; the
tiny embedding, input projection, token blocks and duration head), and 1-D
tensors (biases, norms, gates, synth.theta) stay F32. The acoustic front, the
nano mel-to-controls network and the tiny frame path are Q8_0.

Q4_0 trades that margin for size: 1-D tensors are F16 and the duration path is
Q4_0 too, except the token blocks and the heads (Q8_0, see Q4_AS_Q8). Q2_K
goes further: the nano mel-to-controls network and the tiny frame blocks are
Q2_K, the duration path and the heads Q4_0, and rows narrower than 16 values
stay F16 (nano depthwise kernels: flat Q4_0). The nano acoustic blocks are
Q2_K stored flat, which the runtime rebuilds as Q4_0 rows for GGML at load, so
they save file size, not memory; the rest of the front is Q4_0, embeddings
included. Piperlite runs on GGML throughout, so its Q2_K
rows are padded to 256 values: Q2_K for the acoustic blocks and where that is
still a quarter smaller than Q4_0, the rest Q4_0 (the duration path and the
acoustic output always). --q8, --q4 and --q2 override the type by prefix.
Both are meant to be built with --stats and --refine; uncalibrated Q4_0 had
twice the pitch error.

Block layout, calibration (--stats) and refinement (--refine) are shared with
Atom and Chotu: see tools/gguf_quantize.py.
"""
from __future__ import annotations

import argparse
from pathlib import Path

from gguf_quantize import fits, requantize, row_bytes

DURATION = ("duration.", "tiny.embedding.", "tiny.input_proj.", "tiny.token_blocks.", "tiny.duration.")
FRONT = ("duration.", "acoustic.")  # GGML graphs: whole rows, embeddings gathered
# Kept Q8_0 in the Q4_0 file. Measured on the en-hfc-26k golden sentence
# (calibrated, refined): all Q4_0 changed durations by up to a frame and gave
# 65 cents RMS pitch error (max 251, a squeak); with the tiny token blocks Q8_0
# durations are exact and pitch is 26 cents RMS (max 73), for 7.7 KB. On the
# es-davefx-nano golden sentences the nano token blocks and both heads (mel,
# synth controls) Q8_0 took end-to-end pitch from 49/40 to 28/25 cents RMS
# (max 147/150 to 71/67), for 13.5 KB.
Q4_AS_Q8 = ("tiny.token_blocks.", "acoustic.token_blocks.", "acoustic.output.", "dsp.head.")
# Kept Q4_0 in the Q2_K file. The duration path, as for Atom: Q2_K token
# blocks shifted en-hfc-26k durations by up to 5 frames. The heads, whose row 0
# is log pitch: with them Q2_K, pitch error was 179 cents RMS against 113
# (en-hfc-26k), 171/157 against 56/70 end to end (es-davefx-nano).
Q2K_AS_Q4 = DURATION + ("tiny.head.", "dsp.head.", "acoustic.output.")
TRANSPOSED = ("decoder.up0.", "decoder.up1.", "decoder.up2.")  # Piperlite ConvTranspose1d
# Q2_K, so that most of the file's bytes are Q2_K: Piperlite pads them to only
# 7% under Q4_0. On ru-irina-nano (5 held-out sentences against F32) these,
# the front embeddings and depthwise kernels took the Q2_K file from 83 to
# 61 KB, mel distance 4.3 -> 6.2 dB, pitch 65 -> 83 cents RMS, and sounded
# better than the 79 KB file they replaced (7.4 dB, 275 cents).
ACOUSTIC_BLOCKS = ("acoustic.frame_blocks.", "acoustic.token_blocks.")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--in", dest="source", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--type", choices=("q8_0", "q4_0", "q2_k"), required=True)
    parser.add_argument("--keep-f16", action="append", default=[], metavar="PREFIX",
                        help="store matching tensors as F16 instead of quantizing them")
    parser.add_argument("--q8", action="append", default=[], metavar="PREFIX",
                        help="keep matching matrices Q8_0")
    parser.add_argument("--q4", action="append", default=[], metavar="PREFIX",
                        help="keep matching matrices Q4_0")
    parser.add_argument("--q2", action="append", default=[], metavar="PREFIX",
                        help="with --type q2_k, make matching matrices Q2_K")
    parser.add_argument("--stats", type=Path, help="input statistics from build/quant-calibrate")
    parser.add_argument("--refine", action="store_true", help="with --stats, refine Q4_0/Q2_K codes and scales")
    args = parser.parse_args()
    label = " ".join([args.type] + [f"--keep-f16 {p}" for p in args.keep_f16]
                     + [f"--q8 {p}" for p in args.q8] + [f"--q4 {p}" for p in args.q4]
                     + [f"--q2 {p}" for p in args.q2]
                     + (["--stats", "--refine"][:1 + args.refine] if args.stats else []))

    import gguf
    graph = gguf.GGUFReader(str(args.source)).fields["sanotts.graph"].contents()

    def on_ggml(name):
        return graph == "piperlite" or name.startswith(FRONT)

    def choose(name, matrix):
        width = matrix.shape[-1]
        front = name.startswith(FRONT)
        # Rows too narrow to pad run flat where nothing reads them on GGML.
        q4 = "q4_0" if fits(width, "q4_0") or not on_ggml(name) else None
        if name.startswith(tuple(args.keep_f16)):
            return None
        if name.startswith(tuple(args.q8) + (Q4_AS_Q8 if args.type == "q4_0" else ())):
            return "q8_0" if fits(matrix.shape[-1], "q8_0") else None
        if name.startswith(tuple(args.q4)):
            return q4
        if args.type == "q2_k" and name.startswith(tuple(args.q2)):
            return "q2_k"
        if args.type == "q2_k" and graph == "nano":
            if name.startswith(ACOUSTIC_BLOCKS):
                return "q2_k"
            if (front and "embedding" in name) or ".dw." in name:
                return q4
        if front and "embedding" in name:
            return None
        if graph == "piperlite":
            q2 = args.type == "q2_k" and (name.startswith(ACOUSTIC_BLOCKS)
                                          or 4 * row_bytes(width, "q2_k") <= 3 * row_bytes(width, "q4_0"))
        else:
            # Q2_K sets a scale per 16 values; narrower rows (depthwise kernels,
            # position features, tiny embeddings) cost far more than they save.
            q2 = args.type == "q2_k" and not front and width >= 16
        if args.type == "q2_k" and name.startswith(Q2K_AS_Q4):
            return "q4_0" if fits(matrix.shape[-1], "q4_0") else None
        if q2:
            return "q2_k"  # flat 256-value runs across rows
        if not name.endswith(".weight") or "embedding" in name or ".dw." in name:
            return None
        if args.type == "q8_0" and name.startswith(DURATION):
            return None
        quant = "q8_0" if args.type == "q8_0" else "q4_0"
        return quant if fits(matrix.shape[-1], quant) else None

    def keep_f32(name, array):
        return args.type == "q8_0" and array.ndim == 1

    def layout(name, array):
        # ConvTranspose1d [in, out, K] rows are tap-major: [out, K * in].
        if name.startswith(TRANSPOSED) and name.endswith(".weight"):
            return array.transpose(1, 2, 0).reshape(array.shape[1], -1)
        return None

    # Measured on amy Q2_K (5 held-out sentences): the bias correction raised
    # the Piperlite mel distance from 6.8 to 7.6 dB, importance weights alone
    # lowered it from 6.9 to 6.8.
    piperlite = graph == "piperlite"
    requantize(args.source, args.out, "sanotts", label, choose, keep_f32, args.stats, args.refine,
               layout, whole_rows=piperlite, correct_bias=not piperlite)


if __name__ == "__main__":
    main()
