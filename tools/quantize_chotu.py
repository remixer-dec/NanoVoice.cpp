#!/usr/bin/env python3
"""Derive lossy Chotu GGUFs from the lossless F32 GGUF (tools/convert_chotu.py).

Q8_0 and Q4_0 follow the other models' q4_0_E profile (published simply as
q4_0). The duration path stays F16: the phoneme embedding, the encoder and
the duration head. exp + round turns their small errors into whole-frame
changes. A Q4 encoder changed 29 of 196 golden phoneme durations, against 2
with the encoder in F16.

Matrices are block-quantized along their input dimension, zero-padded up to
the block size when that costs at most a third more storage, or more if the
result is still smaller than F16 (the 16-wide FiLM layers: no measurable
change at Q4_0). The logical width is recorded as `chotu.pad.<name>`.

Q2_K trades durations for size. The encoder goes to Q4_0, and every matrix
that Q4_0 quantizes goes to Q2_K except the most sensitive ones (Q2K_AS_Q4,
--q4), which stay Q4_0. Q2_K needs 256-value rows, but this model's rows are
96-440 wide. Narrower matrices are therefore quantized as one flat run of
256-value blocks (`chotu.flat.<name>` = logical size). The runtime dequantizes
at load, so blocks crossing rows are harmless; GGML matmul cannot use these.

Everything else is biased towards F16 rather than F32. RoPE frequencies, the
synthesis window, voices and scalars stay F32. With --fp16-biases, biases are
F16 too.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

BLOCK = {"q8_0": 32, "q4_0": 32, "q2_k": 256}
BLOCK_BYTES = {"q8_0": 34, "q4_0": 18, "q2_k": 84}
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
    parser.add_argument("--type", choices=sorted(BLOCK), required=True)
    parser.add_argument("--fp16-biases", action="store_true", help="store biases as F16 instead of F32")
    parser.add_argument("--keep-f16", action="append", default=[], metavar="PREFIX",
                        help="store matching tensors as F16 instead of quantizing them")
    parser.add_argument("--quantize", action="append", default=[], metavar="PREFIX",
                        help="quantize matching matrices even on the duration path")
    parser.add_argument("--q4", action="append", default=[], metavar="PREFIX",
                        help="with --type q2_k, keep matching matrices Q4_0")
    args = parser.parse_args()
    import gguf
    import numpy as np
    from convert_v2 import ggml_quantize, pad_last_dimension

    reader = gguf.GGUFReader(str(args.source))
    writer = gguf.GGUFWriter(str(args.out), "chotu-tts-v0.3")
    for field in reader.fields.values():
        if field.name.startswith(("GGUF.", "general.architecture")):
            continue
        value = field.contents()
        if isinstance(value, list):
            writer.add_array(field.name, value)
        elif isinstance(value, str):
            writer.add_string(field.name, value)
        else:
            writer.add_uint32(field.name, int(value))
    writer.add_string("chotu.quantization", " ".join([args.type] + (["--fp16-biases"] if args.fp16_biases else [])
                                                     + [f"--keep-f16 {p}" for p in args.keep_f16]
                                                     + [f"--quantize {p}" for p in args.quantize]
                                                     + [f"--q4 {p}" for p in args.q4]))
    totals = {}
    raw_types = {"q8_0": gguf.GGMLQuantizationType.Q8_0, "q4_0": gguf.GGMLQuantizationType.Q4_0,
                 "q2_k": gguf.GGMLQuantizationType.Q2_K}

    def padded_width(width, kind):
        return -(-width // BLOCK[kind]) * BLOCK[kind]

    def fits(width, kind):
        # Padding costs at most a third, or the result is still smaller than F16.
        return (3 * padded_width(width, kind) <= 4 * width or
                BLOCK_BYTES[kind] * padded_width(width, kind) // BLOCK[kind] < 2 * width)

    def choose(name, width):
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
    for tensor in reader.tensors:
        name = tensor.name
        if tensor.tensor_type != gguf.GGMLQuantizationType.F32:
            raise SystemExit(f"{name}: source must be the F32 GGUF")
        array = np.array(tensor.data, dtype=np.float32).reshape([int(d) for d in reversed(tensor.shape)])
        matrix = array.ndim == 2 and (name.endswith(".weight") or name in TABLES)
        quant = choose(name, array.shape[-1]) if matrix else None
        if quant == "q2_k" and array.shape[-1] % 256:
            writer.add_uint32("chotu.flat." + name, array.size)
            data = ggml_quantize(pad_last_dimension(array.reshape(1, -1), 256).reshape(-1, 256), quant)
            writer.add_tensor(name, data, raw_dtype=raw_types[quant])
            kind = "Q2_K"
        elif quant:
            padded = pad_last_dimension(array, BLOCK[quant])
            if padded.shape[-1] != array.shape[-1]:
                writer.add_uint32("chotu.pad." + name, array.shape[-1])
            data = ggml_quantize(padded, quant)
            writer.add_tensor(name, data, raw_dtype=raw_types[quant])
            kind = quant.upper()
        elif name in KEEP_F32 or array.size == 1 or (array.ndim == 1 and not
                                                     (args.fp16_biases and name.endswith(".bias"))):
            data = array
            writer.add_tensor(name, data)
            kind = "F32"
        else:
            data = array.astype(np.float16)
            writer.add_tensor(name, data)
            kind = "F16"
        count, size = totals.get(kind, (0, 0))
        totals[kind] = (count + array.size, size + data.nbytes)
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()
    for kind, (count, size) in sorted(totals.items()):
        print(f"{kind:5} {count:8} values {size / 1e6:6.3f} MB")
    print(f"wrote {args.out} ({args.out.stat().st_size / 1e6:.3f} MB)")


if __name__ == "__main__":
    main()
