"""Shared core of tools/quantize_chotu.py and tools/quantize_atom.py: derive a
lossy GGUF from a lossless F32 one. The model scripts only choose a type per
tensor.

Matrices are block-quantized along their input dimension (convolutions
[out, in, kernel] as [out, in * kernel]), zero-padded up to the block size
when that costs at most a third more storage, or more if the result is still
smaller than F16. The logical width is recorded as `<family>.pad.<name>`.

Q2_K needs 256-value rows. Narrower matrices are quantized as one flat run of
256-value blocks (`<family>.flat.<name>` = logical size). Runtimes dequantize
at load (ModelLoader::read_f32), so blocks crossing rows are harmless; GGML
matmul cannot use these.

With stats (input statistics from build/quant-calibrate), Q4_0/Q2_K matrices
are quantized with llama.cpp-style importance weights (the input variance per
column) and their bias absorbs the mean error, b += (W - Q) E[x]. refine then
searches codes and scales against the full input covariance
(tools/quant_refine.py).
"""
from __future__ import annotations

import hashlib
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

BLOCK = {"q8_0": 32, "q4_0": 32, "q2_k": 256}
BLOCK_BYTES = {"q8_0": 34, "q4_0": 18, "q2_k": 84}


def fits(width, kind):
    # Padding costs at most a third, or the result is still smaller than F16.
    padded = -(-width // BLOCK[kind]) * BLOCK[kind]
    return 3 * padded <= 4 * width or BLOCK_BYTES[kind] * padded // BLOCK[kind] < 2 * width


def bias_of(name):
    """encoder.weight -> encoder.bias, gru.weight_ih_l0 -> gru.bias_ih_l0."""
    head, found, tail = name.rpartition("weight")
    return head + "bias" + tail if found else None


def requantize(source, out, family, label, choose, keep_f32, stats_path=None, refine=False):
    """choose(name, matrix [rows, width]) -> "q8_0" | "q4_0" | "q2_k" | None for
    every tensor of two or more dimensions; tensors left unquantized are F16
    unless keep_f32(name, array). `label` is stored as <family>.quantization."""
    import gguf
    import numpy as np
    from convert_v2 import ggml_quantize, pad_last_dimension
    from quant_refine import dequantize, refine as refine_codes

    reader = gguf.GGUFReader(str(source))
    architecture = reader.fields["general.architecture"].contents()
    writer = gguf.GGUFWriter(str(out), architecture)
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
    writer.add_string(f"{family}.quantization", label)
    raw_types = {"q8_0": gguf.GGMLQuantizationType.Q8_0, "q4_0": gguf.GGMLQuantizationType.Q4_0,
                 "q2_k": gguf.GGMLQuantizationType.Q2_K}
    stats = read_stats(stats_path, np) if stats_path else {}
    if stats_path:
        writer.add_string(f"{family}.calibration_sha256", hashlib.sha256(Path(stats_path).read_bytes()).hexdigest())
    arrays = {}
    for tensor in reader.tensors:
        if tensor.tensor_type != gguf.GGMLQuantizationType.F32:
            raise SystemExit(f"{tensor.name}: source must be the F32 GGUF")
        arrays[tensor.name] = np.array(tensor.data, dtype=np.float32).reshape([int(d) for d in reversed(tensor.shape)])

    def quantize(name, array, quant):
        # Block layout plus each logical element's index in the block stream.
        rows, width = array.shape
        if quant == "q2_k" and width % 256:
            writer.add_uint32(f"{family}.flat.{name}", array.size)
            blocks = pad_last_dimension(array.reshape(1, -1), 256).reshape(-1, 256)
            positions = np.arange(array.size).reshape(rows, width)
        else:
            blocks = pad_last_dimension(array, BLOCK[quant])
            if blocks.shape[-1] != width:
                writer.add_uint32(f"{family}.pad.{name}", width)
            positions = np.arange(rows)[:, None] * blocks.shape[-1] + np.arange(width)
        bias = bias_of(name)
        if name not in stats or quant == "q8_0":
            return ggml_quantize(blocks, quant)
        count, total, products = stats[name]
        mean = total / count
        # Centered when the bias absorbs the mean error; damped as in GPTQ.
        cov = products / count - (np.outer(mean, mean) if bias in arrays else 0)
        cov += 0.01 * np.diag(cov).mean() * np.eye(width)
        importance = np.full(blocks.size, 1e-6 * np.diag(cov).mean(), np.float32)
        importance[positions] = np.diag(cov)
        data = ggml_quantize(blocks, quant, importance.reshape(blocks.shape))
        if refine:
            refined, before, after = refine_codes(quant, data.reshape(-1), array, cov, positions)
            data = refined.reshape(data.shape)
            print(f"  {name:32} weighted error {before:.3g} -> {after:.3g}")
        if bias in arrays:
            corrections[bias] = (array - dequantize(quant, data.reshape(-1), positions)) @ mean
        return data

    totals, corrections, encoded = {}, {}, {}
    for name, array in arrays.items():
        if array.ndim < 2:
            continue
        matrix = array.reshape(array.shape[0], -1)
        quant = choose(name, matrix)
        if quant:
            encoded[name] = quant, quantize(name, matrix, quant)
    for name, array in arrays.items():
        if name in encoded:
            quant, data = encoded[name]
            writer.add_tensor(name, data, raw_dtype=raw_types[quant])
            kind = quant.upper()
        else:
            array = (array + corrections.get(name, 0)).astype(np.float32)
            data = array if keep_f32(name, array) else array.astype(np.float16)
            writer.add_tensor(name, data)
            kind = "F32" if data.dtype == np.float32 else "F16"
        count, size = totals.get(kind, (0, 0))
        totals[kind] = (count + array.size, size + data.nbytes)
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()
    for kind, (count, size) in sorted(totals.items()):
        print(f"{kind:5} {count:8} values {size / 1e6:6.3f} MB")
    print(f"wrote {out} ({Path(out).stat().st_size / 1e6:.3f} MB)")


def read_stats(path, np):
    """build/quant-calibrate output: name -> (rows, sum x, sum x x^T)."""
    data, stats, offset = Path(path).read_bytes(), {}, 0
    while offset < len(data):
        end = data.index(b"\n", offset)
        name, width, count = data[offset:end].decode().split()
        width, offset = int(width), end + 1
        total = np.frombuffer(data, np.float64, width, offset)
        products = np.frombuffer(data, np.float64, width * width, offset + 8 * width).reshape(width, width)
        stats[name] = int(count), total, products
        offset += 8 * width * (width + 1)
    return stats
