#!/usr/bin/env python3
"""Convert a sanoTTS harmonic-plus-noise voice package to a Sano runtime GGUF.

Two package kinds are read from their own meta.json:

- nano (runtime "snt_nano" with a dsp_decoder): front_q8.bin + nano_q8_meta.h
  (int8 duration/acoustic front under the Piperlite front names) and
  dsp_decoder.npz (float16 mel-to-controls network).
- tiny (runtime "tiny"): tiny_f16.bin, one float16 network that predicts
  durations and synth controls from the phoneme ids.

Both render through the same fixed synthesizer; its 80 phase constants are
stored as synth.theta. Every tensor is written as F32, which holds both
sources exactly; tools/quantize_sano.py derives the published files. Layer
sizes are metadata, as quantized tensors lose their shapes. Needs numpy and
gguf (host only).
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import re
import struct
import zipfile
from pathlib import Path

import numpy as np

from sano_common import normalize_language

ARCHITECTURE = "sanotts"
LAYOUT_VERSION = 1
# Tiny voices have no token limit of their own; this bounds one sentence's
# framed ids (BOS + phonemes + EOS) like the Piperlite duration max_tokens.
TINY_MAX_TOKENS = 512
PUNCTUATION = {
    "space_id": " ", "punc.apostrophe": "'", "punc.bang": "!", "punc.lparen": "(",
    "punc.rparen": ")", "punc.comma": ",", "punc.dash": "-", "punc.period": ".",
    "punc.colon": ":", "punc.semicolon": ";", "punc.question": "?", "punc.quote": '"',
}


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def phoneme_map(config: dict) -> dict[str, int]:
    raw = config.get("phoneme_id_map")
    if not isinstance(raw, dict) or not raw:
        raise ValueError("piper-phoneme-config.json has no phoneme_id_map")
    ids = {key: int(value[0]) for key, value in raw.items()}
    for symbol, expected in (("_", 0), ("^", 1), ("$", 2)):
        if ids.get(symbol) != expected:
            raise ValueError(f"framing symbol {symbol!r} must map to {expected}")
    if max(ids.values()) > 255:
        raise ValueError("phoneme ids must fit uint8")
    return ids


def clusters(config: dict, ids: dict[str, int]) -> list[int]:
    """Piper >= 1.5 vowel clusters as (first << 16) | (second << 8) | merged."""
    packed = []
    for cluster in config.get("vowel_clusters") or []:
        if len(cluster) != 2:
            raise ValueError(f"only two-phoneme vowel clusters are supported: {cluster!r}")
        first, second = (ids[part] for part in cluster)
        packed.append(first << 16 | second << 8 | ids["".join(cluster)])
    return packed


def read_npz(path: Path) -> dict[str, np.ndarray]:
    with zipfile.ZipFile(path) as archive:
        return {name[:-4]: np.load(io.BytesIO(archive.read(name)), allow_pickle=False)
                for name in archive.namelist()}


def parse_header(path: Path) -> dict[str, int]:
    pattern = re.compile(r"^#define\s+([A-Z0-9_]+)\s+(-?\d+)\s*$")
    values = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        match = pattern.match(line.strip())
        if match:
            values[match.group(1)] = int(match.group(2))
    return values


def nano_front(front: bytes, meta: dict[str, int]) -> dict[str, np.ndarray]:
    """Dequantized front layers (int8 row * row scale, exactly F32) under the
    Piperlite front names; [out, in * kernel] rows become [out, in, kernel]."""
    if meta.get("NANO_WEIGHT_FORMAT", 0) != 0:
        raise ValueError("only int8 nano fronts are supported")
    if meta.get("NANO_LOCAL_FEATURES", 0) != 1:
        raise ValueError("only nano voices with local features are supported")

    def q8(name: str, out_ch: int, in_ch: int, kernel: int = 1) -> tuple[np.ndarray, np.ndarray]:
        n16 = meta[f"NANO_{name}_N16"]
        rows = np.frombuffer(front, np.int8, out_ch * n16, meta[f"NOFF_{name}_W8"]).reshape(out_ch, n16)
        scale = np.frombuffer(front, np.float32, out_ch, meta[f"NOFF_{name}_SCALE"])
        bias = np.frombuffer(front, np.float32, out_ch, meta[f"NOFF_{name}_BIAS"])
        weight = rows[:, :in_ch * kernel].astype(np.float32) * scale[:, None]
        return weight.reshape(out_ch, in_ch, kernel), bias.copy()

    def f32(name: str, count: int) -> np.ndarray:
        return np.frombuffer(front, np.float32, count, meta[f"NOFF_{name}_F32"]).copy()

    tensors: dict[str, np.ndarray] = {}

    def layer(target: str, source: str, out_ch: int, in_ch: int, kernel: int = 1) -> None:
        tensors[target + ".weight"], tensors[target + ".bias"] = q8(source, out_ch, in_ch, kernel)

    def blocks(target: str, source: str, depth: int, hidden: int, kernel: int) -> None:
        for b in range(depth):
            layer(f"{target}.{b}.net.0", f"{source}{b}_C0", hidden, hidden, kernel)
            layer(f"{target}.{b}.net.2", f"{source}{b}_C1", hidden, hidden, kernel)
            tensors[f"{target}.{b}.scale"] = f32(f"{source}{b}_SCALE", 1)

    vocab = meta["NANO_VOCAB"]
    h, k = meta["NANO_DUR_HIDDEN"], meta["NANO_DUR_KERNEL"]
    tensors["duration.embedding.weight"] = f32("DUR_EMB", vocab * h).reshape(vocab, h)
    layer("duration.input_proj", "DUR_PROJ", h, h + 3)
    blocks("duration.blocks", "DUR_B", meta["NANO_DUR_DEPTH"], h, k)
    layer("duration.output", "DUR_OUT", 1, h)
    h, k = meta["NANO_AC_HIDDEN"], meta["NANO_AC_KERNEL"]
    tensors["acoustic.embedding.weight"] = f32("AC_EMB", vocab * h).reshape(vocab, h)
    layer("acoustic.token_input_proj", "AC_TPROJ", h, h + 2)
    blocks("acoustic.token_blocks", "AC_TB", meta["NANO_AC_TOKEN_DEPTH"], h, k)
    layer("acoustic.frame_input_proj", "AC_FPROJ", h, h + 3)
    blocks("acoustic.frame_blocks", "AC_FB", meta["NANO_AC_DEPTH"], h, k)
    layer("acoustic.output", "AC_OUT", meta["NANO_MELS"], h)
    return tensors


def block_tensors(prefix: str, values: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    names = {"dw_w": "dw.weight", "dw_b": "dw.bias", "n_w": "norm.weight", "n_b": "norm.bias",
             "p1_w": "fc1.weight", "p1_b": "fc1.bias", "p2_w": "fc2.weight", "p2_b": "fc2.bias",
             "gamma": "gamma"}
    out = {f"{prefix}.{names[key]}": value for key, value in values.items()}
    out[f"{prefix}.dw.weight"] = out[f"{prefix}.dw.weight"].reshape(out[f"{prefix}.dw.weight"].shape[0], -1)
    return out


def synth_metadata(harm_bands: int, noise_bands: int, noise_fft: int, minphase: bool, noclamp: bool,
                   seed: int) -> dict[str, int]:
    if (harm_bands, noise_bands) != (40, 24) or noise_fft not in (512, 1024):
        raise ValueError(f"unsupported synth geometry {harm_bands}/{noise_bands}/{noise_fft}")
    if minphase and not noclamp:
        # The clamped envelope needs a per-frame FFT; no shipped voice uses it.
        raise ValueError("minimum phase from the clamped envelope is not supported")
    return {"harm_bands": harm_bands, "noise_bands": noise_bands, "noise_fft": noise_fft,
            "minphase": int(minphase), "seed": seed}


def block_sizes(prefix: str, width: int, blocks: list[tuple[np.ndarray, np.ndarray]]) -> dict[str, int]:
    """Width, depthwise kernel and MLP hidden size, shared by all blocks."""
    sizes = {(dw.shape[-1], fc1.shape[0]) for dw, fc1 in blocks}
    if len(sizes) != 1:
        raise ValueError(f"{prefix} blocks differ in kernel or hidden size")
    (kernel, hidden), = sizes
    return {f"{prefix}.width": width, f"{prefix}.kernel": kernel, f"{prefix}.hidden": hidden}


def load_nano(root: Path, meta_json: dict) -> tuple[dict, dict, dict]:
    meta = parse_header(root / meta_json["offsets_header"])
    front = (root / meta_json["front"]).read_bytes()
    if len(front) != meta["NANO_FRONT_BYTES"]:
        raise ValueError("front blob size does not match its header")
    tensors = nano_front(front, meta)
    z = read_npz(root / meta_json["dsp_decoder"])
    pads = [int(v) for v in z["pads"]]
    count = (len(pads) - 2) // 2
    tensors["dsp.input.weight"] = z["inp_w"]
    tensors["dsp.input.bias"] = z["inp_b"]
    for b in range(count):
        tensors.update(block_tensors(f"dsp.blocks.{b}",
                                     {key: z[f"b{b}_{key}"] for key in
                                      ("dw_w", "dw_b", "n_w", "n_b", "p1_w", "p1_b", "p2_w", "p2_b", "gamma")}))
        if pads[2 + 2 * b] + pads[3 + 2 * b] + 1 != z[f"b{b}_dw_w"].shape[-1]:
            raise ValueError(f"block {b} padding does not match its kernel")
    if pads[0] + pads[1] + 1 != z["inp_w"].shape[-1]:
        raise ValueError("input padding does not match its kernel")
    tensors["dsp.norm.weight"], tensors["dsp.norm.bias"] = z["norm_w"], z["norm_b"]
    tensors["dsp.head.weight"], tensors["dsp.head.bias"] = z["head_w"], z["head_b"]
    tensors["synth.theta"] = z["theta"].astype(np.float32)
    bands = [int(v) for v in z["bands"]]
    ints = {
        "duration.vocab_size": meta["NANO_VOCAB"], "duration.hidden": meta["NANO_DUR_HIDDEN"],
        "duration.depth": meta["NANO_DUR_DEPTH"], "duration.kernel": meta["NANO_DUR_KERNEL"],
        "duration.max_tokens": meta["NANO_DUR_MAX_TOKENS"], "duration.max_duration": meta["NANO_DUR_MAX_DURATION"],
        "acoustic.vocab_size": meta["NANO_VOCAB"], "acoustic.hidden": meta["NANO_AC_HIDDEN"],
        "acoustic.token_depth": meta["NANO_AC_TOKEN_DEPTH"], "acoustic.depth": meta["NANO_AC_DEPTH"],
        "acoustic.kernel": meta["NANO_AC_KERNEL"], "acoustic.out_channels": meta["NANO_MELS"],
        "dsp.blocks": count, "dsp.input_left": pads[0], "dsp.input_right": pads[1],
    }
    for b in range(count):
        ints[f"dsp.block{b}_left"], ints[f"dsp.block{b}_right"] = pads[2 + 2 * b], pads[3 + 2 * b]
    ints.update(block_sizes("dsp", z["inp_w"].shape[0], [(z[f"b{b}_dw_w"], z[f"b{b}_p1_w"]) for b in range(count)]))
    ints["dsp.input_kernel"] = z["inp_w"].shape[-1]
    synth = synth_metadata(bands[0], bands[1], int(z["noise_fft"]), bool(int(z["minphase"])),
                           bool(int(z["mp_noclamp"])), 7)
    return tensors, ints, synth


def load_tiny(root: Path, meta_json: dict) -> tuple[dict, dict, dict]:
    data = (root / meta_json["model"]).read_bytes()
    if data[:4] != b"SNT1" or struct.unpack_from("<HH", data, 4) != (1, 64):
        raise ValueError("not a version 1 tiny voice blob")
    vocab, e, d, n_tok, n_frm, kern, mult, n_out = struct.unpack_from("<8H", data, 8)
    harm, noise, nfft, flags = struct.unpack_from("<4H", data, 24)
    (n_weights,) = struct.unpack_from("<I", data, 32)
    if n_out != 66 or harm + noise + 2 != n_out or len(data) != 64 + 320 + 2 * n_weights:
        raise ValueError("unexpected tiny blob layout")
    theta = np.frombuffer(data, "<f4", 80, 64).copy()
    flat = np.frombuffer(data, "<f2", n_weights, 384)
    pos = 0

    def take(*shape: int) -> np.ndarray:
        nonlocal pos
        count = int(np.prod(shape))
        value = flat[pos:pos + count].reshape(shape)
        pos += count
        return value

    def block() -> dict[str, np.ndarray]:
        dm = d * mult
        return dict(zip(("dw_w", "dw_b", "n_w", "n_b", "p1_w", "p1_b", "p2_w", "p2_b", "gamma"),
                        (take(d, kern), take(d), take(d), take(d), take(dm, d), take(dm), take(d, dm),
                         take(d), take(d))))

    tensors: dict[str, np.ndarray] = {
        "tiny.embedding.weight": take(vocab, e), "tiny.input_proj.weight": take(d, e),
        "tiny.input_proj.bias": take(d),
    }
    for b in range(n_tok):
        tensors.update(block_tensors(f"tiny.token_blocks.{b}", block()))
    tensors["tiny.duration.weight"], tensors["tiny.duration.bias"] = take(d), take(1)
    tensors["tiny.position.weight"], tensors["tiny.position.bias"] = take(d, 3), take(d)
    for b in range(n_frm):
        tensors.update(block_tensors(f"tiny.frame_blocks.{b}", block()))
    tensors["tiny.head.weight"], tensors["tiny.head.bias"] = take(n_out, d), take(n_out)
    if pos != n_weights:
        raise ValueError("tiny blob has unused weights")
    tensors["synth.theta"] = theta
    ints = {"duration.vocab_size": vocab, "duration.max_tokens": TINY_MAX_TOKENS,
            "tiny.token_blocks": n_tok, "tiny.frame_blocks": n_frm, "tiny.embedding": e,
            "tiny.width": d, "tiny.kernel": kern, "tiny.hidden": d * mult}
    synth = synth_metadata(harm, noise, nfft, bool(flags & 1), bool(flags & 2),
                           int(meta_json.get("synth", {}).get("seed", 7)))
    return tensors, ints, synth


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--package", type=Path, required=True, help="voice directory with meta.json")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--voice", help="voice name (default: meta.json key)")
    args = parser.parse_args(argv)
    import gguf

    meta_json = json.loads((args.package / "meta.json").read_text(encoding="utf-8"))
    if meta_json.get("runtime") == "tiny":
        graph, (tensors, ints, synth) = "tiny", load_tiny(args.package, meta_json)
    elif meta_json.get("runtime") == "snt_nano" and meta_json.get("dsp_decoder"):
        graph, (tensors, ints, synth) = "nano", load_nano(args.package, meta_json)
    else:
        raise ValueError("package is neither a tiny voice nor a nano voice with a DSP decoder")
    if int(meta_json.get("sample_rate", 0)) != 24000 or int(meta_json.get("hop", 0)) != 256:
        raise ValueError("expected 24 kHz audio with a 256-sample hop")
    phoneme_path = args.package / "piper-phoneme-config.json"
    phoneme_config = json.loads(phoneme_path.read_text(encoding="utf-8"))
    ids = phoneme_map(phoneme_config)
    single = {key: value for key, value in ids.items() if len(key) == 1}
    frontend_hash = hashlib.sha256(json.dumps(single, ensure_ascii=False, sort_keys=True,
                                              separators=(",", ":")).encode("utf-8")).hexdigest()

    writer = gguf.GGUFWriter(str(args.output), ARCHITECTURE)
    writer.add_string("sanotts.graph", graph)
    writer.add_uint32("sanotts.layout_version", LAYOUT_VERSION)
    writer.add_string("sanotts.voice", args.voice or meta_json["key"])
    writer.add_string("sanotts.language", normalize_language(str(meta_json["language"])))
    writer.add_string("sanotts.espeak_voice", (phoneme_config.get("espeak") or {}).get("voice", ""))
    writer.add_string("sanotts.frontend.map_hash", frontend_hash)
    writer.add_uint32("sanotts.sample_rate", 24000)
    writer.add_uint32("sanotts.hop_length", 256)
    writer.add_float32("sanotts.duration_length_scale", 1.0)
    for key, value in ints.items():
        writer.add_uint32(f"sanotts.{key}", value)
    for key, value in synth.items():
        writer.add_uint32(f"sanotts.synth.{key}", value)
    for key, symbol in PUNCTUATION.items():
        writer.add_uint32(f"sanotts.frontend.{key}", ids.get(symbol, 0xFFFFFFFF))
    packed = clusters(phoneme_config, ids)
    writer.add_uint32("sanotts.frontend.cluster_count", len(packed))
    for index, value in enumerate(packed):
        writer.add_uint32(f"sanotts.frontend.cluster{index}", value)
    for name in ("meta.json", "piper-phoneme-config.json"):
        writer.add_string(f"sanotts.source.{name.split('.')[0].replace('-', '_')}_sha256",
                          sha256(args.package / name))
    writer.add_uint64("sanotts.parameter_count",
                      sum(int(v.size) for k, v in tensors.items() if k != "synth.theta"))
    for name, value in tensors.items():
        writer.add_tensor(name, np.ascontiguousarray(value, dtype=np.float32))
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()
    print(f"wrote {args.output}: graph={graph} tensors={len(tensors)} bytes={args.output.stat().st_size}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
