#!/usr/bin/env python3
"""Host-only, lossless F32 conversion of the pinned Chotu-TTS v0.3 ONNX export.

The ONNX graph is weight-tied (4 encoder and 4 decoder loops share weights) and
some trained values only exist as anonymous initializers or inline constants.
This maps them to stable names. Every linear weight is stored [out, in]
(PyTorch layout, GGML ne0 = in), so rows are contiguous dot products and
GGML block quantization runs along the input dimension.
"""
from __future__ import annotations

import argparse
import hashlib
from pathlib import Path

ONNX_SHA256 = "6b58e02fed437fca06aa0d98881608af10d6367e9b412aac77c6e65ff6009f4f"
REVISION = "1af3810a58e16ab40b0585a3601f8b1fe97d27fd"
VOICES = ("af_heart", "af_bella", "af_nicole", "am_adam",
          "am_fenrir", "am_michael", "bf_emma", "bm_lewis")

# Initializers named by the exporter only through their consumer.
ANONYMOUS = {
    "enc.qkv.weight": "onnx::MatMul_3409", "enc.out.weight": "onnx::MatMul_3448",
    "enc.up.weight": "onnx::MatMul_3449", "enc.down.weight": "onnx::MatMul_3458",
    "dur.0.weight": "onnx::MatMul_3620", "dur.2.weight": "onnx::MatMul_3621",
    "dec.in.weight": "onnx::MatMul_3632", "dec.qkv.weight": "onnx::MatMul_3635",
    "dec.out.weight": "onnx::MatMul_3674", "dec.up.weight": "onnx::MatMul_3675",
    "dec.down.weight": "onnx::MatMul_3684", "head.weight": "onnx::MatMul_3846",
    "voc.stem.weight": "onnx::MatMul_3916", "voc.tilt.weight": "onnx::MatMul_3968",
    "voc.head0.weight": "onnx::MatMul_3969", "voc.creak.weight": "onnx::MatMul_3995",
    "voc.head2.weight": "onnx::MatMul_3996", "voc.window": "onnx::Mul_3979",
    "enc.rope_freq": "/Constant_23_output_0", "dec.rope_freq": "/Constant_307_output_0",
}
for i, n in enumerate((3929, 3941, 3953, 3965)):
    ANONYMOUS[f"voc.blocks.{i}.pw1.weight"] = f"onnx::MatMul_{n}"
    ANONYMOUS[f"voc.blocks.{i}.pw2.weight"] = f"onnx::MatMul_{n + 2}"
NAMED = {
    "emb": "pred.emb.weight", "enc.norm1.weight": "pred.encoder.norm1.weight",
    "enc.norm1.bias": "pred.encoder.norm1.bias", "enc.norm2.weight": "pred.encoder.norm2.weight",
    "enc.norm2.bias": "pred.encoder.norm2.bias", "enc.qkv.bias": "pred.encoder.qkv.bias",
    "enc.out.bias": "pred.encoder.out_proj.bias", "enc.up.bias": "pred.encoder.ffn.w_gate_up.bias",
    "enc.down.bias": "pred.encoder.ffn.w_down.bias", "dur.0.bias": "pred.dur_head.0.bias",
    "dec.film0.bias": "pred.dec_film.0.bias", "dec.film2.bias": "pred.dec_film.2.bias",
    "dec.spk.bias": "pred.dec_spk_proj.bias", "dec.in.bias": "pred.dec_in.bias",
    "dec.norm1.weight": "pred.decoder.norm1.weight", "dec.norm1.bias": "pred.decoder.norm1.bias",
    "dec.norm2.weight": "pred.decoder.norm2.weight", "dec.norm2.bias": "pred.decoder.norm2.bias",
    "dec.qkv.bias": "pred.decoder.qkv.bias", "dec.out.bias": "pred.decoder.out_proj.bias",
    "dec.up.bias": "pred.decoder.ffn.w_gate_up.bias", "dec.down.bias": "pred.decoder.ffn.w_down.bias",
    "head.bias": "pred.out_head.bias", "mcep_mean": "pred.mcep_mean", "mcep_std": "pred.mcep_std",
    "voc.film0.bias": "voc.voc_film.0.bias", "voc.film2.bias": "voc.voc_film.2.bias",
    "voc.stem.bias": "voc.stem.0.bias", "voc.stem_norm.weight": "voc.stem.1.weight",
    "voc.stem_norm.bias": "voc.stem.1.bias", "voc.out_norm.weight": "voc.out_norm.weight",
    "voc.out_norm.bias": "voc.out_norm.bias", "voc.head0.bias": "voc.head0.bias",
    "voc.head2.bias": "voc.head2.bias", "voc.bap": "voc.bap_mat", "voc.phi": "voc.phi_fused",
    "voc.noise_re": "voc.noise_re", "voc.noise_im": "voc.noise_im",
    "voc.creak_re": "voc.creak_re", "voc.creak_im": "voc.creak_im",
}
for i in range(4):
    for part in ("dwconv.weight", "dwconv.bias", "norm.weight", "norm.bias", "pw1.bias", "pw2.bias"):
        NAMED[f"voc.blocks.{i}.{part}"] = f"voc.blocks.{i}.{part}"
GEMM = {"dec.film0.weight": "pred.dec_film.0.weight", "dec.film2.weight": "pred.dec_film.2.weight",
        "dec.spk.weight": "pred.dec_spk_proj.weight", "voc.film0.weight": "voc.voc_film.0.weight",
        "voc.film2.weight": "voc.voc_film.2.weight"}
# Per-loop additive embeddings and attention sink keys/values, in loop order.
LOOP_EMB = {"enc.loop_emb": (3408, 3473, 3522, 3571), "dec.loop_emb": (3634, 3699, 3748, 3797)}
SINKS = {"enc.sink": (3434, 3487, 3536, 3585), "dec.sink": (3660, 3713, 3762, 3811)}
# Trained scalar biases that the exporter folded into inline constants.
SCALARS = {"dur.2.bias": "/dur_head/dur_head.2/Add", "voc.creak.bias": "/creak_head/Add",
           "voc.tilt.bias": "/tilt_head/Add"}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, required=True,
                        help="snapshot of KingNish/Chotu-TTS-v0.3 (fp32 ONNX and voices/)")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    import gguf
    import numpy as np
    import onnx
    from onnx import numpy_helper

    path = args.repo / "chotu_tts_v0_3_fp32.onnx"
    if hashlib.sha256(path.read_bytes()).hexdigest() != ONNX_SHA256:
        raise SystemExit("unexpected Chotu ONNX checksum")
    graph = onnx.load(str(path)).graph
    init = {t.name: numpy_helper.to_array(t) for t in graph.initializer}
    nodes = {n.name: n for n in graph.node}

    def scalar(node_name):
        values = [init[i] for i in nodes[node_name].input if i in init and init[i].size == 1]
        assert len(values) == 1, node_name
        return values[0].reshape(1)

    # ONNX MatMul weights are [in, out]; Gemm (transB) weights are already [out, in].
    out = {k: init[v].T if k.endswith("weight") else init[v] for k, v in ANONYMOUS.items()}
    out.update({k: init[v] for k, v in NAMED.items()})
    out.update({k: init[v] for k, v in GEMM.items()})
    out["voc.bap"], out["voc.phi"] = out["voc.bap"].T, out["voc.phi"].T
    for k, ids in LOOP_EMB.items():
        out[k] = np.stack([init[f"onnx::Add_{i}"].reshape(-1) for i in ids])
    for k, ids in SINKS.items():  # [loop * k/v, head, sink, head_dim]; GGUF allows 4 dims
        out[k] = np.stack([init[f"onnx::Expand_{i + j}"][0] for i in ids for j in (0, 4)])
    out.update({k: scalar(v) for k, v in SCALARS.items()})
    out["voices"] = np.stack([np.fromfile(args.repo / "voices" / f"{v}.bin", dtype="<f4")
                              for v in VOICES])
    out = {k: np.ascontiguousarray(v, dtype="<f4") for k, v in out.items()}
    for k in [k for k in out if "norm" in k]:
        out[k] = out[k].reshape(-1)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    writer = gguf.GGUFWriter(str(args.out), "chotu-tts-v0.3")
    writer.add_uint32("chotu.layout_version", 1)
    writer.add_string("chotu.onnx_sha256", ONNX_SHA256)
    writer.add_string("chotu.revision", REVISION)
    writer.add_array("chotu.voices", list(VOICES))
    total = 0
    for name in sorted(out):
        writer.add_tensor(name, out[name])
        total += out[name].size
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()
    print(f"wrote {args.out}: {len(out)} tensors, {total} values")


if __name__ == "__main__":
    main()
