#!/usr/bin/env python3
"""Host-only Chotu golden corpus from the pinned fp32 ONNX export.

Phonemes are given directly so the C++ comparison needs no G2P. Each case runs
the reference streaming loop (8 committed phonemes + 8 lookahead per call) and
saves per-chunk intermediates, the first two chunks' carried state and audio.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

CASES = (("hello", "af_heart", "həlˈO wˈɜɹld."),
         ("hello_lewis", "bm_lewis", "həlˈO wˈɜɹld."),
         ("long", "af_heart", "ðə vˈYs ju ɑɹ hˈɪɹɪŋ ɹˈIt nˈW fˈɪts ɪnsˈId zˈɪɹO pˈYnt nˈIn "
                              "sˈɛvən mˈɛɡəbˌIts."))
# Semantic name -> ONNX value of the pinned export (see tools/convert_chotu.py).
PROBES = {
    "enc_x0": "/Add_output_0", "enc_attn0": "/Reshape_6_output_0",
    "enc_loop0": "/Add_10_output_0", "enc_loop1": "/Add_16_output_0",
    "enc_loop2": "/Add_22_output_0", "enc_loop3": "/Add_28_output_0",
    "dur_log": "/Squeeze_output_0", "dur_frames": "/Cast_22_output_0",
    "dec_in": "/Concat_48_output_0", "dec_x0": "/Add_31_output_0",
    "dec_loop0": "/Add_43_output_0", "dec_loop1": "/Add_51_output_0",
    "dec_loop2": "/Add_59_output_0", "dec_loop3": "/Add_67_output_0",
    "head": "/out_head/Add_output_0", "voc_feat": "/Concat_99",
    "voc_stem": "/stem.1/Add_1", "voc_block0": "/Add_78", "voc_block1": "/Add_83",
    "voc_block2": "/Add_88", "voc_block3": "/Add_93", "voc_head2": "/head2/Add_output_0",
    "voc_creak": "/Sigmoid_7_output_0", "voc_tilt": "/Add_98_output_0",
    "voc_pulse": "/Mul_160_output_0", "voc_pulse_a": "/Reshape_46_output_0",
    "voc_pulse_b": "/Reshape_47_output_0", "voc_spec_a": "/Reshape_49_output_0",
    "voc_spec_b": "/Reshape_50_output_0", "voc_frames": "/Mul_194_output_0",
}
STATES = ("enc_kv", "dec_kv", "stem_buf", "conv_buf", "phase_state", "ola_tail",
          "enc_pos", "dec_pos", "noise_pos")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    import numpy as np
    import onnx
    import onnxruntime as ort

    model = onnx.load(str(args.repo / "chotu_tts_v0_3_fp32.onnx"))
    inferred = onnx.shape_inference.infer_shapes(model)
    types = {v.name: v.type.tensor_type.elem_type for v in inferred.graph.value_info}
    for value in PROBES.values():
        model.graph.output.append(onnx.helper.make_tensor_value_info(value, types.get(value, 1), None))
    session = ort.InferenceSession(model.SerializeToString(), providers=["CPUExecutionProvider"])
    vocab = json.loads((args.repo / "vocab.json").read_text(encoding="utf-8"))
    names = [o.name for o in session.get_outputs()]
    args.out.mkdir(parents=True, exist_ok=False)
    manifest = {"cases": []}

    def save(rel, value):
        array = np.asarray(value)
        array = array.astype("<i4" if array.dtype.kind in "iub" else "<f4")
        path = args.out / (rel + (".i32" if array.dtype.kind == "i" else ".f32"))
        path.parent.mkdir(parents=True, exist_ok=True)
        array.tofile(path)
        return {"file": str(path.relative_to(args.out)), "shape": list(array.shape),
                "sha256": hashlib.sha256(array.tobytes()).hexdigest()}

    for case, voice_name, phonemes in CASES:
        ids = [0, *[vocab[c] for c in phonemes if c in vocab], 0]
        voice = np.fromfile(args.repo / "voices" / f"{voice_name}.bin", dtype=np.float32).reshape(1, 224)
        state = {i.name: np.zeros([d if isinstance(d, int) else 1 for d in i.shape],
                                  dtype=np.int64 if "int64" in i.type else np.float32)
                 for i in session.get_inputs() if i.name in STATES}
        entry = {"name": case, "voice": voice_name, "phonemes": phonemes, "ids": ids, "chunks": []}
        audio, pos, index = [], 0, 0
        while pos < len(ids):
            commit = min(8, len(ids) - pos)
            chunk = ids[pos:pos + commit + 8]
            values = dict(zip(names, session.run(None, {
                "phoneme_chunk": np.array([chunk], dtype=np.int64), "voice_vec": voice,
                "commit_len": np.array([commit], dtype=np.int64), **state})))
            prefix = f"{case}/chunk{index}/"
            tensors = {k: save(prefix + k, values[v]) for k, v in PROBES.items()}
            tensors["audio"] = save(prefix + "audio", values["audio_chunk"])
            state = {k: values["new_" + k] for k in state}
            if index < 2:
                tensors.update({"state_" + k: save(prefix + "state_" + k, v) for k, v in state.items()})
            entry["chunks"].append({"ids": chunk, "commit": commit, "tensors": tensors})
            audio.append(values["audio_chunk"].reshape(-1))
            pos += commit
            index += 1
        entry["audio"] = save(case + "/audio", np.concatenate(audio))
        # Plain-text replay script for the C++ test: voice, then "commit ids..." per call.
        (args.out / case / "chunks.txt").write_text(
            "\n".join([voice_name] + [" ".join(map(str, [c["commit"], *c["ids"]])) for c in entry["chunks"]]) + "\n")
        manifest["cases"].append(entry)
        print(case, index, "chunks", sum(a.size for a in audio), "samples")
    (args.out / "manifest.json").write_text(json.dumps(manifest, indent=1, ensure_ascii=False) + "\n",
                                            encoding="utf-8")


if __name__ == "__main__":
    main()
