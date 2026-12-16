#!/usr/bin/env python3
"""Host-only Atom golden corpus: all six voices, saved features and exact noise.

The default corpus takes phonemes directly and needs no G2P installation.
Use --text-file to exercise the upstream rule-misaki or POS frontend instead.
"""
from __future__ import annotations

import argparse
import hashlib
import sys
from pathlib import Path

from atom_common import (CHECKPOINT_SHA256, MODEL_SHA256, REFERENCE_REVISION,
                         VOICES, load_reference, phoneme_ids, write_json,
                         ensure_hashlib_file_digest)

DEFAULT_PHONEMES = ("həlˈO wˈɜɹld.", "ðɪs ɪz ɐ tˈɛst.", "wˈʌn tˈu θɹˈi.")


class Writer:
    def __init__(self, root):
        self.root, self.tensors = root, {}
        root.mkdir(parents=True, exist_ok=False)

    def tensor(self, name, tensor, dtype="f32"):
        import numpy as np
        array = np.asarray(tensor.detach().cpu().numpy(),
                           dtype={"f32": "<f4", "f64": "<f8", "i32": "<i4"}[dtype], order="C")
        path = self.root / (name + "." + dtype)
        path.parent.mkdir(parents=True, exist_ok=True)
        array.tofile(path)
        self.tensors[name] = dict(file=str(path.relative_to(self.root)), dtype=dtype,
                                 shape=list(array.shape), count=array.size,
                                 sha256=hashlib.sha256(array.tobytes()).hexdigest())


def render_branches(model, features, noise):
    """Call the unmodified upstream synthesize for the sum and each FIR branch."""
    import torch
    quiet = dict(features)
    quiet["voiced_logits"] = torch.full_like(features["voiced_logits"], -1e6)
    harmonic = model.synthesize(features, noise=torch.zeros_like(noise))
    noise_wave = model.synthesize(quiet, noise=noise)
    total = model.synthesize(features, noise=noise)
    # A zero-gain STFT/ISTFT is linear, so these expose independent FIR outputs.
    return harmonic, noise_wave, total


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference-root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--phoneme-file", type=Path, help="one phoneme sentence per line")
    parser.add_argument("--text-file", type=Path, help="one text sentence per line (host G2P)")
    parser.add_argument("--frontend", choices=("rule-misaki", "misaki"), default="rule-misaki")
    parser.add_argument("--seed", type=int, default=7717)
    parser.add_argument("--voices", nargs="+", choices=VOICES, default=list(VOICES))
    args = parser.parse_args()
    if args.phoneme_file and args.text_file:
        parser.error("choose --phoneme-file or --text-file")
    import torch

    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    model, _, vocab = load_reference(args.reference_root)
    if args.text_file:
        ensure_hashlib_file_digest()
        sys.path.insert(0, str(args.reference_root.resolve()))
        if args.frontend == "rule-misaki":
            from atom_rule_misaki_20261024 import make_rule_misaki
            g2p = make_rule_misaki()
        else:
            from native_mini_text import make_offline_misaki
            g2p = make_offline_misaki()
        texts = args.text_file.read_text(encoding="utf-8").splitlines()
        sentences = [(text, g2p(text)[0]) for text in texts if text.strip()]
    else:
        phonemes = (args.phoneme_file.read_text(encoding="utf-8").splitlines()
                    if args.phoneme_file else DEFAULT_PHONEMES)
        sentences = [(None, ps) for ps in phonemes if ps.strip()]
    if not sentences:
        parser.error("empty corpus")
    args.out.mkdir(parents=True, exist_ok=True)
    cases = []
    with torch.inference_mode():
        for voice in args.voices:
            for index, (text, ps) in enumerate(sentences):
                name = f"{voice}/{index:03d}"
                out = Writer(args.out / name)
                ids = torch.tensor([phoneme_ids(ps, vocab)], dtype=torch.long)
                lengths = torch.tensor([ids.shape[1]])
                speakers = torch.tensor([VOICES.index(voice)])
                encoded = model._encode(ids, lengths, speakers)
                features = model.predict(ids, lengths, speakers, max_frames=4096)
                durations = torch.round(torch.expm1(features["log_duration"]).clamp_min(1)).int()
                samples = features["f0_norm"].shape[1] * 300
                generator = torch.Generator(device="cpu").manual_seed(args.seed + index)
                noise = torch.randn((1, samples), generator=generator)
                harmonic, noise_wave, total = render_branches(model, features, noise)
                out.tensor("tokens", ids, "i32")
                out.tensor("encoded", encoded)
                out.tensor("durations", durations, "i32")
                for key, value in features.items():
                    out.tensor(key, value, "i32" if key in ("frame_lengths", "speaker_ids") else "f32")
                out.tensor("noise", noise)
                out.tensor("harmonic", harmonic)
                out.tensor("noise_wave", noise_wave)
                out.tensor("audio", total)
                (out.root / "tokens.txt").write_text(" ".join(map(str, ids[0].tolist())) + "\n")
                write_json(out.root / "manifest.json", dict(
                    schema="atom-golden-v1", reference_revision=REFERENCE_REVISION,
                    checkpoint_sha256=CHECKPOINT_SHA256, model_sha256=MODEL_SHA256,
                    voice=voice, text=text, phonemes=ps, seed=args.seed + index,
                    sample_rate=24000, clipping=bool((total.abs() >= 1).any()),
                    tensors=out.tensors))
                cases.append(name)
                print(f"{name}: tokens={ids.shape[1]} frames={samples // 300} samples={samples}", flush=True)
    write_json(args.out / "corpus.json", dict(schema="atom-corpus-v1",
               reference_revision=REFERENCE_REVISION, torch_version=torch.__version__, cases=cases))


if __name__ == "__main__":
    main()
