#!/usr/bin/env python3
"""Host-only golden corpus for Sano harmonic-plus-noise voices (nano, tiny).

Runs the sanotts reference (pass its source tree with --sanotts, version 0.7.1)
on phonemes given directly, so the C++ comparison needs no G2P. Saves the ids,
durations, mel frames (nano), synth controls and audio per case.
"""
from __future__ import annotations

import argparse
import json
import sys
import unicodedata
from pathlib import Path

CASES = {
    "ru-irina-nano": (("privet", "prʲɪvʲˈet."),
                      ("long", "ˈɛtə prəvʲˈerkə sʲɪntˈɛzə rʲˈetʃɪ, nə mɐlʲɪnʲkʲɪm ʊstrˈojstvʲɪ.")),
    "es-davefx-nano": (("hola", "ˈola, mˈundo."),
                       ("long", "el pˈero marˈon kˈore poɾ el pˈaɾke kˈaða maɲˈana, dˈos βˈeθes.")),
    "en-hfc-26k": (("hello", "həlˈoʊ wˈɜːld."),
                   ("long", "ðə kwˈɪk bɹˈaʊn fˈɑːks dʒˈʌmps ˌoʊvɚ ðə lˈeɪzi dˈɑːɡ, twˈaɪs.")),
}


def ids_for(text: str, config: dict, merge) -> list[int]:
    id_map = {key: int(value[0]) for key, value in config["phoneme_id_map"].items()}
    clusters = tuple(tuple(c) for c in config.get("vowel_clusters") or [])
    phonemes = merge([unicodedata.normalize("NFD", ch) for ch in text], clusters)
    return [1] + [id_map[p] for p in phonemes] + [2]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sanotts", type=Path, required=True, help="sanotts 0.7.1 source tree")
    parser.add_argument("--package", type=Path, required=True, help="voice directory (meta.json)")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    sys.path.insert(0, str(args.sanotts))
    import numpy as np
    from sanotts import nano, nano_dsp, nano_tiny
    from sanotts.frontend import merge_vowel_clusters

    meta = json.loads((args.package / "meta.json").read_text(encoding="utf-8"))
    config = json.loads((args.package / "piper-phoneme-config.json").read_text(encoding="utf-8"))
    args.out.mkdir(parents=True, exist_ok=False)
    manifest = {"voice": args.package.name, "graph": "tiny" if meta["runtime"] == "tiny" else "nano",
                "cases": []}

    def save(name: str, value) -> None:
        value = np.asarray(value)
        kind = ".i32" if value.dtype.kind in "iu" else ".f32"
        value.astype("<i4" if kind == ".i32" else "<f4").tofile(args.out / (name + kind))

    for case, text in CASES[args.package.name]:
        ids = ids_for(text, config, merge_vowel_clusters)
        if manifest["graph"] == "tiny":
            w = nano_tiny.parse_blob((args.package / meta["model"]).read_bytes())
            states, durations = nano_tiny.durations(w, ids)
            controls = nano_tiny.controls(w, states, durations)
            audio = nano_tiny.render_controls(w.synth, controls)
        else:
            weights = nano.NanoWeights((args.package / meta["front"]).read_bytes(), b"",
                                       nano.parse_meta_header(args.package / meta["offsets_header"]))
            dsp = nano_dsp.DspWeights.load_npz(args.package / meta["dsp_decoder"])
            durations = nano.duration_forward(weights, np.asarray(ids, dtype=np.int64))
            plan = nano.acoustic_plan(weights, np.asarray(ids, dtype=np.int64), durations)
            mel = nano.acoustic_frames(weights, plan, 0, plan.frames)
            controls = nano_dsp.controls(dsp, mel, True, True)
            audio = nano_dsp.render_controls(dsp, controls)
            save(f"{case}.mel", mel)
        save(f"{case}.ids", ids)
        save(f"{case}.durations", durations)
        save(f"{case}.controls", controls)
        save(f"{case}.audio", np.clip(audio, -1.0, 1.0))
        manifest["cases"].append({"name": case, "phonemes": text, "frames": int(np.sum(durations)),
                                  "samples": int(audio.size)})
    (args.out / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=1) + "\n",
                                            encoding="utf-8")


if __name__ == "__main__":
    main()
