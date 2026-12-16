#!/usr/bin/env python3
"""Compile the pinned Misaki 0.9.4 US lexicons into Atom ALX2 (SNL2 layout).

Only Python's standard library is required. Read an installed Misaki package,
its wheel (--misaki-wheel), or already extracted files (--misaki-data-dir).
Gold/silver and case-sensitive keys stay distinct, as Lexicon.get_word requires.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import importlib.util
import json
from pathlib import Path
import unicodedata
import zipfile

from atom_common import VOCAB_SHA256, sha256_file, write_json

DATA_HASHES = {
    "us_gold.json": "dc414872a49a28ae6c141463d502fd945f3b2fde040484fdc47d00cc4612686f",
    "us_silver.json": "de8f67be911bb6c659187b4a65fd966b6a30e56350e0f790d763210b053ac475",
}


def grow_dictionary(source):
    # Misaki en.py Lexicon.grow_dictionary: add missing lower/title variants,
    # then let explicitly supplied keys override those generated variants.
    extra = {}
    for key, value in source.items():
        if len(key) < 2:
            continue
        if key == key.lower():
            if key != key.capitalize():
                extra[key.capitalize()] = value
        elif key == key.lower().capitalize():
            extra[key.lower()] = value
    return {**extra, **source}


def key_normalizer(word):
    return unicodedata.normalize("NFKC", word.replace("‘", "'").replace("’", "'"))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference-root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--misaki-wheel", type=Path)
    group.add_argument("--misaki-data-dir", type=Path)
    args = parser.parse_args()
    vocab_path = args.reference_root / "vocab.json"
    if sha256_file(vocab_path) != VOCAB_SHA256:
        parser.error("vocab.json differs from the qualified Atom map")
    vocab = json.loads(vocab_path.read_text(encoding="utf-8"))
    raw = {}
    if args.misaki_wheel:
        with zipfile.ZipFile(args.misaki_wheel) as wheel:
            for name in DATA_HASHES:
                raw[name] = wheel.read("misaki/data/" + name)
    else:
        directory = args.misaki_data_dir
        if directory is None:
            distribution = importlib.metadata.distribution("misaki")
            if distribution.version != "0.9.4":
                parser.error("requires misaki==0.9.4")
            directory = Path(distribution.locate_file("misaki/data"))
        for name in DATA_HASHES:
            raw[name] = (directory / name).read_bytes()
    for name, expected in DATA_HASHES.items():
        if hashlib.sha256(raw[name]).hexdigest() != expected:
            parser.error(f"{name} does not match Misaki 0.9.4")
    entries = {}
    skipped = {}
    pos_defaults = 0
    for prefix, filename in (("g:", "us_gold.json"), ("s:", "us_silver.json")):
        source = json.loads(raw[filename])
        pos_defaults += sum(isinstance(v, dict) for v in source.values())
        for word, pronunciation in grow_dictionary(source).items():
            variants = {prefix: pronunciation} if isinstance(pronunciation, str) else {
                prefix: pronunciation["DEFAULT"],
                # Sentence-final, POS-free context forms remain available.
                **({"n:": pronunciation["None"]} if "None" in pronunciation else {}),
            }
            for key_prefix, phones in variants.items():
                if not phones:
                    continue
                # en.G2P with version=None performs these after morphology;
                # keeping raw forms here permits the same suffix allophones.
                unknown = sorted(set(phones) - vocab.keys())
                if unknown:
                    skipped[word] = unknown
                    continue
                encoded = bytes(vocab[c] for c in phones)
                key = key_normalizer(key_prefix + word)
                if len(key.encode("utf-8")) > 255 or len(encoded) > 255:
                    skipped[word] = ["entry exceeds ALX2 limits"]
                    continue
                previous = entries.setdefault(key, encoded)
                if previous != encoded:
                    raise ValueError(f"conflicting normalized key {key!r}")
    # Share Sano's compression, bounded bucket layout and collision handling.
    path = Path(__file__).with_name("compile-sano-lexicon.py")
    spec = importlib.util.spec_from_file_location("_snl2_writer", path)
    writer = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(writer)
    buckets, blocks, blob = writer.write_snl2(list(entries.items()), args.out, "en",
        VOCAB_SHA256, magic=b"ALX2", key_normalizer=key_normalizer)
    write_json(args.out.with_suffix(".manifest.json"), dict(
        schema="atom-lexicon-v1", magic="ALX2", misaki_version="0.9.4",
        source_sha256=DATA_HASHES, vocab_sha256=VOCAB_SHA256,
        sha256=sha256_file(args.out), entries=len(entries), buckets=buckets,
        blocks=blocks, blob_bytes=blob, pos_defaults=pos_defaults,
        skipped=skipped, case_sensitive=True,
        espeak_supplement=False))
    print(f"Wrote {args.out}: {len(entries)} keys, {pos_defaults} POS defaults, {len(skipped)} unsupported words")


if __name__ == "__main__":
    main()
