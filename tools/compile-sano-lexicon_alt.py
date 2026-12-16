#!/usr/bin/env python3
"""Compile a flash-backed SNL1 Piperlite pronunciation lexicon.

Phonemization is deliberately host-side.  The emitted file contains only
lowercase UTF-8 words and raw Piper phoneme IDs, so the target needs neither
eSpeak-ng nor Python.  Run this on the host that has the Sano frontend's
eSpeak dependencies; it does not install anything itself.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import struct
import sys
import unicodedata
from pathlib import Path

from sano_common import (
    SNL1_BUCKET,
    SNL1_BUCKET_SIZE,
    SNL1_HEADER,
    SNL1_HEADER_SIZE,
    SNL1_MAGIC,
    SNL1_VERSION,
    espeak_voice_candidates,
    load_phoneme_config,
    normalize_language,
    phoneme_map_hash,
    read_cmd2_words,
    read_word_file,
)
from sano_g2p import alphabet_characters, phonetic_units


ROOT_DIR = Path(__file__).resolve().parent.parent
DEFAULT_REFERENCE_ROOT = ROOT_DIR / "sano-reference" / "sanoTTS" / "pypkg" / "sanotts"
LETTER_NAMES = (
    "ay", "bee", "see", "dee", "ee", "eff", "gee", "aitch", "eye",
    "jay", "kay", "ell", "em", "en", "oh", "pee", "cue", "ar", "ess",
    "tee", "you", "vee", "double", "ex", "why", "zee",
)


def fnv1a(word: bytes) -> int:
    value = 14695981039346656037
    for byte in word:
        if 65 <= byte <= 90:
            byte += 32
        value ^= byte
        value = (value * 1099511628211) & 0xFFFFFFFFFFFFFFFF
    return value or 1


def normalized_word(value: str) -> str:
    return unicodedata.normalize("NFC", value.strip()).lower()


def frontend_module(reference_root: Path):
    path = reference_root / "frontend.py"
    if not path.is_file():
        raise FileNotFoundError(f"Sano frontend reference not found: {path}")
    spec = importlib.util.spec_from_file_location("sanotts_reference_frontend", path)
    if spec is None or spec.loader is None:
        raise ImportError(f"could not load Sano frontend reference: {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def collect_words(paths: list[Path], cmudict: Path | None, language: str = "en") -> list[str]:
    words: set[str] = set()
    if cmudict is not None:
        if cmudict.read_bytes()[:4] == b"CMD2":
            words.update(normalized_word(word) for word in read_cmd2_words(cmudict))
        else:
            words.update(normalized_word(word) for word in read_word_file(cmudict))
    for path in paths:
        words.update(normalized_word(word) for word in read_word_file(path))
    words.update(normalized_word(char) for char in alphabet_characters(language))
    if language == "en":
        words.update(LETTER_NAMES)
    if language == "ru":
        words.difference_update(("ь", "ъ"))
    return sorted(word for word in words if word)


def pronunciation_ids(pronunciation: str, id_map: dict[str, int]) -> bytes:
    # Piper decomposes the eSpeak result into Unicode codepoints and skips
    # symbols that are absent from the voice map.  Combining marks are treated
    # the same way; no guessed replacement is introduced here.
    ids = [id_map[char] for char in unicodedata.normalize("NFD", pronunciation)
           if char in id_map and char != " "]
    return bytes(ids)


def write_snl1(entries: list[tuple[str, bytes]], output: Path,
               language: str, map_hash: bytes, bucket_load: float) -> None:
    if not entries:
        raise ValueError("cannot write an empty SNL1 lexicon")
    if not 0.1 <= bucket_load < 1.0:
        raise ValueError("bucket load must be in [0.1, 1.0)")
    bucket_count = 1
    target = max(2, int(len(entries) / bucket_load) + 1)
    while bucket_count < target:
        bucket_count <<= 1

    blobs = bytearray()
    buckets: list[tuple[int, int, int, int, int, int] | None] = [None] * bucket_count
    max_word = 0
    max_token = 0
    for word, tokens in entries:
        word_bytes = word.encode("utf-8")
        if len(word_bytes) > 0xFFFF or len(tokens) > 0xFFFF:
            raise ValueError(f"SNL1 entry exceeds uint16 limits: {word!r}")
        word_offset = len(blobs)
        blobs.extend(word_bytes)
        token_offset = len(blobs)
        blobs.extend(tokens)
        max_word = max(max_word, len(word_bytes))
        max_token = max(max_token, len(tokens))
        hash_value = fnv1a(word_bytes)
        index = hash_value & (bucket_count - 1)
        while buckets[index] is not None:
            index = (index + 1) & (bucket_count - 1)
        buckets[index] = (
            hash_value, word_offset, token_offset, len(word_bytes), len(tokens), 0
        )

    if max_word == 0 or max_token == 0:
        raise ValueError("SNL1 entries must contain non-empty words and tokens")
    bucket_offset = SNL1_HEADER_SIZE
    blob_offset = bucket_offset + bucket_count * SNL1_BUCKET_SIZE
    file_size = blob_offset + len(blobs)
    if language == "ru" and file_size >= 10_000_000:
        raise ValueError("Russian lexicon must stay below 10 MB; use a smaller word list")
    language_bytes = language.encode("ascii")
    if len(language_bytes) > 8:
        raise ValueError(f"SNL1 language does not fit in 8 bytes: {language!r}")
    language_bytes = language_bytes.ljust(8, b"\0")

    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("wb") as destination:
        destination.write(SNL1_HEADER.pack(
            SNL1_MAGIC, SNL1_VERSION, SNL1_HEADER_SIZE, map_hash,
            len(entries), bucket_count, bucket_offset, blob_offset, file_size,
            language_bytes, max_word, max_token, 0,
        ))
        for bucket in buckets:
            destination.write(SNL1_BUCKET.pack(*(bucket or (0, 0, 0, 0, 0, 0))))
        destination.write(blobs)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phoneme-config", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--cmudict", type=Path)
    parser.add_argument("--words", "--word-list", type=Path, action="append", default=[],
                        help="Plain word list; may be supplied more than once.")
    parser.add_argument("--supplemental", type=Path, action="append", default=[],
                        help="Alias for --words.")
    parser.add_argument("--reference-root", type=Path,
                        default=DEFAULT_REFERENCE_ROOT)
    parser.add_argument("--language")
    parser.add_argument("--bucket-load", type=float, default=0.70)
    args = parser.parse_args(argv)
    if args.cmudict is None and not args.words and not args.supplemental:
        parser.error("one of --cmudict, --words, or --supplemental is required")

    payload, id_map = load_phoneme_config(args.phoneme_config)
    language = normalize_language(args.language or
                                  payload.get("language") or
                                  (payload.get("espeak") or {}).get("voice", ""))
    if not language:
        parser.error("could not determine language; pass --language")

    words = collect_words(args.words + args.supplemental, args.cmudict, language)
    frontend = frontend_module(args.reference_root.resolve())
    table = frontend.PhonemeTable(
        espeak_voice=str((payload.get("espeak") or {}).get("voice")),
        id_map=id_map,
    )
    frontend._ENGINE._configure_once()
    from phonemizer.backend import EspeakBackend
    available = EspeakBackend.supported_languages()
    candidates = espeak_voice_candidates(table.espeak_voice, available)
    resolved_voice = next((name for name in candidates if name in available), None)
    if resolved_voice is None:
        raise RuntimeError(f"no eSpeak voice for {table.espeak_voice!r}")
    backend = frontend._ENGINE.backend(resolved_voice)
    pronunciations = backend.phonemize(
        words, strip=False, separator=None,
    )
    entries: list[tuple[str, bytes]] = []
    skipped = 0
    for word, pronunciation in zip(words, pronunciations, strict=True):
        tokens = pronunciation_ids(pronunciation.rstrip(), id_map)
        if not tokens:
            skipped += 1
            continue
        entries.append((word, tokens))

    entries.extend(phonetic_units(language, id_map, words))
    write_snl1(entries, args.output, language, phoneme_map_hash(id_map),
                args.bucket_load)
    manifest = {
        "format": "sano_snl1_manifest_v1",
        "language": language,
        "espeak_voice": table.espeak_voice,
        "resolved_espeak_voice": resolved_voice,
        "entry_count": len(entries),
        "file_bytes": args.output.stat().st_size,
        "source_word_count": len(words),
        "skipped_words": skipped,
        "phoneme_map_sha256": phoneme_map_hash(id_map).hex(),
        "bucket_load": args.bucket_load,
    }
    manifest_path = args.output.with_suffix(".manifest.json")
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {len(entries)} SNL1 entries to {args.output}")
    if skipped:
        print(f"skipped {skipped} empty pronunciations", file=sys.stderr)
    print(f"phoneme map sha256: {phoneme_map_hash(id_map).hex()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
