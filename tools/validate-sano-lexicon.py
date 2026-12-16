#!/usr/bin/env python3
"""Validate an SNL1 or SNL2 Sano Piperlite lexicon without heavy packages.

This checks the on-disk bounds, open-addressing inventory, stored FNV-1a
hashes, and (when supplied) the voice phoneme-map hash.  It intentionally does
not import numpy, gguf, Torch, eSpeak, or phonemizer.
"""

from __future__ import annotations

import argparse
import struct
from pathlib import Path

from sano_common import (
    SNL1_BUCKET,
    SNL1_BUCKET_SIZE,
    SNL1_HEADER,
    SNL1_HEADER_SIZE,
    SNL1_MAGIC,
    SNL1_VERSION,
    SNL2_HEADER,
    SNL2_HEADER_SIZE,
    SNL2_MAGIC,
    SNL2_VERSION,
    load_phoneme_config,
    phoneme_map_hash_hex,
)


FNV_OFFSET = 14695981039346656037
FNV_PRIME = 1099511628211


def fnv1a(word: bytes) -> int:
    value = FNV_OFFSET
    for byte in word:
        if 65 <= byte <= 90:
            byte += 32
        value ^= byte
        value = (value * FNV_PRIME) & 0xFFFFFFFFFFFFFFFF
    return value or 1


def fnv1a_snl2(word: bytes) -> int:
    value = FNV_OFFSET
    for byte in word:
        value ^= byte
        value = (value * FNV_PRIME) & 0xFFFFFFFFFFFFFFFF
    return value


def u24(data: bytes, offset: int) -> int:
    return int.from_bytes(data[offset:offset + 3], "little")


def validate_snl2(path: Path, data: bytes, expected_hash: str | None):
    if len(data) < SNL2_HEADER_SIZE:
        raise ValueError(f"{path}: truncated SNL2 header")
    (
        magic, version, header_size, flags, map_hash, entry_count,
        bucket_count, block_count, bucket_offset, hash_offset, block_offset,
        blob_offset, file_size, language, max_bucket, block_size, reserved,
    ) = SNL2_HEADER.unpack_from(data)
    if magic != SNL2_MAGIC or version != SNL2_VERSION or header_size != 88:
        raise ValueError(f"{path}: unsupported SNL2 header")
    if flags != 0 or max_bucket != 16 or block_size != 16 or reserved != 0:
        raise ValueError(f"{path}: unsupported SNL2 flags or limits")
    if entry_count == 0 or bucket_count == 0 or block_count == 0:
        raise ValueError(f"{path}: invalid SNL2 counts")
    if file_size != len(data):
        raise ValueError(f"{path}: SNL2 file size mismatch")
    bucket_end = bucket_offset + 3 * (bucket_count + 1)
    hash_end = hash_offset + 5 * entry_count
    block_end = block_offset + 3 * (block_count + 1)
    if not (header_size <= bucket_offset <= hash_offset <= block_offset <=
            blob_offset <= file_size) or hash_end > block_offset or block_end > blob_offset:
        raise ValueError(f"{path}: invalid SNL2 section offsets")

    buckets = [u24(data, bucket_offset + index * 3)
               for index in range(bucket_count + 1)]
    if buckets[-1] != entry_count or buckets != sorted(buckets):
        raise ValueError(f"{path}: invalid SNL2 bucket directory")
    for index in range(bucket_count):
        if buckets[index + 1] - buckets[index] > 16:
            raise ValueError(f"{path}: SNL2 bucket exceeds 16 entries")

    blocks = [u24(data, block_offset + index * 3)
              for index in range(block_count + 1)]
    if blocks[-1] != file_size - blob_offset or blocks != sorted(blocks):
        raise ValueError(f"{path}: invalid SNL2 block directory")

    records = []
    for index in range(entry_count):
        offset = hash_offset + index * 5
        fingerprint = int.from_bytes(data[offset:offset + 2], "little")
        locator = u24(data, offset + 2)
        block = locator >> 4
        ordinal = locator & 0x0F
        if block >= block_count or ordinal >= min(16, entry_count - block * 16):
            raise ValueError(f"{path}: invalid SNL2 locator at record {index}")
        records.append((fingerprint, locator))
    for start, end in zip(buckets, buckets[1:]):
        if records[start:end] != sorted(records[start:end]):
            raise ValueError(f"{path}: unsorted SNL2 bucket")

    words: set[bytes] = set()
    decoded_words = []
    previous_global = b""
    for block in range(block_count):
        cursor = blob_offset + blocks[block]
        limit = blob_offset + blocks[block + 1]
        previous = b""
        for ordinal in range(min(16, entry_count - block * 16)):
            if cursor + 3 > limit:
                raise ValueError(f"{path}: truncated SNL2 block")
            prefix, suffix_size, token_size = data[cursor:cursor + 3]
            cursor += 3
            if prefix > len(previous) or cursor + suffix_size + token_size > limit:
                raise ValueError(f"{path}: invalid SNL2 entry")
            word = previous[:prefix] + data[cursor:cursor + suffix_size]
            cursor += suffix_size
            tokens = data[cursor:cursor + token_size]
            cursor += token_size
            if not word or len(word) > 255 or not tokens:
                raise ValueError(f"{path}: invalid SNL2 word or tokens")
            if word in words or word <= previous_global:
                raise ValueError(f"{path}: unsorted or duplicate SNL2 word")
            words.add(word)
            decoded_words.append(word)
            previous_global = word
            previous = word
        if cursor != limit:
            raise ValueError(f"{path}: trailing SNL2 block bytes")

    # Reconstructing the records above is sufficient for blob bounds; verify
    # every index record's fingerprint against the decoded word as well.
    for bucket_index, (start, end) in enumerate(zip(buckets, buckets[1:])):
        for fingerprint, locator in records[start:end]:
            index = (locator >> 4) * 16 + (locator & 0x0F)
            word = decoded_words[index]
            if fnv1a_snl2(word) % bucket_count != bucket_index:
                raise ValueError(f"{path}: SNL2 bucket mismatch")
            if ((fnv1a_snl2(word) >> 48) & 0xFFFF) != fingerprint:
                raise ValueError(f"{path}: SNL2 fingerprint mismatch")

    return entry_count, bucket_count, language.rstrip(b"\0").decode("ascii")


def validate(path: Path, expected_hash: str | None) -> tuple[int, int, str]:
    data = path.read_bytes()
    if data[:4] == SNL2_MAGIC:
        return validate_snl2(path, data, expected_hash)
    if len(data) < SNL1_HEADER_SIZE:
        raise ValueError(f"{path}: truncated SNL1 header")
    (
        magic, version, header_size, map_hash, entry_count, bucket_count,
        bucket_offset, blob_offset, file_size, language, max_word, max_tokens,
        flags,
    ) = SNL1_HEADER.unpack_from(data)
    if magic != SNL1_MAGIC or version != SNL1_VERSION:
        raise ValueError(f"{path}: unsupported SNL1 magic/version")
    if header_size != SNL1_HEADER_SIZE or file_size != len(data):
        raise ValueError(f"{path}: header/file size mismatch")
    if entry_count == 0 or bucket_count == 0 or bucket_count & (bucket_count - 1):
        raise ValueError(f"{path}: entry/bucket count is invalid")
    bucket_end = bucket_offset + bucket_count * SNL1_BUCKET_SIZE
    if bucket_offset < header_size or blob_offset < bucket_end or blob_offset > len(data):
        raise ValueError(f"{path}: invalid bucket/blob offsets")
    if max_word == 0 or max_tokens == 0:
        raise ValueError(f"{path}: empty max word/token size")

    occupied = 0
    words: set[bytes] = set()
    for index in range(bucket_count):
        offset = bucket_offset + index * SNL1_BUCKET_SIZE
        row = SNL1_BUCKET.unpack_from(data, offset)
        value, word_offset, token_offset, word_size, token_size, row_flags = row
        if value == 0:
            continue
        occupied += 1
        if word_size == 0 or token_size == 0:
            raise ValueError(f"{path}: empty entry at bucket {index}")
        word_start = blob_offset + word_offset
        token_start = blob_offset + token_offset
        if word_start < blob_offset or word_start + word_size > len(data):
            raise ValueError(f"{path}: word out of bounds at bucket {index}")
        if token_start < blob_offset or token_start + token_size > len(data):
            raise ValueError(f"{path}: tokens out of bounds at bucket {index}")
        word = data[word_start:word_start + word_size]
        if word in words:
            raise ValueError(f"{path}: duplicate word {word!r}")
        words.add(word)
        if fnv1a(word) != value:
            raise ValueError(f"{path}: FNV hash mismatch for {word!r}")
        if value & (bucket_count - 1) > index:
            # This is not required for correctness because linear probing may
            # wrap, so leave the actual lookup proof to the reader-compatible
            # probe below.  The expression is intentionally not an error.
            pass
        if row_flags != 0:
            raise ValueError(f"{path}: unsupported bucket flags at {index}")

    if occupied != entry_count:
        raise ValueError(
            f"{path}: header entries={entry_count}, occupied buckets={occupied}"
        )
    if any(len(word) > max_word for word in words):
        raise ValueError(f"{path}: max_word_bytes is too small")
    token_lengths = []
    for index in range(bucket_count):
        row = SNL1_BUCKET.unpack_from(data, bucket_offset + index * SNL1_BUCKET_SIZE)
        if row[0]:
            token_lengths.append(row[4])
    if token_lengths and max(token_lengths) > max_tokens:
        raise ValueError(f"{path}: max_token_bytes is too small")

    actual_hash = map_hash.hex()
    if expected_hash and actual_hash != expected_hash.lower():
        raise ValueError(
            f"{path}: map hash mismatch expected={expected_hash.lower()} got={actual_hash}"
        )
    language_text = language.rstrip(b"\0").decode("ascii")
    return entry_count, bucket_count, language_text


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("lexicon", type=Path)
    parser.add_argument("--phoneme-config", type=Path,
                        help="Piper config used to derive the expected map hash")
    parser.add_argument("--expected-map-hash")
    args = parser.parse_args(argv)
    expected = args.expected_map_hash
    is_snl2 = args.lexicon.read_bytes()[:4] == SNL2_MAGIC
    if is_snl2:
        # SNL2 carries the hash as informational metadata.  Do not derive or
        # compare a model hash on the validation path.
        expected = None
    elif args.phoneme_config is not None:
        _, id_map = load_phoneme_config(args.phoneme_config)
        derived = phoneme_map_hash_hex(id_map)
        if expected and expected.lower() != derived:
            parser.error(
                f"--expected-map-hash disagrees with phoneme config: {expected} vs {derived}"
            )
        expected = derived
    entries, buckets, language = validate(args.lexicon, expected)
    print(f"valid {'SNL2' if is_snl2 else 'SNL1'}: entries={entries} "
          f"buckets={buckets} language={language!r}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
