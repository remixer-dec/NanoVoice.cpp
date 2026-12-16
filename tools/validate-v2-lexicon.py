#!/usr/bin/env python3
"""Validate every entry and embedded sparse anchor in an IVL2 lexicon."""

from __future__ import annotations

import argparse
import json
import struct
from pathlib import Path

from v2_common import (
    IVI2_HEADER,
    IVI2_HEADER_SIZE,
    IVL2_HEADER,
    IVL2_HEADER_SIZE,
    IVL2_VERSION,
    SYMBOL_HASH,
    SYMBOL_HASH_HEX,
    common_prefix_bytes,
)


def unpack_from(blob: bytes, layout: struct.Struct, offset: int):
    end = offset + layout.size
    if end > len(blob):
        raise ValueError(f"truncated structure at byte {offset}")
    return layout.unpack_from(blob, offset), end


def validate(path: Path) -> tuple[int, int, dict[str, bytes]]:
    blob = path.read_bytes()
    header, _ = unpack_from(blob, IVL2_HEADER, 0)
    (
        magic,
        version,
        header_size,
        symbol_hash,
        entry_count,
        stride,
        sparse_count,
        entries_offset,
        index_offset,
        _reserved,
    ) = header
    if magic != b"IVL2" or version != IVL2_VERSION:
        raise ValueError("invalid IVL2 magic/version")
    if header_size != IVL2_HEADER_SIZE or entries_offset != header_size:
        raise ValueError("invalid IVL2 header/entry offset")
    if symbol_hash != SYMBOL_HASH:
        raise ValueError(
            f"symbol hash mismatch: expected {SYMBOL_HASH_HEX}, "
            f"got {symbol_hash.hex()}"
        )
    if not entry_count or not stride or not sparse_count:
        raise ValueError("empty IVL2 table/index")
    if not entries_offset < index_offset < len(blob):
        raise ValueError("missing or invalid embedded index offset")

    offset = entries_offset
    previous = b""
    computed_anchors: list[tuple[int, int, bytes]] = []
    selected: dict[str, bytes] = {}
    for entry_index in range(entry_count):
        entry_offset = offset
        if offset + 2 > index_offset:
            raise ValueError(f"truncated entry header at index {entry_index}")
        prefix, suffix_size = struct.unpack_from("<BB", blob, offset)
        offset += 2
        if prefix > len(previous) or offset + suffix_size + 1 > index_offset:
            raise ValueError(f"invalid prefix/suffix at index {entry_index}")
        word = previous[:prefix] + blob[offset : offset + suffix_size]
        offset += suffix_size
        token_count = blob[offset]
        offset += 1
        if not token_count or offset + token_count > index_offset:
            raise ValueError(f"invalid token payload at index {entry_index}")
        tokens = blob[offset : offset + token_count]
        offset += token_count
        if any(token >= 178 for token in tokens):
            raise ValueError(f"out-of-range token at index {entry_index}")
        if entry_index and word <= previous:
            raise ValueError(f"words not strictly sorted at index {entry_index}")
        if entry_index % stride == 0:
            if prefix != 0:
                raise ValueError(f"sparse anchor has nonzero prefix at {entry_index}")
            computed_anchors.append((entry_index, entry_offset, word))
        decoded = word.decode("utf-8")
        if decoded in {"hello", "world"}:
            selected[decoded] = tokens
        previous = word
    if offset != index_offset:
        raise ValueError(
            f"entry area ends at {offset}, embedded index starts at {index_offset}"
        )

    index_header, offset = unpack_from(blob, IVI2_HEADER, index_offset)
    magic, version, header_size, symbol_hash, indexed_entries, indexed_stride, count = (
        index_header
    )
    if (
        magic != b"IVI2"
        or version != IVL2_VERSION
        or header_size != IVI2_HEADER_SIZE
        or symbol_hash != SYMBOL_HASH
        or indexed_entries != entry_count
        or indexed_stride != stride
        or count != sparse_count
        or count != len(computed_anchors)
    ):
        raise ValueError("embedded sparse-index header mismatch")
    for expected in computed_anchors:
        if offset + 14 > len(blob):
            raise ValueError("truncated sparse-index row")
        entry_index, entry_offset, word_size = struct.unpack_from("<IQH", blob, offset)
        offset += 14
        word = blob[offset : offset + word_size]
        offset += word_size
        if (entry_index, entry_offset, word) != expected:
            raise ValueError(f"sparse-index row mismatch at entry {expected[0]}")
    if offset != len(blob):
        raise ValueError(f"unexpected {len(blob) - offset} trailing bytes")
    return entry_count, sparse_count, selected


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("lexicon", type=Path)
    parser.add_argument("--manifest", type=Path)
    args = parser.parse_args()
    entry_count, sparse_count, selected = validate(args.lexicon)
    if args.manifest:
        manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
        if (
            manifest.get("entry_count") != entry_count
            or manifest.get("symbol_hash") != SYMBOL_HASH_HEX
            or manifest.get("self_indexed") is not True
        ):
            raise SystemExit("manifest does not describe the validated IVL2 asset")
    print(
        f"valid IVL2: entries={entry_count} sparse={sparse_count} "
        f"bytes={args.lexicon.stat().st_size}"
    )
    for word, tokens in sorted(selected.items()):
        print(f"{word}: {','.join(map(str, tokens))}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
