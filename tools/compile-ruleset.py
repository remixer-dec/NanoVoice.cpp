#!/usr/bin/env python3
"""Compile an SNL2 (Sano) or ALX2 (Atom, Chotu) lexicon into an SNLR ruleset
(lexicon.nvl, like every NanoVoice lexicon but V1 and V2's).

Letter-context rules predict each word's phonemes without stress marks. The
ruleset stores every word with the positions of its stress marks, or with its
whole pronunciation where the rules get it wrong, so lookups return exactly
the source's pronunciation (tests/test_ruleset_lexicon.cpp checks every word).

Rules read a key after its last ':' (ALX2 tags gold and silver entries "g:",
"s:"), ASCII lowercased. Each letter emits 0-3 phonemes (a chunk), aligned by
hard EM. A rule
maps a letter with `left` letters before and `right` after it to a chunk; of
the LEVELS with a matching rule, the last one wins. A rule is kept only if it
fixes --min-gain more letters than the earlier levels would; the gain is
doubled until the rules, which the runtime keeps in RAM, fit --rule-budget.

Words, and the phoneme ids of literal entries, are stored as BPE symbols
(byte pairs merged into symbols 256 and up) with canonical Huffman codes.

Layout, little-endian:
  header    "SNLR", u16 version 1, u16 header size 36, char source[4] (the
            replaced format: "SNL2", "ALX2"), char language[8],
            u32 entries, u16 entries per page, u16 entries per restart,
            u32 data offset, u32 file size
  letters   u16 n, u32 codepoint[n]; letter i is i + 1, 0 is outside the word
  chunks    u16 n, u8 size[n], then the ids of each
  rules     u8 levels, per level: u8 left, u8 right, u32 n,
            n x (u8 letters[left + 1 + right], u16 chunk), sorted by letters
  patterns  u16 n, u8 marks[n], then each mark: u8 id, u8 phonemes after it
  merges    word bytes, then phoneme ids: u16 n, n x (u16 a, u16 b) -> 256 + i
  codes     u16 symbols, u8 length[symbols], for: prefix size, word symbol
            count, word symbol, kind, phoneme symbol count, phoneme symbol
  pages     u32 data offset[n + 1] (the last: data size), u8 key size[n], keys;
            a key is the shortest prefix of the page's first word sorting
            after the previous page
  data      pages of --page-entries words in byte order: u16 bit offsets of
            restarts 1.. (every --restart entries, words stored whole), then
            an MSB-first bitstream of entries: bytes shared with the previous
            word, suffix symbols, kind (0: phoneme symbols follow; k: pattern
            k - 1 applied to the rules' prediction)
"""
from __future__ import annotations

import argparse
import hashlib
import heapq
import json
import math
import struct
from collections import Counter, defaultdict
from pathlib import Path

from sano_common import SNL2_HEADER, SNL2_MAGIC, set_manifest_lexicon

LEVELS = ((0, 0), (1, 0), (0, 1), (1, 1), (2, 1), (1, 2), (2, 2), (3, 2), (2, 3), (3, 3))
PAD = 3  # widest context on either side
MAX_CHUNK = 3
MAX_BITS = 16
HEADER = struct.Struct("<4sHH4s8sIHHII")


def read_snl2(path: Path) -> tuple[bytes, str, list[tuple[bytes, bytes]]]:
    """SNL2, or ALX2 (the same layout)."""
    data = path.read_bytes()
    fields = SNL2_HEADER.unpack_from(data)
    if fields[0] not in (SNL2_MAGIC, b"ALX2"):
        raise ValueError(f"{path}: not an SNL2 or ALX2 lexicon")
    block_count, block_offset, blob_offset, language = fields[7], fields[10], fields[11], fields[13]
    u24 = lambda at: int.from_bytes(data[at:at + 3], "little")
    entries = []
    for block in range(block_count):
        cursor, end = blob_offset + u24(block_offset + 3 * block), blob_offset + u24(block_offset + 3 * block + 3)
        previous = b""
        while cursor < end:
            prefix, suffix, tokens = data[cursor:cursor + 3]
            cursor += 3
            word = previous[:prefix] + data[cursor:cursor + suffix]
            cursor += suffix
            entries.append((word, data[cursor:cursor + tokens]))
            cursor += tokens
            previous = word
    return fields[0], language.rstrip(b"\0").decode(), entries


def rule_text(key: str) -> str:
    text = key[key.rfind(":") + 1:]
    return "".join(c.lower() if c < "\x80" else c for c in text)


def align(pairs: list[tuple[tuple[int, ...], bytes]], iterations: int = 4) -> list[list[bytes] | None]:
    """Hard EM: each letter emits 0..MAX_CHUNK phonemes."""
    score: dict = {}
    result: list = []
    for iteration in range(iterations):
        counts, totals, result = Counter(), Counter(), []
        for letters, phonemes in pairs:
            m, k = len(letters), len(phonemes)
            best = [[-math.inf] * (k + 1) for _ in range(m + 1)]
            back = [[0] * (k + 1) for _ in range(m + 1)]
            best[0][0] = 0.0
            for i, letter in enumerate(letters):
                row, nrow, nback = best[i], best[i + 1], back[i + 1]
                for j in range(k + 1):
                    value = row[j]
                    if value == -math.inf:
                        continue
                    for size in range(min(MAX_CHUNK, k - j) + 1):
                        s = value + (score.get((letter, phonemes[j:j + size]), -30.0) if iteration
                                     else -abs(size - 1))
                        if s > nrow[j + size]:
                            nrow[j + size], nback[j + size] = s, size
            if best[m][k] == -math.inf:
                result.append(None)
                continue
            chunks, j = [], k
            for i in range(m, 0, -1):
                size = back[i][j]
                chunks.append(phonemes[j - size:j])
                j -= size
            chunks.reverse()
            result.append(chunks)
            for letter, chunk in zip(letters, chunks):
                counts[letter, chunk] += 1
                totals[letter] += 1
        score = {key: math.log(n / totals[key[0]]) for key, n in counts.items()}
    return result


def context(padded: tuple[int, ...], i: int, left: int, right: int) -> tuple[int, ...]:
    return padded[PAD + i - left:PAD + i + 1 + right]


def learn_rules(aligned, min_gain: int) -> list[dict]:
    counts = [defaultdict(Counter) for _ in LEVELS]
    for letters, chunks in aligned:
        padded = (0,) * PAD + letters + (0,) * PAD
        for i, chunk in enumerate(chunks):
            for level, (left, right) in enumerate(LEVELS):
                counts[level][context(padded, i, left, right)][chunk] += 1
    rules: list[dict] = [{} for _ in LEVELS]
    for level, (left, right) in enumerate(LEVELS):
        for key, chunks in counts[level].items():
            best, n = chunks.most_common(1)[0]
            fallback = None
            for narrow, (l2, r2) in enumerate(LEVELS[:level]):
                if l2 <= left and r2 <= right:
                    fallback = rules[narrow].get(key[left - l2:left + 1 + r2], fallback)
            if level == 0 or (best != fallback and n - chunks[fallback] >= min_gain):
                rules[level][key] = best
    return rules


def predict(rules: list[dict], letters: tuple[int, ...]) -> bytes | None:
    padded = (0,) * PAD + letters + (0,) * PAD
    out = []
    for i in range(len(letters)):
        chunk = None
        for level, (left, right) in enumerate(LEVELS):
            chunk = rules[level].get(context(padded, i, left, right), chunk)
        if chunk is None:
            return None
        out.append(chunk)
    return b"".join(out)


def bpe(strings: list[bytes], merges: int) -> tuple[list[list[int]], list[tuple[int, int]]]:
    sequences = [list(s) for s in strings]
    table: list[tuple[int, int]] = []
    for symbol in range(256, 256 + merges):
        pairs = Counter()
        for s in sequences:
            pairs.update(zip(s, s[1:]))
        if not pairs:
            break
        (a, b), n = pairs.most_common(1)[0]
        if n < 4:  # a merge costs 4 bytes of table
            break
        table.append((a, b))
        for index, s in enumerate(sequences):
            if a not in s:
                continue
            out, j = [], 0
            while j < len(s):
                if j + 1 < len(s) and s[j] == a and s[j + 1] == b:
                    out.append(symbol)
                    j += 2
                else:
                    out.append(s[j])
                    j += 1
            sequences[index] = out
    return sequences, table


def huffman_lengths(counts: list[int]) -> list[int]:
    """Code lengths limited to MAX_BITS (by flattening the counts)."""
    used = [s for s, n in enumerate(counts) if n]
    if len(used) == 1:
        lengths = [0] * len(counts)
        lengths[used[0]] = 1
        return lengths
    while True:
        heap = [(counts[s], s, (s,)) for s in used]
        heapq.heapify(heap)
        lengths = [0] * len(counts)
        while len(heap) > 1:
            a, b = heapq.heappop(heap), heapq.heappop(heap)
            for s in a[2] + b[2]:
                lengths[s] += 1
            heapq.heappush(heap, (a[0] + b[0], min(a[1], b[1]), a[2] + b[2]))
        if max(lengths) <= MAX_BITS:
            return lengths
        counts = [(n + 1) // 2 if n else 0 for n in counts]


def canonical_codes(lengths: list[int]) -> dict[int, tuple[int, int]]:
    codes, code = {}, 0
    for length in range(1, MAX_BITS + 1):
        for symbol, size in enumerate(lengths):
            if size == length:
                codes[symbol] = (code, length)
                code += 1
        code <<= 1
    return codes


class BitWriter:
    def __init__(self):
        self.out, self.value, self.bits = bytearray(), 0, 0

    def write(self, code: tuple[int, int]):
        value, length = code
        self.value = self.value << length | value
        self.bits += length
        while self.bits >= 8:
            self.bits -= 8
            self.out.append(self.value >> self.bits & 0xFF)
        self.value &= (1 << self.bits) - 1

    def finish(self) -> bytes:
        if self.bits:
            self.out.append(self.value << (8 - self.bits) & 0xFF)
        return bytes(self.out)


def common_prefix(a: bytes, b: bytes) -> int:
    n = 0
    while n < min(len(a), len(b)) and a[n] == b[n]:
        n += 1
    return n


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--lexicon", type=Path, required=True, help="SNL2 or ALX2 lexicon")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--marks", help="stress mark ids, default ˈ and ˌ (Piper 120,121; Atom 156,157)")
    parser.add_argument("--manifest", type=Path, action="append", default=[],
                        help="voice manifest.json whose \"lexicon\" section to set (repeatable)")
    parser.add_argument("--min-gain", type=int, default=4)
    parser.add_argument("--rule-budget", type=int, default=32768, help="bytes of rules (runtime RAM)")
    parser.add_argument("--merges", type=int, default=256)
    parser.add_argument("--page-entries", type=int, default=256, help="words per read from the file")
    parser.add_argument("--restart", type=int, default=32, help="words per decode within a page")
    args = parser.parse_args()
    source, language, entries = read_snl2(args.lexicon)
    marks = {int(m) for m in (args.marks or ("156,157" if source == b"ALX2" else "120,121")).split(",")}
    entries.sort()
    words = [(w, rule_text(w.decode("utf-8"))) for w, _ in entries]
    alphabet = sorted({c for w, text in words if not w.startswith(b"@") for c in text})
    if len(alphabet) > 255:
        raise ValueError("more than 255 letters")
    letter = {c: i + 1 for i, c in enumerate(alphabet)}

    # Learn segment rules from words with known letters, stress marks removed.
    spelled = [tuple(letter.get(c, -1) for c in text) for _, text in words]
    stripped = [bytes(t for t in tokens if t not in marks) for _, tokens in entries]
    train = [i for i, (w, text) in enumerate(words) if not w.startswith(b"@") and text and stripped[i]]
    alignment = align([(spelled[i], stripped[i]) for i in train])
    aligned = [(spelled[i], a) for i, a in zip(train, alignment) if a]
    gain = args.min_gain
    while True:
        rules = learn_rules(aligned, gain)
        rule_bytes = sum(len(level) * (left + right + 3) for level, (left, right) in zip(rules, LEVELS))
        if rule_bytes <= args.rule_budget or gain >= 1024:
            break
        gain *= 2
    chunk_ids = {c: i for i, c in enumerate(sorted({c for level in rules for c in level.values()}))}

    # Each entry: a stress pattern over the prediction, or its literal ids.
    pattern_of: list[tuple | None] = []
    for (w, tokens), spelling, plain in zip(entries, spelled, stripped):
        pattern = None
        if spelling and -1 not in spelling and predict(rules, spelling) == plain:
            pattern, j = [], 0
            for t in tokens:
                if t in marks:
                    pattern.append((t, len(plain) - j))
                else:
                    j += 1
            pattern = tuple(pattern)
        pattern_of.append(pattern)
    usage = Counter(p for p in pattern_of if p is not None)
    patterns = sorted(usage, key=lambda p: (-usage[p], p))
    kind_of = {p: k + 1 for k, p in enumerate(patterns)}

    # Pages: prefix-compressed words, then BPE symbols.
    prefixes, suffixes = [], []
    for index, (w, _) in enumerate(words):
        prefix = 0 if index % args.page_entries % args.restart == 0 else common_prefix(w, words[index - 1][0])
        prefixes.append(min(prefix, 255))
        suffixes.append(w[prefixes[-1]:])
    word_symbols, word_merges = bpe(suffixes, args.merges)
    literal = [i for i, p in enumerate(pattern_of) if p is None]
    literal_symbols, phoneme_merges = bpe([entries[i][1] for i in literal], args.merges)
    literal_of = dict(zip(literal, literal_symbols))

    kinds = [0 if p is None else kind_of[p] for p in pattern_of]
    streams = (prefixes, [len(s) for s in word_symbols], [x for s in word_symbols for x in s], kinds,
               [len(s) for s in literal_symbols], [x for s in literal_symbols for x in s])
    sizes = (256, 256, 256 + len(word_merges), 1 + len(patterns), 256, 256 + len(phoneme_merges))
    lengths = []
    for stream, size in zip(streams, sizes):
        counts = [0] * size
        for x in stream:
            counts[x] += 1
        lengths.append(huffman_lengths(counts))
    codes = [canonical_codes(L) for L in lengths]

    data, offsets, keys = bytearray(), [], []
    for start in range(0, len(entries), args.page_entries):
        first = words[start][0]
        previous = words[start - 1][0] if start else b""
        key = next(first[:n] for n in range(len(first) + 1) if first[:n] > previous or not start)
        offsets.append(len(data))
        keys.append(key)
        bits, restarts = BitWriter(), []
        for index in range(start, min(start + args.page_entries, len(entries))):
            if index > start and (index - start) % args.restart == 0:
                restarts.append(len(bits.out) * 8 + bits.bits)
            bits.write(codes[0][prefixes[index]])
            bits.write(codes[1][len(word_symbols[index])])
            for x in word_symbols[index]:
                bits.write(codes[2][x])
            bits.write(codes[3][kinds[index]])
            if not kinds[index]:
                bits.write(codes[4][len(literal_of[index])])
                for x in literal_of[index]:
                    bits.write(codes[5][x])
        if restarts and restarts[-1] > 0xFFFF:
            raise ValueError("page too large for u16 restart offsets; lower --page-entries")
        data += b"".join(struct.pack("<H", r) for r in restarts) + bits.finish()
    offsets.append(len(data))
    directory = struct.pack(f"<{len(offsets)}I", *offsets) + bytes(len(k) for k in keys) + b"".join(keys)

    tables = bytearray(struct.pack("<H", len(alphabet)))
    tables += b"".join(struct.pack("<I", ord(c)) for c in alphabet)
    tables += struct.pack("<H", len(chunk_ids)) + bytes(len(c) for c in chunk_ids) + b"".join(chunk_ids)
    tables += bytes([len(LEVELS)])
    for level, (left, right) in zip(rules, LEVELS):
        tables += struct.pack("<BBI", left, right, len(level))
        for key in sorted(level):
            tables += bytes(key) + struct.pack("<H", chunk_ids[level[key]])
    tables += struct.pack("<H", len(patterns)) + bytes(len(p) for p in patterns)
    tables += b"".join(bytes(mark) for pattern in patterns for mark in pattern)
    for merges in (word_merges, phoneme_merges):
        tables += struct.pack("<H", len(merges)) + b"".join(struct.pack("<HH", a, b) for a, b in merges)
    for L in lengths:
        while L and not L[-1]:
            L = L[:-1]
        tables += struct.pack("<H", len(L)) + bytes(L)
    tables += directory

    data_offset = HEADER.size + len(tables)
    size = data_offset + len(data)
    header = HEADER.pack(b"SNLR", 1, HEADER.size, source, language.encode().ljust(8, b"\0"),
                         len(entries), args.page_entries, args.restart, data_offset, size)
    args.output.write_bytes(header + tables + data)
    rule_count = sum(len(level) for level in rules)
    source_bytes = args.lexicon.read_bytes()
    source_sha = hashlib.sha256(source_bytes).hexdigest()
    for path in args.manifest:
        previous = json.loads(path.read_text(encoding="utf-8")).get("lexicon", {})
        if previous.get("format") == "snlr":
            previous = previous.get("source", {})
        # The source's build details carry over when they describe this file.
        details = {k: v for k, v in previous.items() if k != "file"} if previous.get("sha256") == source_sha else {}
        details.update(format="sanotts_snl2" if source == SNL2_MAGIC else "atom_alx2",
                       size_bytes=len(source_bytes), sha256=source_sha)
        set_manifest_lexicon(path, {
            "file": args.output.name, "format": "snlr", "size_bytes": size,
            "sha256": hashlib.sha256(args.output.read_bytes()).hexdigest(),
            "entries": len(entries), "literal_entries": len(literal),
            "rules": rule_count, "rule_bytes": rule_bytes, "source": details,
        })
    print(f"{args.output}: {size} bytes ({size / args.lexicon.stat().st_size:.0%} of SNL2), "
          f"{len(entries)} words, {len(literal)} literal ({len(literal) / len(entries):.1%}), "
          f"{rule_count} rules ({rule_bytes} bytes, min gain {gain}), {len(patterns)} stress patterns, "
          f"tables {len(tables)} bytes, pages {len(data)} bytes")


if __name__ == "__main__":
    main()
