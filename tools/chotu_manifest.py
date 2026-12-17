#!/usr/bin/env python3
"""Write the release manifest for Chotu GGUFs: provenance, per-file SHA-256
and per-tensor type, shape and SHA-256 of the stored bytes."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("ggufs", type=Path, nargs="+")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    import gguf

    files = {}
    for path in args.ggufs:
        reader = gguf.GGUFReader(str(path))
        fields = {name: field.contents() for name, field in reader.fields.items()
                  if name.startswith("chotu.") and not name.startswith("chotu.pad.")}
        files[path.name] = dict(
            bytes=path.stat().st_size,
            sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
            metadata=fields,
            tensors={t.name: dict(type=t.tensor_type.name, shape=[int(d) for d in t.shape],
                                  sha256=hashlib.sha256(t.data.tobytes()).hexdigest())
                     for t in reader.tensors})
    args.out.write_text(json.dumps(dict(architecture="chotu-tts-v0.3", files=files),
                                   indent=1, ensure_ascii=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
