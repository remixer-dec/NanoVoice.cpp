#!/usr/bin/env python3
"""Host-only, lossless F32 conversion of the pinned Inflect-Atom-v3 export."""
from __future__ import annotations

import argparse
import hashlib
from pathlib import Path

from atom_common import (ARCHITECTURE, CHECKPOINT_SHA256, FIXED_CONFIG,
                         REFERENCE_REVISION, VOCAB_SHA256, load_reference,
                         sha256_file, write_json)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference-root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    import gguf
    import numpy as np

    _, payload, _ = load_reference(args.reference_root)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    writer = gguf.GGUFWriter(str(args.out), ARCHITECTURE)
    writer.add_uint32("atom.layout_version", 1)
    writer.add_uint32("atom.parameter_count", 157190)
    writer.add_uint32("atom.tensor_count", len(payload["state"]))
    writer.add_string("atom.reference_revision", REFERENCE_REVISION)
    writer.add_string("atom.checkpoint_sha256", CHECKPOINT_SHA256)
    writer.add_string("atom.vocab_sha256", VOCAB_SHA256)
    for name, value in FIXED_CONFIG.items():
        writer.add_uint32("atom." + name, value)
    writer.add_uint32("atom.max_frames", payload["config"]["max_frames"])
    manifest = {}
    for name, tensor in sorted(payload["state"].items()):
        array = np.asarray(tensor.detach().cpu().numpy(), dtype="<f4", order="C")
        digest = hashlib.sha256(array.tobytes()).hexdigest()
        # GGML scalars have one dimension of length 1. All other shapes and
        # PyTorch contiguous storage bytes are preserved without transposition.
        writer.add_tensor(name, array.reshape(1) if array.ndim == 0 else array)
        manifest[name] = dict(shape=list(array.shape), dtype="f32", count=array.size,
                              sha256=digest)
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()
    write_json(args.out.with_suffix(".manifest.json"), dict(
        architecture=ARCHITECTURE, layout_version=1,
        reference_revision=REFERENCE_REVISION, checkpoint_sha256=CHECKPOINT_SHA256,
        vocab_sha256=VOCAB_SHA256, gguf_sha256=sha256_file(args.out),
        parameter_count=157190, tensor_count=len(manifest), tensors=manifest))
    print(f"Wrote {args.out}: {len(manifest)} F32 tensors (no quantization)")


if __name__ == "__main__":
    main()
