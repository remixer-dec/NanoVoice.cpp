#!/usr/bin/env python3
"""Validate an immutable v2 golden directory without importing PyTorch."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from v2_common import SYMBOL_HASH_HEX, sha256_file


REQUIRED_TENSORS = {
    "frontend/unblanked_tokens",
    "frontend/blanked_tokens",
    "duration/encoder_hidden",
    "duration/prior_mean",
    "duration/prior_log_scale",
    "duration/token_mask",
    "duration/log_duration",
    "duration/integer_durations",
    "duration/expanded_mean",
    "duration/expanded_log_scale",
    "duration/latent_mask",
    "flow/noise",
    "flow/latent_prior",
    "flow/latent",
    "decoder/pre_convolution",
    "decoder/waveform",
}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("golden", type=Path)
    args = parser.parse_args(argv)
    root = args.golden.resolve()
    manifest_path = root / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("format") != "inflect_v2_golden_manifest_v1":
        raise SystemExit("unsupported golden manifest format")
    if manifest.get("symbol_hash") != SYMBOL_HASH_HEX:
        raise SystemExit("golden symbol-table hash does not match runtime contract")
    if manifest.get("checkpoint_tensor_count") != 410:
        raise SystemExit("golden checkpoint tensor count is not 410")
    if manifest.get("deployable_parameter_count") != 3_966_721:
        raise SystemExit("golden deployed parameter count is not 3,966,721")
    tensors = manifest.get("tensors", {})
    missing = sorted(REQUIRED_TENSORS - tensors.keys())
    if missing:
        raise SystemExit(f"golden manifest is missing tensors: {', '.join(missing)}")
    for name, record in tensors.items():
        path = root / record["file"]
        if not path.is_file():
            raise SystemExit(f"missing tensor payload for {name}: {path}")
        item_size = {"f32": 4, "i32": 4}.get(record["dtype"])
        if item_size is None:
            raise SystemExit(f"unsupported dtype for {name}: {record['dtype']}")
        if path.stat().st_size != record["count"] * item_size:
            raise SystemExit(f"size/count mismatch for {name}")
        if sha256_file(path) != record["sha256"]:
            raise SystemExit(f"hash mismatch for {name}")
    gguf = root / manifest["canonical_gguf"]["file"]
    if sha256_file(gguf) != manifest["canonical_gguf"]["sha256"]:
        raise SystemExit("canonical GGUF hash mismatch")
    print(
        f"valid Inflect v2 golden bundle: {len(tensors)} tensors, "
        f"revision {manifest['reference_revision']}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
