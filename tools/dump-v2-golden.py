#!/usr/bin/env python3
"""One-shot Inflect-Nano-v2 golden/export generator.

This script is intentionally the only normal workflow that imports the
released PyTorch model. Run it against the released v2 checkout, then use
validate-v2-golden.py and compare-v2-dumps.py without PyTorch.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np

from v2_common import SYMBOL_HASH_HEX, canonical_json, sha256_file


DEFAULT_DETAILED = "Hello, Gwendolyn!"
DEFAULT_CASES = [
    "Wait—really? Yes, absolutely!",
    "Dr. Smith paid $12.50 at 3:05 p.m.",
    "SQLite version 3.46.1 uses three core components.",
    "Saskatchewan fluorescent lights.",
]


class GoldenWriter:
    def __init__(self, root: Path):
        self.root = root
        self.tensors: dict[str, dict[str, object]] = {}

    def tensor(self, name: str, value) -> None:
        import torch

        if isinstance(value, torch.Tensor):
            value = value.detach().cpu().contiguous().numpy()
        array = np.asarray(value)
        if array.dtype.kind == "f":
            array = np.asarray(array, dtype="<f4")
            dtype = "f32"
        elif array.dtype.kind in "iu":
            array = np.asarray(array, dtype="<i4")
            dtype = "i32"
        else:
            raise TypeError(f"unsupported golden tensor dtype for {name}: {array.dtype}")
        path = self.root / f"{name}.{dtype}"
        path.parent.mkdir(parents=True, exist_ok=True)
        array.tofile(path)
        self.tensors[name] = {
            "file": str(path.relative_to(self.root)),
            "dtype": dtype,
            "shape": list(array.shape),
            "count": int(array.size),
            "sha256": sha256_file(path),
        }


def read_revision(root: Path, expected: str | None) -> str:
    try:
        actual = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=root, text=True
        ).strip()
    except (OSError, subprocess.CalledProcessError) as error:
        if expected:
            raise RuntimeError("could not verify --reference-revision") from error
        return ""
    if expected and actual != expected:
        raise RuntimeError(
            f"reference revision mismatch: expected {expected}, got {actual}"
        )
    return actual


def load_reference(reference_root: Path, device: str):
    sys.path.insert(0, str(reference_root))
    from inference import InflectTTS

    return InflectTTS(reference_root, device=device)


def token_data(tts, text: str) -> dict[str, object]:
    from inflect_vits_frontend import run_vits_frontend
    from text import cleaned_text_to_sequence

    front = run_vits_frontend(text)
    unblanked = cleaned_text_to_sequence(front.phoneme_text)
    blanked = [0]
    for token in unblanked:
        blanked.extend((token, 0))
    return {
        "raw_text": text,
        "normalized_text": front.normalized_text,
        "phoneme_text": front.phoneme_text,
        "unblanked": unblanked,
        "blanked": blanked,
    }


def detailed_run(tts, text: str, speed: float, variation: float, seed: int, out: GoldenWriter):
    import torch
    from torch.nn import functional as F
    import commons

    data = token_data(tts, text)
    out.tensor("frontend/unblanked_tokens", data["unblanked"])
    out.tensor("frontend/blanked_tokens", data["blanked"])
    tokens = torch.tensor(data["blanked"], dtype=torch.long, device=tts.device)[None]
    lengths = torch.tensor([tokens.size(1)], dtype=torch.long, device=tts.device)

    model = tts.model
    with torch.inference_mode():
        hidden, mean, logs, token_mask = model.enc_p(tokens, lengths)
        out.tensor("duration/encoder_hidden", hidden)
        out.tensor("duration/prior_mean", mean)
        out.tensor("duration/prior_log_scale", logs)
        out.tensor("duration/token_mask", token_mask)

        log_duration = model.dp(hidden, token_mask)
        durations = torch.ceil(torch.exp(log_duration) * token_mask / speed)
        latent_lengths = torch.clamp_min(torch.sum(durations, [1, 2]), 1).long()
        latent_mask = torch.unsqueeze(
            commons.sequence_mask(latent_lengths, None), 1
        ).to(token_mask.dtype)
        path_mask = torch.unsqueeze(token_mask, 2) * torch.unsqueeze(latent_mask, -1)
        path = commons.generate_path(durations, path_mask)
        expanded_mean = torch.matmul(
            path.squeeze(1), mean.transpose(1, 2)
        ).transpose(1, 2)
        expanded_logs = torch.matmul(
            path.squeeze(1), logs.transpose(1, 2)
        ).transpose(1, 2)
        out.tensor("duration/log_duration", log_duration)
        out.tensor("duration/integer_durations", durations.to(torch.int32))
        out.tensor("duration/latent_lengths", latent_lengths)
        out.tensor("duration/latent_mask", latent_mask)
        out.tensor("duration/alignment_path", path)
        out.tensor("duration/expanded_mean", expanded_mean)
        out.tensor("duration/expanded_log_scale", expanded_logs)

        torch.manual_seed(seed)
        noise = torch.randn_like(expanded_mean)
        latent_prior = expanded_mean + noise * torch.exp(expanded_logs) * variation
        out.tensor("flow/noise", noise)
        out.tensor("flow/latent_prior", latent_prior)

        latent = latent_prior
        for flow_index in reversed(range(len(model.flow.flows))):
            flow = model.flow.flows[flow_index]
            is_coupling = hasattr(flow, "enc") and hasattr(flow, "pre")
            if is_coupling:
                out.tensor(f"flow/block_{flow_index}/input", latent)
            latent = flow(latent, latent_mask, reverse=True)
            if is_coupling:
                out.tensor(f"flow/block_{flow_index}/output", latent)
        out.tensor("flow/latent", latent)

        decoder = model.dec
        x = decoder.conv_pre(latent * latent_mask)
        out.tensor("decoder/pre_convolution", x)
        for stage in range(decoder.num_upsamples):
            x = F.leaky_relu(x, 0.1)
            x = decoder.ups[stage](x)
            out.tensor(f"decoder/upsample_{stage}", x)
            residual_outputs = []
            for branch in range(decoder.num_kernels):
                residual = decoder.resblocks[
                    stage * decoder.num_kernels + branch
                ](x)
                residual_outputs.append(residual)
                out.tensor(f"decoder/stage_{stage}_residual_{branch}", residual)
            x = sum(residual_outputs) / decoder.num_kernels
            out.tensor(f"decoder/stage_{stage}_average", x)
        x = F.leaky_relu(x, 0.01)
        out.tensor("decoder/post_activation", x)
        x = decoder.conv_post(x)
        out.tensor("decoder/final_convolution", x)
        waveform = torch.tanh(x)
        out.tensor("decoder/waveform", waveform)
    return data


def end_to_end_case(tts, text: str, speed: float, variation: float, seed: int):
    data = token_data(tts, text)
    sample_rate, waveform = tts.synthesize(
        text, speed=speed, variation=variation, seed=seed
    )
    return data, sample_rate, waveform


def run_converter(args, output: Path) -> None:
    command = [
        sys.executable,
        str(Path(__file__).with_name("convert_v2.py")),
        "--checkpoint", str(args.checkpoint),
        "--config", str(args.config),
        "--output", str(output),
    ]
    if args.reference_revision:
        command += ["--reference-revision", args.reference_revision]
    if args.checkpoint_sha256:
        command += ["--checkpoint-sha256", args.checkpoint_sha256]
    if args.config_sha256:
        command += ["--config-sha256", args.config_sha256]
    subprocess.run(command, check=True)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference-root", type=Path, required=True)
    parser.add_argument("--reference-revision")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--checkpoint-sha256")
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--config-sha256")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--detailed-text", default=DEFAULT_DETAILED)
    parser.add_argument("--case", action="append", default=[])
    parser.add_argument("--speed", type=float, default=1.0)
    parser.add_argument("--variation", type=float, default=0.667)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args(argv)

    root = args.reference_root.resolve()
    revision = read_revision(root, args.reference_revision)
    checkpoint_hash = sha256_file(args.checkpoint)
    config_hash = sha256_file(args.config)
    if args.checkpoint_sha256 and checkpoint_hash != args.checkpoint_sha256.lower():
        raise SystemExit(
            f"checkpoint hash mismatch: expected {args.checkpoint_sha256}, got {checkpoint_hash}"
        )
    if args.config_sha256 and config_hash != args.config_sha256.lower():
        raise SystemExit(
            f"config hash mismatch: expected {args.config_sha256}, got {config_hash}"
        )
    if args.out.exists() and any(args.out.iterdir()):
        if not args.force:
            raise SystemExit(
                f"refusing to overwrite non-empty immutable golden directory: {args.out}"
            )
        shutil.rmtree(args.out)
    args.out.mkdir(parents=True)

    tts = load_reference(root, args.device)
    writer = GoldenWriter(args.out)
    detailed = detailed_run(
        tts, args.detailed_text, args.speed, args.variation, args.seed, writer
    )
    cases = []
    for case_index, case_text in enumerate(args.case or DEFAULT_CASES):
        data, sample_rate, waveform = end_to_end_case(
            tts, case_text, args.speed, args.variation, args.seed + case_index
        )
        tensor_name = f"cases/{case_index}/waveform"
        writer.tensor(tensor_name, waveform)
        writer.tensor(f"cases/{case_index}/unblanked_tokens", data["unblanked"])
        writer.tensor(f"cases/{case_index}/blanked_tokens", data["blanked"])
        cases.append(
            {
                "index": case_index,
                "raw_text": data["raw_text"],
                "normalized_text": data["normalized_text"],
                "phoneme_text": data["phoneme_text"],
                "speed": args.speed,
                "variation": args.variation,
                "seed": args.seed + case_index,
                "sample_rate": sample_rate,
                "waveform_tensor": tensor_name,
            }
        )

    canonical_gguf = args.out / "inflect_nano_v2_f32.gguf"
    run_converter(args, canonical_gguf)
    manifest = {
        "format": "inflect_v2_golden_manifest_v1",
        "immutable": True,
        "reference_revision": revision,
        "source_hashes": {
            "checkpoint": checkpoint_hash,
            "config": config_hash,
            "frontend": sha256_file(root / "inflect_nano_v2_frontend.py"),
            "vits_frontend": sha256_file(root / "inflect_vits_frontend.py"),
            "symbols": sha256_file(root / "runtime/text/symbols.py"),
        },
        "symbol_count": 178,
        "symbol_hash": SYMBOL_HASH_HEX,
        "checkpoint_tensor_count": 410,
        "deployable_parameter_count": 3_966_721,
        "detailed_case": {
            "raw_text": detailed["raw_text"],
            "normalized_text": detailed["normalized_text"],
            "phoneme_text": detailed["phoneme_text"],
            "speed": args.speed,
            "variation": args.variation,
            "seed": args.seed,
        },
        "cases": cases,
        "tensors": writer.tensors,
        "canonical_gguf": {
            "file": canonical_gguf.name,
            "sha256": sha256_file(canonical_gguf),
        },
    }
    (args.out / "manifest.json").write_bytes(canonical_json(manifest))
    print(f"wrote immutable v2 golden bundle to {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
