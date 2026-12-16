#!/usr/bin/env python3
"""Compare Sano WAVs with waveform and dependency-free STFT metrics."""

from __future__ import annotations

import argparse
import math
import wave
from pathlib import Path
import struct


def read_wav(path: Path) -> tuple[int, list[float]]:
    with wave.open(str(path), "rb") as source:
        channels = source.getnchannels()
        width = source.getsampwidth()
        rate = source.getframerate()
        frames = source.readframes(source.getnframes())
    if width != 2:
        raise ValueError(f"{path}: expected 16-bit PCM WAV")
    values = struct.unpack("<" + "h" * (len(frames) // 2), frames)
    if channels > 1:
        values = [
            sum(values[index:index + channels]) / channels
            for index in range(0, len(values), channels)
        ]
    scale = 32768.0
    return rate, [value / scale for value in values]


def waveform_metrics(reference: list[float], candidate: list[float]) -> dict[str, float]:
    count = min(len(reference), len(candidate))
    if count == 0:
        return {"samples": 0, "cosine": 0.0, "mae": math.inf, "max_abs": math.inf}
    ref = reference[:count]
    cand = candidate[:count]
    dot = sum(left * right for left, right in zip(ref, cand))
    ref_norm = math.sqrt(sum(value * value for value in ref))
    cand_norm = math.sqrt(sum(value * value for value in cand))
    errors = [abs(left - right) for left, right in zip(ref, cand)]
    return {
        "samples": count,
        "cosine": dot / (ref_norm * cand_norm) if ref_norm and cand_norm else 0.0,
        "mae": sum(errors) / count,
        "max_abs": max(errors),
    }


def fft(values: list[float]) -> list[complex]:
    size = len(values)
    result = [complex(value, 0.0) for value in values]
    j = 0
    for index in range(1, size):
        bit = size >> 1
        while j & bit:
            j ^= bit
            bit >>= 1
        j ^= bit
        if index < j:
            result[index], result[j] = result[j], result[index]
    length = 2
    while length <= size:
        angle = -2.0 * math.pi / length
        step = complex(math.cos(angle), math.sin(angle))
        for start in range(0, size, length):
            factor = 1.0 + 0.0j
            half = length // 2
            for offset in range(half):
                even = result[start + offset]
                odd = factor * result[start + offset + half]
                result[start + offset] = even + odd
                result[start + offset + half] = even - odd
                factor *= step
        length <<= 1
    return result


def spectrogram(values: list[float], size: int, hop: int) -> list[list[float]]:
    window = [0.5 - 0.5 * math.cos(2.0 * math.pi * index / size)
              for index in range(size)]
    frames: list[list[float]] = []
    for start in range(0, len(values) - size + 1, hop):
        bins = fft([values[start + index] * window[index] for index in range(size)])
        frames.append([math.log1p(abs(value)) for value in bins[:size // 2 + 1]])
    return frames


def spectrogram_metrics(reference: list[list[float]], candidate: list[list[float]]) -> dict[str, float]:
    frame_count = min(len(reference), len(candidate))
    if frame_count == 0:
        return {"frames": 0, "cosine": 0.0, "mae": math.inf, "max_abs": math.inf}
    ref = [value for frame in reference[:frame_count] for value in frame]
    cand = [value for frame in candidate[:frame_count] for value in frame]
    dot = sum(left * right for left, right in zip(ref, cand))
    ref_norm = math.sqrt(sum(value * value for value in ref))
    cand_norm = math.sqrt(sum(value * value for value in cand))
    errors = [abs(left - right) for left, right in zip(ref, cand)]
    return {
        "frames": frame_count,
        "cosine": dot / (ref_norm * cand_norm) if ref_norm and cand_norm else 0.0,
        "mae": sum(errors) / len(errors),
        "max_abs": max(errors),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference", type=Path)
    parser.add_argument("candidate", nargs="+", type=Path)
    parser.add_argument("--fft-size", type=int, default=1024)
    parser.add_argument("--hop", type=int, default=256)
    args = parser.parse_args()
    if args.fft_size <= 0 or args.fft_size & (args.fft_size - 1):
        parser.error("--fft-size must be a positive power of two")
    rate, reference = read_wav(args.reference)
    reference_spec = spectrogram(reference, args.fft_size, args.hop)
    print(f"reference={args.reference} rate={rate} frames={len(reference)} seconds={len(reference) / rate:.6f}")
    for path in args.candidate:
        candidate_rate, candidate = read_wav(path)
        if candidate_rate != rate:
            print(f"{path}: sample-rate mismatch reference={rate} candidate={candidate_rate}")
            continue
        wave_metrics = waveform_metrics(reference, candidate)
        spec_metrics = spectrogram_metrics(
            reference_spec,
            spectrogram(candidate, args.fft_size, args.hop),
        )
        print(
            f"{path}: frames={len(candidate)} seconds={len(candidate) / rate:.6f} "
            f"wave_cosine={wave_metrics['cosine']:.6f} wave_mae={wave_metrics['mae']:.6f} "
            f"spec_frames={spec_metrics['frames']} spec_cosine={spec_metrics['cosine']:.6f} "
            f"spec_mae={spec_metrics['mae']:.6f} spec_max={spec_metrics['max_abs']:.6f}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
