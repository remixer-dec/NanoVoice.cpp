#!/usr/bin/env python3
"""Compare TTS outputs against reference WAVs with the metrics of the Chotu
model card: MCD, Mel80 L1, F0 RMSE, F0 correlation, dynamic range, and
optionally UTMOS (--utmos).

Every candidate directory holds WAVs with the same names as REFERENCE (e.g.
F32 outputs). Frames are aligned with DTW on log-mel, so duration changes do
not count as spectral error. numpy only; --utmos also needs torch and
downloads the tarepan/SpeechMOS v1.2.0 UTMOS22 predictor.

Definitions (24 kHz, 1024-point STFT, 10 ms hop):
- Mel80 L1: mean |ln mel power - ln mel power_ref| over 80 bands (0-12
  kHz), both floored 80 dB below the reference peak.
- MCD: 10/ln10 * sqrt(2 * sum_d (c_d - c_ref,d)^2), d = 1..24, with c the
  real cepstrum of the log mel amplitude.
- F0: YIN (threshold 0.25), 60-500 Hz; RMSE and Pearson correlation over
  frames voiced in both (files with fewer than 10 such frames are skipped).
- Dynamic range: loudest frame minus quietest frame RMS, in dB.
"""
from __future__ import annotations

import argparse
import wave
from pathlib import Path

import numpy as np

RATE, FFT, HOP, MELS = 24000, 1024, 240, 80


def read_wav(path):
    with wave.open(str(path)) as f:
        assert f.getframerate() == RATE and f.getsampwidth() == 2, path
        x = np.frombuffer(f.readframes(f.getnframes()), np.int16).astype(np.float64) / 32768
        return x.reshape(-1, f.getnchannels()).mean(axis=1)


def frames(x, size):
    x = np.pad(x, (size // 2, size // 2))
    count = 1 + (len(x) - size) // HOP
    return np.lib.stride_tricks.as_strided(x, (count, size), (x.strides[0] * HOP, x.strides[0]))


def mel_bank():
    mel = lambda f: 2595 * np.log10(1 + f / 700)
    points = 700 * (10 ** (np.linspace(0, mel(RATE / 2), MELS + 2) / 2595) - 1)
    bins = np.fft.rfftfreq(FFT, 1 / RATE)
    bank = np.zeros((MELS, len(bins)))
    for m in range(MELS):
        lo, mid, hi = points[m:m + 3]
        bank[m] = np.clip(np.minimum((bins - lo) / (mid - lo), (hi - bins) / (hi - mid)), 0, None)
    return bank


BANK = mel_bank()


def mel_power(x):
    spectrum = np.abs(np.fft.rfft(frames(x, FFT) * np.hanning(FFT), axis=1)) ** 2
    return spectrum @ BANK.T


def cepstra(logmel, order=24):
    n = np.arange(MELS)
    # Real cepstrum of the (mel-warped) log spectrum: c_d = mean_m L_m cos(pi d (m + 1/2) / M).
    basis = np.cos(np.pi * np.outer(np.arange(1, order + 1), 2 * n + 1) / (2 * MELS)) / MELS
    return logmel @ basis.T


def dtw(a, b):
    """Path (i, j) minimizing the summed L1 distance between rows of a and b."""
    cost = np.abs(a[:, None, :] - b[None, :, :]).mean(axis=2)
    total = np.full((len(a) + 1, len(b) + 1), np.inf)
    total[0, 0] = 0
    for i in range(1, len(a) + 1):
        # total[i, j] = cost + min(diagonal, up, left); "left" runs along the
        # row, solved with prefix sums: min_k (step[k] - S[k]) + S[j].
        step = cost[i - 1] + np.minimum(total[i - 1, :-1], total[i - 1, 1:])
        prefix = np.concatenate([[0], np.cumsum(cost[i - 1])])
        total[i, 1:] = np.minimum.accumulate(step - prefix[:-1]) + prefix[:-1]
    path, i, j = [], len(a), len(b)
    while i > 0 and j > 0:
        path.append((i - 1, j - 1))
        moves = (total[i - 1, j - 1], total[i - 1, j], total[i, j - 1])
        i, j = ((i - 1, j - 1), (i - 1, j), (i, j - 1))[int(np.argmin(moves))]
    return np.array(path[::-1])


def yin(x, fmin=60, fmax=500, threshold=0.25):
    window = 1024
    f = frames(x, window)
    lags = np.arange(RATE // fmax, RATE // fmin)
    spectrum = np.fft.rfft(f, 2 * window, axis=1)
    acf = np.fft.irfft(spectrum * spectrum.conj(), axis=1)[:, :window]
    # d(tau) = sum_{j < window - tau} (x_j - x_{j + tau})^2 from prefix energies.
    energy = np.concatenate([np.zeros((len(f), 1)), np.cumsum(f ** 2, axis=1)], axis=1)
    tau = np.arange(window)
    diff = energy[:, window - tau] + energy[:, -1:] - energy[:, tau] - 2 * acf
    diff[:, 0] = 0
    cmnd = diff[:, 1:] * np.arange(1, window) / np.maximum(np.cumsum(diff[:, 1:], axis=1), 1e-12)
    cmnd = np.concatenate([np.ones((len(f), 1)), cmnd], axis=1)[:, lags]
    below = cmnd < threshold
    first = np.where(below.any(axis=1), below.argmax(axis=1), cmnd.argmin(axis=1))
    # Walk to the local minimum after the first crossing.
    for k in range(len(first)):
        while first[k] + 1 < len(lags) and cmnd[k, first[k] + 1] < cmnd[k, first[k]]:
            first[k] += 1
    rms = np.sqrt((f ** 2).mean(axis=1))
    voiced = (cmnd[np.arange(len(f)), first] < threshold) & (rms > 0.01 * rms.max())
    return np.where(voiced, RATE / lags[first], 0)


def dynamic_range(x):
    rms = np.sqrt((frames(x, FFT) ** 2).mean(axis=1))
    rms = rms[rms > 0]
    return 20 * np.log10(rms.max() / rms.min())


def compare(ref, cand):
    # Both floored 80 dB below the reference peak, so near-silence does not
    # dominate. Mel L1 uses log power, MCD log amplitude (its usual scale).
    a, b = mel_power(ref), mel_power(cand)
    floor = a.max() * 1e-8
    a, b = np.log(np.maximum(a, floor)), np.log(np.maximum(b, floor))
    path = dtw(a, b)
    ia, ib = path[:, 0], path[:, 1]
    mel_l1 = np.abs(a[ia] - b[ib]).mean()
    diff = cepstra(a / 2)[ia] - cepstra(b / 2)[ib]
    mcd = (10 / np.log(10) * np.sqrt(2 * (diff ** 2).sum(axis=1))).mean()
    fa, fb = yin(ref), yin(cand)
    n = min(len(fa), len(a)), min(len(fb), len(b))
    keep = (ia < n[0]) & (ib < n[1])
    pa, pb = fa[ia[keep]], fb[ib[keep]]
    voiced = (pa > 0) & (pb > 0)
    if voiced.sum() < 10:
        return mcd, mel_l1, np.nan, np.nan
    rmse = np.sqrt(((pa[voiced] - pb[voiced]) ** 2).mean())
    corr = np.corrcoef(pa[voiced], pb[voiced])[0, 1]
    return mcd, mel_l1, rmse, corr


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("reference", type=Path)
    parser.add_argument("candidates", type=Path, nargs="*")
    parser.add_argument("--utmos", action="store_true", help="also score UTMOS22 (torch + download)")
    args = parser.parse_args()
    predictor = None
    if args.utmos:
        import torch
        predictor = torch.hub.load("tarepan/SpeechMOS:v1.2.0", "utmos22_strong", trust_repo=True)

    def utmos(x):
        import torch
        with torch.no_grad():
            return float(predictor(torch.from_numpy(x).float()[None], RATE))

    names = sorted(p.name for p in args.reference.glob("*.wav"))
    print(f"{'':16} {'UTMOS':>12} {'MCD':>8} {'Mel80 L1':>9} {'F0 RMSE':>9} {'F0 Corr':>8} {'Dyn range':>10}")
    for directory in [args.reference, *args.candidates]:
        rows, scores, ranges = [], [], []
        for name in names:
            cand = read_wav(directory / name)
            ranges.append(dynamic_range(cand))
            if predictor:
                scores.append(utmos(cand))
            if directory != args.reference:
                rows.append(compare(read_wav(args.reference / name), cand))
        mos = f"{np.mean(scores):.3f}" if scores else "-"
        if scores:
            mos += f" ({min(scores):.2f}-{max(scores):.2f})"
        if rows:
            mcd, l1, rmse, corr = np.nanmean(rows, axis=0)
            metrics = f"{mcd:6.2f} dB {l1:9.3f} {rmse:6.2f} Hz {corr:8.3f}"
        else:
            metrics = f"{'(reference)':>38}"
        print(f"{directory.name:16} {mos:>12} {metrics} {np.mean(ranges):7.2f} dB")


if __name__ == "__main__":
    main()
