"""Output-aware refinement of GGML Q4_0 / Q2_K weights (GPTQ/GSQ-style).

A matrix W [out, width] sees inputs x with second moment C = E[x x^T]. The
error its quantized copy adds to each output row is (w - q) C (w - q)^T, so
instead of rounding every weight to its nearest grid value we search the
grid for the assignment that minimizes that error. Starting from GGML's own
(importance-weighted) quantization, coordinate descent tries:

- code shifts: each weight may move to another level of its block's grid;
- scale shifts: a Q4_0 block scale is refit in closed form (F16), a Q2_K
  sub-block's 4-bit scale and min may move by one step.

Rows are independent in the loss, so a column of codes is updated for every
row at once. Blocks that could share a row are never updated together.

The output stays bit-compatible GGML data: only the choice of codes and
scales changes. `positions[r, c]` maps logical element (r, c) to its index
in the block stream (padded rows, or flat Q2_K runs).
"""
from __future__ import annotations

import numpy as np

F16_BYTES = 2


def _f16(values):
    return np.asarray(values, dtype=np.float32).astype(np.float16).astype(np.float32)


# ── Block codecs (layouts as in ggml-common.h) ──

def decode_q4_0(raw):
    blocks = raw.reshape(-1, 18)
    d = blocks[:, :2].copy().view(np.float16).astype(np.float32)[:, 0]
    qs = blocks[:, 2:]
    q = np.concatenate([qs & 0xF, qs >> 4], axis=1).astype(np.int32)  # x[j], x[j + 16]
    return d, q.reshape(-1)


def encode_q4_0(d, q):
    q = q.reshape(-1, 32).astype(np.uint8)
    blocks = np.empty((len(q), 18), np.uint8)
    blocks[:, :2] = d.astype(np.float16).reshape(-1, 1).view(np.uint8)
    blocks[:, 2:] = q[:, :16] | (q[:, 16:] << 4)
    return blocks.reshape(-1)


def decode_q2_k(raw):
    blocks = raw.reshape(-1, 84)
    scales, qs = blocks[:, :16], blocks[:, 16:80]
    dm = blocks[:, 80:84].copy().view(np.float16).astype(np.float32)
    # Element 128h + 32s + l is 2 bits at shift 2s of qs[32h + l].
    shifts = np.array([0, 2, 4, 6], np.uint8)
    q = (qs.reshape(-1, 2, 1, 32) >> shifts.reshape(1, 1, 4, 1)) & 3
    return dm[:, 0], dm[:, 1], (scales & 0xF).astype(np.int32), (scales >> 4).astype(np.int32), \
        q.reshape(-1).astype(np.int32)


def encode_q2_k(d, dmin, sc, m, q):
    q = q.reshape(-1, 2, 4, 32).astype(np.uint8)
    blocks = np.empty((len(d), 84), np.uint8)
    blocks[:, :16] = (sc | (m << 4)).astype(np.uint8)
    blocks[:, 16:80] = (q[:, :, 0] | (q[:, :, 1] << 2) | (q[:, :, 2] << 4) | (q[:, :, 3] << 6)).reshape(-1, 64)
    blocks[:, 80:84] = np.stack([d, dmin], axis=1).astype(np.float16).view(np.uint8)
    return blocks.reshape(-1)


# ── Grids: value = step * code + offset per element ──

class Q40:
    levels = 16

    def __init__(self, raw):
        self.d, self.q = decode_q4_0(raw)

    def step(self, p):
        return self.d[p // 32]

    def value(self, p):
        return (self.q[p] - 8) * self.d[p // 32]

    def encode(self):
        return encode_q4_0(self.d, self.q)


class Q2K:
    levels = 4

    def __init__(self, raw):
        self.d, self.dmin, self.sc, self.m, self.q = decode_q2_k(raw)
        self.sc, self.m = self.sc.reshape(-1), self.m.reshape(-1)

    def step(self, p):
        return self.d[p // 256] * self.sc[p // 16]

    def value(self, p):
        return self.q[p] * self.step(p) - self.dmin[p // 256] * self.m[p // 16]

    def encode(self):
        return encode_q2_k(self.d, self.dmin, self.sc.reshape(-1, 16), self.m.reshape(-1, 16), self.q)


def dequantize(kind, raw, positions):
    grid = (Q40 if kind == "q4_0" else Q2K)(raw)
    return grid.value(positions)


def refine(kind, raw, w, cov, positions, passes=6):
    """Returns refined raw blocks; `w` [out, width] float, `cov` [width, width]."""
    grid = (Q40 if kind == "q4_0" else Q2K)(raw)
    w = w.astype(np.float64)
    out, width = w.shape
    rows = np.arange(out)
    error = w - grid.value(positions)
    grad = error @ cov
    diag = np.diag(cov)
    shifts = [s for s in range(-3, 4) if s] if kind == "q2_k" else [-2, -1, 1, 2]

    def loss():
        return float(np.einsum("rc,rc->", error, grad))

    start = loss()
    for _ in range(passes):
        before = loss()
        # Code moves, one column (all rows) at a time.
        for c in range(width):
            p = positions[:, c]
            code, step = grid.q[p], grid.step(p).astype(np.float64)
            best, best_shift = np.zeros(out), np.zeros(out, np.int32)
            for s in shifts:
                ok = (code + s >= 0) & (code + s < grid.levels)
                delta = s * step
                change = -2 * delta * grad[:, c] + delta * delta * diag[c]
                better = ok & (change < best)
                best = np.where(better, change, best)
                best_shift = np.where(better, s, best_shift)
            moved = best_shift != 0
            if moved.any():
                delta = best_shift * step
                grid.q[p] += best_shift
                error[:, c] -= delta
                grad -= np.outer(delta, cov[c])
        # Scale moves.
        if kind == "q4_0":
            _refit_q4_0(grid, error, grad, cov, positions)
        else:
            _shift_q2_k(grid, w, error, grad, cov, positions)
        if loss() > before * (1 - 1e-4):
            break
    return grid.encode(), start, loss()


def _refit_q4_0(grid, error, grad, cov, positions):
    # Block b of every row at once (rows are independent): least-squares scale
    # change t along the block's codes c, rounded to F16, kept if it helps.
    out, width = error.shape
    for c0 in range(0, width, 32):
        cols = np.arange(c0, min(width, c0 + 32))
        p = positions[:, cols]
        blocks = p[:, 0] // 32
        codes = (grid.q[p] - 8).astype(np.float64)
        sub = cov[np.ix_(cols, cols)]
        num = np.einsum("rc,rc->r", codes, grad[:, cols])
        den = np.einsum("rc,cd,rd->r", codes, sub, codes)
        old = grid.d[blocks].astype(np.float64)
        new = _f16(old + np.divide(num, den, out=np.zeros_like(num), where=den > 0)).astype(np.float64)
        delta = (new - old)[:, None] * codes
        change = -2 * np.einsum("rc,rc->r", delta, grad[:, cols]) + np.einsum("rc,cd,rd->r", delta, sub, delta)
        keep = change < 0
        if keep.any():
            grid.d[blocks[keep]] = new[keep]
            error[np.ix_(keep, cols)] -= delta[keep]
            grad[keep] -= delta[keep] @ cov[cols]


def _shift_q2_k(grid, w, error, grad, cov, positions):
    # Sub-block scale/min moves by +-1. Sub-blocks of one colour are at least
    # a row apart, so they never share a row and are updated together.
    out, width = error.shape
    total = out * width
    row_of = np.full(len(grid.q), -1)
    col_of = np.full(len(grid.q), 0)
    row_of[positions.reshape(-1)] = np.repeat(np.arange(out), width)
    col_of[positions.reshape(-1)] = np.tile(np.arange(width), out)
    subs = len(grid.sc)
    colours = -(-width // 16) + 1
    for colour in range(colours):
        s = np.arange(colour, subs, colours)
        p = s[:, None] * 16 + np.arange(16)
        r, c = row_of[p], col_of[p]
        real = r >= 0
        rr, cc = np.where(real, r, 0), np.where(real, c, 0)
        g = np.where(real, grad[rr, cc], 0)
        same = (r[:, :, None] == r[:, None, :]) & real[:, :, None] & real[:, None, :]
        quad = np.where(same, cov[cc[:, :, None], cc[:, None, :]], 0)
        d, dmin = grid.d[s // 16].astype(np.float64), grid.dmin[s // 16].astype(np.float64)
        q = grid.q[p].astype(np.float64)
        best, best_delta, best_move = np.zeros(len(s)), np.zeros((len(s), 16)), np.zeros((len(s), 2), np.int32)
        for move in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            sc, m = grid.sc[s] + move[0], grid.m[s] + move[1]
            ok = (sc >= 0) & (sc < 16) & (m >= 0) & (m < 16)
            delta = (move[0] * d)[:, None] * q - (move[1] * dmin)[:, None]
            delta = np.where(real, delta, 0)
            change = -2 * np.einsum("sk,sk->s", delta, g) + np.einsum("sk,skl,sl->s", delta, quad, delta)
            better = ok & (change < best)
            best = np.where(better, change, best)
            best_delta[better] = delta[better]
            best_move[better] = move
        moved = np.flatnonzero(best < 0)
        if not len(moved):
            continue
        grid.sc[s[moved]] += best_move[moved, 0]
        grid.m[s[moved]] += best_move[moved, 1]
        hit = real[moved]
        np.add.at(error, (r[moved][hit], c[moved][hit]), -best_delta[moved][hit])
        touched = np.unique(r[moved][hit])
        grad[touched] = error[touched] @ cov
