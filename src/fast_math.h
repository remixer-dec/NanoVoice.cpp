#pragma once
#include <algorithm>
#include <cstdint>

namespace inflect {
// Hot-loop helpers are forced inline: out-of-line calls pass their four
// lanes through the stack, and GCC kept several of them out of line.
#define INFLECT_HOT inline __attribute__((always_inline))

// A float's bits to and from an integer register. On the S3, GCC moved bit
// casts through the stack (a store and a dependent load); rfr and wfr move
// between the register files in one instruction.
INFLECT_HOT uint32_t float_bits(float x) {
#if defined(__XTENSA__) && defined(__XTENSA_HARD_FLOAT__)
    uint32_t bits;
    asm("rfr %0, %1" : "=a"(bits) : "f"(x));
    return bits;
#else
    return __builtin_bit_cast(uint32_t, x);
#endif
}
INFLECT_HOT float bits_float(uint32_t bits) {
#if defined(__XTENSA__) && defined(__XTENSA_HARD_FLOAT__)
    float x;
    asm("wfr %0, %1" : "=f"(x) : "a"(bits));
    return x;
#else
    return __builtin_bit_cast(float, bits);
#endif
}

// expf to about 2 ulp (host-checked) using only float multiply-adds and an
// exponent bit shift. libm expf measured ~600 cycles per call on the ESP32-S3.
// Written without branches (conditional moves), like the four-lane version below.
INFLECT_HOT float fast_exp(float x) {
    x = x < -87.0f ? -87.0f : x;
    x = x > 88.0f ? 88.0f : x;
    const float t = x * 1.44269504f;
    const int n = static_cast<int>(t + (t < 0 ? -0.5f : 0.5f)); // round half away
    // Cody-Waite reduction with ln(2) split into exact high and low parts.
    const float r = (x - n * 0.693145752f) - n * 1.42860677e-6f;
    // Taylor series to r^6; |r| <= ln(2)/2 bounds the error near 1e-7.
    float p = 1.0f / 720;
    p = p * r + 1.0f / 120;
    p = p * r + 1.0f / 24;
    p = p * r + 1.0f / 6;
    p = p * r + 0.5f;
    p = p * r + 1.0f;
    p = p * r + 1.0f;
    return p * bits_float(static_cast<uint32_t>(n + 127) << 23);
}
INFLECT_HOT float fast_sigmoid(float x) { return 1.0f / (1.0f + fast_exp(-x)); }
// sinf and cosf for |x| < 6400 to about 1e-7 absolute, with float
// multiply-adds only (libm calls cost hundreds of cycles on the ESP32-S3).
INFLECT_HOT void fast_sincos(float x, float& sine, float& cosine) {
    const float t = x * 0.636619772f; // 2/pi
    const int n = static_cast<int>(t < 0 ? t - 0.5f : t + 0.5f);
    // Cody-Waite reduction: pi/2 in three parts; n times the first two is exact.
    const float r = ((x - n * 1.5703125f) - n * 4.838705062866211e-4f) + n * 4.371138828673793e-8f;
    // Taylor series on |r| <= pi/4, to r^9 and r^10.
    const float r2 = r * r;
    float sp = -1.0f / 362880;
    sp = sp * r2 + 1.0f / 5040;
    sp = sp * r2 - 1.0f / 120;
    sp = sp * r2 + 1.0f / 6;
    sp = r - r * r2 * sp;
    float cp = -1.0f / 3628800;
    cp = cp * r2 + 1.0f / 40320;
    cp = cp * r2 - 1.0f / 720;
    cp = cp * r2 + 1.0f / 24;
    cp = cp * r2 - 0.5f;
    cp = cp * r2 + 1.0f;
    // Quadrant n & 3 with conditional moves: odd quadrants swap sine and
    // cosine; the sine is negative in quadrants 2 and 3, the cosine in 1 and
    // 2. Negation flips only the sign bit, as an XOR would.
    const bool odd = n & 1;
    const float s = odd ? cp : sp, c = odd ? sp : cp;
    sine = n & 2 ? -s : s;
    cosine = (n + 1) & 2 ? -c : c;
}
INFLECT_HOT float fast_cos(float x) { float s, c; fast_sincos(x, s, c); return c; }
// Four-lane versions for hot loops, with results identical to the scalar
// functions. The S3 waits several cycles for each float result and GCC has
// no pipeline model for it, so code runs in source order: each step is done
// for four independent values before the next, filling those waits.
#define FOUR_LANES _Pragma("GCC unroll 4") for (int l = 0; l < 4; ++l)
INFLECT_HOT void fast_exp4(const float* __restrict in, float* __restrict out) {
    float x[4], t[4], r[4], p[4];
    int n[4];
    FOUR_LANES x[l] = in[l] < -87.0f ? -87.0f : in[l];
    FOUR_LANES x[l] = x[l] > 88.0f ? 88.0f : x[l];
    FOUR_LANES t[l] = x[l] * 1.44269504f;
    FOUR_LANES n[l] = static_cast<int>(t[l] + (t[l] < 0 ? -0.5f : 0.5f));
    FOUR_LANES r[l] = x[l] - n[l] * 0.693145752f;
    FOUR_LANES r[l] = r[l] - n[l] * 1.42860677e-6f;
    FOUR_LANES p[l] = 1.0f / 720 * r[l] + 1.0f / 120;
    FOUR_LANES p[l] = p[l] * r[l] + 1.0f / 24;
    FOUR_LANES p[l] = p[l] * r[l] + 1.0f / 6;
    FOUR_LANES p[l] = p[l] * r[l] + 0.5f;
    FOUR_LANES p[l] = p[l] * r[l] + 1.0f;
    FOUR_LANES p[l] = p[l] * r[l] + 1.0f;
    FOUR_LANES out[l] = p[l] * bits_float(static_cast<uint32_t>(n[l] + 127) << 23);
}
INFLECT_HOT void fast_sincos4(const float* __restrict in, float* __restrict sine, float* __restrict cosine) {
    float t[4], r[4], r2[4], sp[4], cp[4];
    int n[4];
    FOUR_LANES t[l] = in[l] * 0.636619772f;
    FOUR_LANES n[l] = static_cast<int>(t[l] + (t[l] < 0 ? -0.5f : 0.5f));
    FOUR_LANES r[l] = in[l] - n[l] * 1.5703125f;
    FOUR_LANES r[l] = r[l] - n[l] * 4.838705062866211e-4f;
    FOUR_LANES r[l] = r[l] + n[l] * 4.371138828673793e-8f;
    FOUR_LANES r2[l] = r[l] * r[l];
    FOUR_LANES sp[l] = -1.0f / 362880 * r2[l] + 1.0f / 5040;
    FOUR_LANES cp[l] = -1.0f / 3628800 * r2[l] + 1.0f / 40320;
    FOUR_LANES sp[l] = sp[l] * r2[l] - 1.0f / 120;
    FOUR_LANES cp[l] = cp[l] * r2[l] - 1.0f / 720;
    FOUR_LANES sp[l] = sp[l] * r2[l] + 1.0f / 6;
    FOUR_LANES cp[l] = cp[l] * r2[l] + 1.0f / 24;
    FOUR_LANES sp[l] = r[l] - r[l] * r2[l] * sp[l];
    FOUR_LANES cp[l] = cp[l] * r2[l] - 0.5f;
    FOUR_LANES cp[l] = cp[l] * r2[l] + 1.0f;
    FOUR_LANES {
        const bool odd = n[l] & 1;
        const float s = odd ? cp[l] : sp[l], c = odd ? sp[l] : cp[l];
        sine[l] = n[l] & 2 ? -s : s;
        cosine[l] = (n[l] + 1) & 2 ? -c : c;
    }
}
// 1 / d for four positive normal d, within about an ulp: a bit-trick
// estimate and three Newton steps. A float division costs ~70 cycles on the
// S3 and does not overlap with other work.
INFLECT_HOT void fast_reciprocal4(const float* __restrict d, float* __restrict q) {
    FOUR_LANES q[l] = bits_float(0x7EF311C7u - float_bits(d[l]));
    _Pragma("GCC unroll 3") // a loop kept the lanes on the stack
    for (int step = 0; step < 3; ++step) {
        float e[4];
        FOUR_LANES e[l] = 2.0f - d[l] * q[l];
        FOUR_LANES q[l] = q[l] * e[l];
    }
}

// Round half away from zero, like lround, without a libm call.
inline int32_t fast_round(float x) { return static_cast<int32_t>(x < 0 ? x - 0.5f : x + 0.5f); }
} // namespace inflect
