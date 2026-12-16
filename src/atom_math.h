#pragma once
#include <algorithm>
#include <cstdint>

namespace inflect {
// expf to about 2 ulp (host-checked) using only float multiply-adds and an
// exponent bit shift. libm expf measured ~600 cycles per call on the ESP32-S3.
inline float atom_exp(float x) {
    x = std::clamp(x, -87.0f, 88.0f);
    const float t = x * 1.44269504f;
    const int n = static_cast<int>(t < 0 ? t - 0.5f : t + 0.5f);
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
    // A builtin bit cast stays a register move; memcpy has compiled to calls.
    return p * __builtin_bit_cast(float, (n + 127) << 23);
}
inline float atom_sigmoid(float x) { return 1.0f / (1.0f + atom_exp(-x)); }
// Round half away from zero, like lround, without a libm call.
inline int32_t atom_round(float x) { return static_cast<int32_t>(x < 0 ? x - 0.5f : x + 0.5f); }
} // namespace inflect
