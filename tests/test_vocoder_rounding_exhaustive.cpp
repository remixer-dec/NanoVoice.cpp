#include "vocoder_quant_math.h"

#include <cstdint>
#include <cstdio>
#include <cstring>

namespace {

#if defined(__GNUC__) || defined(__clang__)
#define INFLECT_TEST_NOINLINE __attribute__((noinline))
#else
#define INFLECT_TEST_NOINLINE
#endif

float float_from_bits(uint32_t bits) {
    float value;
    std::memcpy(&value, &bits, sizeof(value));
    return value;
}

INFLECT_TEST_NOINLINE int reference_round(float value) {
    return inflect::vocoder_quant::round_half_away_from_zero(
        value);
}

INFLECT_TEST_NOINLINE int candidate_round(float value) {
    return inflect::vocoder_quant::
        round_half_away_from_zero_bits_bounded(value);
}

INFLECT_TEST_NOINLINE int add_candidate_round(float value) {
    return inflect::vocoder_quant::
        round_half_away_from_zero_add_bounded(value);
}

bool check_range(uint32_t begin, uint32_t end) {
    for (uint32_t magnitude = begin; magnitude < end; ++magnitude) {
        const float positive = float_from_bits(magnitude);
        const float negative =
            float_from_bits(magnitude | 0x80000000U);
        const int expected_positive =
            reference_round(positive);
        const int expected_negative =
            reference_round(negative);
        const int actual_positive =
            candidate_round(positive);
        const int actual_negative =
            candidate_round(negative);
        const int add_actual_positive =
            add_candidate_round(positive);
        const int add_actual_negative =
            add_candidate_round(negative);
        if (actual_positive != expected_positive ||
            actual_negative != expected_negative ||
            add_actual_positive != expected_positive ||
            add_actual_negative != expected_negative) {
            std::fprintf(
                stderr,
                "rounding mismatch bits=0x%08x "
                "bits_positive=%d add_positive=%d expected=%d "
                "bits_negative=%d add_negative=%d expected=%d\n",
                magnitude,
                actual_positive,
                add_actual_positive,
                expected_positive,
                actual_negative,
                add_actual_negative,
                expected_negative);
            return false;
        }
    }
    return true;
}

} // namespace

int main() {
    // Every binary32 mantissa for exponents covering [0.25, 128).
    const bool passed = check_range(0x3e800000U, 0x43000000U);
    if (passed) {
        std::fprintf(
            stderr,
            "exhaustive bounded rounding parity passed\n");
    }
    return passed ? 0 : 1;
}
