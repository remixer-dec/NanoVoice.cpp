#include "vocoder_quant_math.h"

#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <random>

namespace {

int failures = 0;

void check_equal(float value) {
    const int8_t expected =
        static_cast<int8_t>(std::round(value));
    const int8_t actual =
        inflect::vocoder_quant::round_s8(value);
    const int bit_rounded =
        inflect::vocoder_quant::
            round_half_away_from_zero_bits_bounded(value);
    if (actual != expected || bit_rounded != expected) {
        std::fprintf(
            stderr,
            "FAIL: round_s8(%a) expected=%d actual=%d bits=%d\n",
            static_cast<double>(value),
            static_cast<int>(expected),
            static_cast<int>(actual),
            bit_rounded);
        ++failures;
    }
}

float scalar_absolute_max_32(const float* values) {
    float maximum = 0.0f;
    for (int index = 0; index < 32; ++index) {
        maximum = std::max(
            maximum, std::fabs(values[index]));
    }
    return maximum;
}

void check_block_quantization(const std::array<float, 32>& values) {
    const float expected_max =
        scalar_absolute_max_32(values.data());
    const float actual_max =
        inflect::vocoder_quant::absolute_max_32(values.data());
    const float bits_max = inflect::vocoder_quant::absolute_max_bits_32(values.data());
    if (std::memcmp(&expected_max, &bits_max, sizeof(bits_max)) != 0) {
        std::fprintf(stderr, "FAIL: integer magnitude reduction\n");
        ++failures;
    }
    if (std::memcmp(
            &expected_max, &actual_max, sizeof(expected_max)) != 0) {
        std::fprintf(
            stderr,
            "FAIL: absolute_max_32 expected=%a actual=%a\n",
            static_cast<double>(expected_max),
            static_cast<double>(actual_max));
        ++failures;
    }

    const float scale = expected_max / 127.0f;
    const float inverse =
        scale != 0.0f ? 1.0f / scale : 0.0f;
    std::array<int8_t, 32> expected{};
    std::array<int8_t, 32> actual{};
    std::array<int8_t, 32> actual_bits{};
    for (int index = 0; index < 32; ++index) {
        expected[index] =
            inflect::vocoder_quant::round_s8(
                values[index] * inverse);
    }
    inflect::vocoder_quant::quantize_s8_32(
        values.data(), inverse, actual.data());
    const float cached_scale =
        inflect::vocoder_quant::quantize_q8_32_bits(
            values.data(), actual_bits.data());
    if (expected != actual) {
        std::fprintf(stderr, "FAIL: quantize_s8_32 mismatch\n");
        ++failures;
    }
    if (expected != actual_bits) {
        std::fprintf(
            stderr, "FAIL: quantize_q8_32_bits mismatch\n");
        ++failures;
    }
    const float expected_cached_scale =
        inflect::vocoder_quant::cache_scale_fp16(scale);
    if (std::memcmp(
            &cached_scale,
            &expected_cached_scale,
            sizeof(cached_scale)) != 0) {
        std::fprintf(
            stderr,
            "FAIL: cached Q8 scale expected=%a actual=%a\n",
            static_cast<double>(expected_cached_scale),
            static_cast<double>(cached_scale));
        ++failures;
    }
}

void check_q4_unpack(const std::array<uint8_t, 16>& packed) {
    std::array<uint8_t, 32> expected_unsigned{};
    std::array<int8_t, 32> expected_signed{};
    for (int index = 0; index < 16; ++index) {
        expected_unsigned[index] =
            packed[index] & 0x0fU;
        expected_unsigned[index + 16] =
            packed[index] >> 4;
        expected_signed[index] =
            static_cast<int8_t>(
                expected_unsigned[index] - 8);
        expected_signed[index + 16] =
            static_cast<int8_t>(
                expected_unsigned[index + 16] - 8);
    }

    std::array<uint8_t, 32> actual_unsigned{};
    std::array<int8_t, 32> actual_signed{};
    inflect::vocoder_quant::unpack_q4_0_32_unsigned_swar(
        packed.data(), actual_unsigned.data());
    inflect::vocoder_quant::unpack_q4_0_32_swar(
        packed.data(), actual_signed.data());
    if (expected_unsigned != actual_unsigned) {
        std::fprintf(
            stderr, "FAIL: unsigned Q4 SWAR unpack mismatch\n");
        ++failures;
    }
    if (expected_signed != actual_signed) {
        std::fprintf(
            stderr, "FAIL: signed Q4 SWAR unpack mismatch\n");
        ++failures;
    }
}

} // namespace

int main() {
    // Every positive finite half interval: both ties and their FP32 neighbors.
    // Include subnormal/normal and overflow boundaries in the same oracle.
    for (uint32_t half = 0; half < 0x7c00U; ++half) {
        const float low = inflect::vocoder_quant::fp16_bits_to_fp32(half);
        const float high = half == 0x7bffU ? 65536.0f :
            inflect::vocoder_quant::fp16_bits_to_fp32(half + 1);
        const float midpoint = (low + high) * 0.5f;
        for (float scale : {low, midpoint, std::nextafter(midpoint, low),
                            std::nextafter(midpoint, high)}) {
            const float expected = inflect::vocoder_quant::cache_scale_fp16(scale);
            const float actual = inflect::vocoder_quant::cache_positive_scale_fp16(scale);
            if (std::memcmp(&expected, &actual, sizeof(actual)) != 0) {
                std::fprintf(stderr, "FAIL: fast scale cache %a\n", static_cast<double>(scale));
                ++failures;
            }
        }
    }
    // Exercise magnitude ordering separately from quantization: NaNs and
    // infinities must not be converted to int8, but max reduction is defined.
    for (float special : {0.0f, -0.0f, std::numeric_limits<float>::denorm_min(),
             -std::numeric_limits<float>::max(), std::numeric_limits<float>::infinity(),
             std::numeric_limits<float>::quiet_NaN()}) {
        std::array<float, 32> block{};
        for (int lane = 0; lane < 32; ++lane) {
            block.fill(-0.0f);
            block[lane] = special;
            const float expected = scalar_absolute_max_32(block.data());
            const float actual = inflect::vocoder_quant::absolute_max_bits_32(block.data());
            if (std::memcmp(&expected, &actual, sizeof(actual)) != 0) ++failures;
        }
    }
    check_equal(0.0f);
    check_equal(-0.0f);

    for (int integer = -127; integer <= 127; ++integer) {
        check_equal(static_cast<float>(integer));
    }
    for (int integer = -126; integer <= 126; ++integer) {
        const float half =
            static_cast<float>(integer) + 0.5f;
        check_equal(half);
        float below = half;
        float above = half;
        for (int step = 0; step < 32; ++step) {
            below = std::nextafter(
                below, -std::numeric_limits<float>::infinity());
            above = std::nextafter(
                above, std::numeric_limits<float>::infinity());
            check_equal(below);
            check_equal(above);
        }
    }

    std::mt19937 generator(0x494e464cU);
    std::uniform_real_distribution<float> distribution(
        -127.0f, 127.0f);
    for (int index = 0; index < 1000000; ++index) {
        check_equal(distribution(generator));
    }

    std::array<float, 32> values{};
    check_block_quantization(values);
    for (int maximum_index = 0;
         maximum_index < 32;
         ++maximum_index) {
        values.fill(0.0f);
        values[maximum_index] =
            maximum_index % 2 == 0 ? 127.0f : -127.0f;
        check_block_quantization(values);
    }
    for (int iteration = 0; iteration < 100000; ++iteration) {
        for (float& value : values) {
            value = distribution(generator);
        }
        check_block_quantization(values);
    }

    std::array<uint8_t, 16> packed{};
    check_q4_unpack(packed);
    packed.fill(0xffU);
    check_q4_unpack(packed);
    for (int byte = 0; byte <= 0xff; ++byte) {
        for (int position = 0; position < 16; ++position) {
            packed.fill(0);
            packed[position] = static_cast<uint8_t>(byte);
            check_q4_unpack(packed);
        }
    }
    std::uniform_int_distribution<int> byte_distribution(0, 0xff);
    for (int iteration = 0; iteration < 100000; ++iteration) {
        for (uint8_t& value : packed) {
            value = static_cast<uint8_t>(
                byte_distribution(generator));
        }
        check_q4_unpack(packed);
    }

    if (failures == 0) {
        std::fprintf(
            stderr,
            "vocoder quantization math tests passed\n");
    }
    return failures == 0 ? 0 : 1;
}
