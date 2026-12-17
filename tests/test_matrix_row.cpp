// atom_matrix_row (shared by Atom and Chotu) must expand each stored type
// bit-exactly as ggml's to_float, including padded last blocks.
#include "atom_model.h"
#include "ggml.h"
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

using namespace inflect;

int main() {
    constexpr int kRows = 8, kStored = 96;
    int failures = 0;
    for (ggml_type type : {GGML_TYPE_F16, GGML_TYPE_Q8_0, GGML_TYPE_Q4_0}) {
        std::vector<float> src(kRows * kStored);
        uint32_t seed = 12345;
        for (float& v : src) { seed = seed * 1664525u + 1013904223u; v = static_cast<int32_t>(seed) * 0x1p-31f; }
        std::fill_n(src.begin() + kStored, 32, 0.0f);                  // a zero scale
        for (int i = 0; i < kStored; ++i) src[2 * kStored + i] *= -1e-3f; // small, both signs
        const size_t row_bytes = ggml_row_size(type, kStored);
        std::vector<uint8_t> packed(kRows * row_bytes);
        ggml_quantize_chunk(type, src.data(), packed.data(), 0, kRows, kStored, nullptr);
        for (int in : {kStored, kStored - 16}) { // 80: a padded last block
            const AtomMatrix w{packed.data(), type, in, kRows, row_bytes};
            std::vector<float> got(kStored), want(kStored), spill(kStored + 512);
            for (int o = 0; o < kRows; ++o) {
                atom_matrix_row(w, o, got.data(), spill.data());
                ggml_get_type_traits(type)->to_float(packed.data() + o * row_bytes, want.data(), kStored);
                if (std::memcmp(got.data(), want.data(), in * sizeof(float)) != 0) {
                    std::printf("FAIL %s in=%d row=%d\n", ggml_type_name(type), in, o);
                    ++failures;
                }
            }
        }
    }
    if (!failures) std::printf("matrix rows match ggml\n");
    return failures != 0;
}
