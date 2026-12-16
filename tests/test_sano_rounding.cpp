#include "sano_piper_model.h"

#include <cfenv>
#include <cstdio>

namespace {

bool expect(float value, int32_t expected) {
    const int32_t actual = inflect::sano_round_half_even(value);
    if (actual == expected) return true;
    std::fprintf(stderr, "FAIL: %.2f -> %d, expected %d\n", value, actual,
                 expected);
    return false;
}

} // namespace

int main() {
    if (std::fesetround(FE_UPWARD) != 0) return 1;
    bool ok = expect(2.49f, 2) && expect(2.50f, 2) &&
              expect(2.51f, 3) && expect(3.50f, 4);
    std::fesetround(FE_TONEAREST);
    return ok ? 0 : 2;
}
