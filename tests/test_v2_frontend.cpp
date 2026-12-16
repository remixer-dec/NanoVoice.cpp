#include "v2_frontend.h"
#include "v2_symbols.h"

#include <cstdio>
#include <string>
#include <vector>

namespace {

int check(bool condition, const char* message) {
    if (!condition) {
        std::fprintf(stderr, "FAIL: %s\n", message);
        return 1;
    }
    return 0;
}

int check_equal(const std::string& actual, const std::string& expected,
                const char* message) {
    if (actual != expected) {
        std::fprintf(stderr, "FAIL: %s\n  expected: %s\n  actual:   %s\n",
                     message, expected.c_str(), actual.c_str());
        return 1;
    }
    return 0;
}

} // namespace

int main(int argc, char** argv) {
    int failures = 0;
    failures += check(inflect::v2::symbols().size() == 178, "symbol count");
    failures += check(inflect::v2::symbol_id("'") == 176,
                      "duplicate apostrophe resolves like released Python dict");
    const std::vector<uint8_t> blanked =
        inflect::v2::intersperse_blanks({43, 44});
    failures += check(blanked == std::vector<uint8_t>({0, 43, 0, 44, 0}),
                      "global blank interspersion");

    inflect::V2Frontend frontend;
    failures += check_equal(
        frontend.normalize("Dr. Smith paid $12.50 at 3:05 p.m."),
        "doctor Smith paid twelve dollars and fifty cents at three oh five p m",
        "released abbreviation, money, and time normalization");
    failures += check_equal(
        frontend.normalize("USB-C version 3.46.1 costs $1."),
        "you ess bee see version three point forty six point one costs one dollar.",
        "released override and dotted version normalization");
    failures += check_equal(
        frontend.normalize("Meet me on 07/21/2026 at 9:00 AM."),
        "Meet me on July twenty first two thousand and twenty six at nine o clock a m",
        "date and time normalization");
    failures += check_equal(
        frontend.normalize("I wasn't sure they couldn't, but we're ready."),
        "I was not sure they could not, but we are ready.",
        "embedded contraction expansion");
    failures += check_equal(
        frontend.normalize("St. Louis opened on the 21st."),
        "saint Louis opened on the twenty first.",
        "sentence-final ordinal is not an abbreviation");

    if (argc == 2) {
        failures += check(frontend.load_lexicon(argv[1]), "load IVL2 asset");
        std::vector<uint8_t> tokens;
        failures += check(frontend.lookup("hello", tokens), "lookup hello");
        failures += check(tokens ==
                              std::vector<uint8_t>({50, 83, 54, 156, 57, 135}),
                          "lookup token payload exact");
        const auto result = frontend.process("Hello, world!");
        failures += check(!result.unblanked_tokens.empty(), "frontend token output");
        failures += check(
            result.blanked_tokens.size() == result.unblanked_tokens.size() * 2 + 1,
            "frontend blanked size");
    }
    if (failures == 0) std::fprintf(stderr, "v2 frontend tests passed\n");
    return failures ? 1 : 0;
}
