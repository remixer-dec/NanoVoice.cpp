#pragma once
#include <cstdint>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace inflect {
// Atom's sparse Misaki map differs from V2, including IDs used by Latin/IPA.
// Source: pinned Atom v3 vocab.json, SHA-256
// 8d65b0188b77eafc60751dac42bbac7ab5f5685074af44db91d1877b42dc1d7c.
struct AtomSymbol { std::string_view symbol; uint8_t id; };
inline constexpr AtomSymbol kAtomSymbols[] = {
    {";", 1},
    {":", 2},
    {",", 3},
    {".", 4},
    {"!", 5},
    {"?", 6},
    {"—", 9},
    {"…", 10},
    {"\"", 11},
    {"(", 12},
    {")", 13},
    {"“", 14},
    {"”", 15},
    {" ", 16},
    {"̃", 17},
    {"ʣ", 18},
    {"ʥ", 19},
    {"ʦ", 20},
    {"ʨ", 21},
    {"ᵝ", 22},
    {"ꭧ", 23},
    {"A", 24},
    {"I", 25},
    {"O", 31},
    {"Q", 33},
    {"S", 35},
    {"T", 36},
    {"W", 39},
    {"Y", 41},
    {"ᵊ", 42},
    {"a", 43},
    {"b", 44},
    {"c", 45},
    {"d", 46},
    {"e", 47},
    {"f", 48},
    {"h", 50},
    {"i", 51},
    {"j", 52},
    {"k", 53},
    {"l", 54},
    {"m", 55},
    {"n", 56},
    {"o", 57},
    {"p", 58},
    {"q", 59},
    {"r", 60},
    {"s", 61},
    {"t", 62},
    {"u", 63},
    {"v", 64},
    {"w", 65},
    {"x", 66},
    {"y", 67},
    {"z", 68},
    {"ɑ", 69},
    {"ɐ", 70},
    {"ɒ", 71},
    {"æ", 72},
    {"β", 75},
    {"ɔ", 76},
    {"ɕ", 77},
    {"ç", 78},
    {"ɖ", 80},
    {"ð", 81},
    {"ʤ", 82},
    {"ə", 83},
    {"ɚ", 85},
    {"ɛ", 86},
    {"ɜ", 87},
    {"ɟ", 90},
    {"ɡ", 92},
    {"ɥ", 99},
    {"ɨ", 101},
    {"ɪ", 102},
    {"ʝ", 103},
    {"ɯ", 110},
    {"ɰ", 111},
    {"ŋ", 112},
    {"ɳ", 113},
    {"ɲ", 114},
    {"ɴ", 115},
    {"ø", 116},
    {"ɸ", 118},
    {"θ", 119},
    {"œ", 120},
    {"ɹ", 123},
    {"ɾ", 125},
    {"ɻ", 126},
    {"ʁ", 128},
    {"ɽ", 129},
    {"ʂ", 130},
    {"ʃ", 131},
    {"ʈ", 132},
    {"ʧ", 133},
    {"ʊ", 135},
    {"ʋ", 136},
    {"ʌ", 138},
    {"ɣ", 139},
    {"ɤ", 140},
    {"χ", 142},
    {"ʎ", 143},
    {"ʒ", 147},
    {"ʔ", 148},
    {"ˈ", 156},
    {"ˌ", 157},
    {"ː", 158},
    {"ʰ", 162},
    {"ʲ", 164},
    {"↓", 169},
    {"→", 171},
    {"↗", 172},
    {"↘", 173},
    {"ᵻ", 177},
};
inline bool atom_valid_id(int id) {
    if (id == 0) return true;
    for (const auto& entry : kAtomSymbols) if (entry.id == id) return true;
    return false;
}
inline std::vector<int32_t> atom_phoneme_ids(std::string_view phonemes) {
    std::vector<int32_t> ids{0};
    while (!phonemes.empty()) {
        bool found = false;
        for (const auto& entry : kAtomSymbols) {
            if (phonemes.substr(0, entry.symbol.size()) == entry.symbol) {
                ids.push_back(entry.id);
                phonemes.remove_prefix(entry.symbol.size());
                found = true;
                break;
            }
        }
        if (!found) throw std::invalid_argument("unknown Atom phoneme near: " + std::string(phonemes.substr(0, 8)));
        if (ids.size() > 511) throw std::invalid_argument("Atom accepts at most 510 phonemes");
    }
    if (ids.size() == 1) throw std::invalid_argument("Atom phonemes must not be empty");
    ids.push_back(0);
    return ids;
}
} // namespace inflect
