#pragma once
#include <array>
#include <cstdint>
#include <cstdio>
#include <string>
#include <string_view>
#include <vector>
namespace inflect {
struct AtomFrontendResult {
    std::string normalized_text;
    std::vector<int32_t> tokens;
    std::vector<std::string> spelled_words;
};
// ALX2 uses SNL2's bounded hash/block layout with a distinct magic, map hash,
// case-sensitive keys, and separate gold/silver dictionaries.
class AtomFrontend {
public:
    AtomFrontend() = default;
    ~AtomFrontend();
    AtomFrontend(const AtomFrontend&) = delete;
    AtomFrontend& operator=(const AtomFrontend&) = delete;
    void load(const std::string& path);
    AtomFrontendResult process(const std::string& text) const;
    std::string normalize(const std::string& text) const;
    bool lookup(std::string_view key,std::vector<uint8_t>& ids) const;
private:
    std::FILE* file_ = nullptr;
    std::array<uint32_t,8> layout_{};
    std::vector<uint8_t> word(std::string value,int future_vowel,
                              bool* spelled=nullptr) const;
    std::vector<uint8_t> lexicon(std::string value,float stress,int future_vowel) const;
    std::vector<uint8_t> spell(std::string_view value) const;
    std::vector<uint8_t> morphology(std::string value,float stress,int future_vowel) const;
};
// Returns the sentence starting at `cursor` (ending after .!?; and closing
// quotes/brackets) and advances `cursor` past it.
std::string atom_next_sentence(const std::string& text,size_t& cursor);
} // namespace inflect
