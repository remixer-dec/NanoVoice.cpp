#pragma once
#include "ruleset_lexicon.h"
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
// case-sensitive keys, and separate gold/silver dictionaries. An SNLR ruleset
// built from it (RulesetLexicon) is read instead when given.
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
    // Keeps a ruleset's pages in RAM for faster lookups (RulesetLexicon).
    bool preload_lexicon(bool enable) { return ruleset_.preload_pages(enable); }
    // Whether the lexicon spells `word` with a period ("Dr.", "Mrs.", "etc."):
    // as in Misaki, that period belongs to the word, not the sentence.
    bool abbreviation(std::string_view word) const;
    // Returns the sentence starting at `cursor` (ending after .!?; and closing
    // quotes/brackets, but not after an abbreviation) and advances `cursor` past it.
    std::string next_sentence(const std::string& text,size_t& cursor) const;
private:
    std::FILE* file_ = nullptr;
    std::array<uint32_t,8> layout_{};
    RulesetLexicon ruleset_;
    // The last few lookups: resolving one word repeats some (each hit costs
    // four seeks and reads, slow on an SD card).
    struct Recent { std::string key; bool found=false; std::vector<uint8_t> ids; };
    mutable std::array<Recent,8> recent_;
    mutable size_t recent_next_=0;
    bool read_entry(std::string_view key,std::vector<uint8_t>& ids) const;
    std::vector<uint8_t> word(std::string value,int future_vowel,
                              bool* spelled=nullptr) const;
    std::vector<uint8_t> lexicon(std::string value,float stress,int future_vowel) const;
    std::vector<uint8_t> spell(std::string_view value) const;
    std::vector<uint8_t> morphology(std::string value,float stress,int future_vowel) const;
};
} // namespace inflect
