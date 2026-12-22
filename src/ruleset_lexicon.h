#pragma once

#include "psram_vector.h"

#include <array>
#include <cstdint>
#include <cstdio>
#include <string>
#include <string_view>
#include <vector>

namespace inflect {

// SNLR lexicon (lexicon.nvl, tools/compile-ruleset.py), replacing an SNL2 or
// ALX2 one: letter-context rules predict a word's phonemes, and each word
// stores its stress marks or, where the rules are wrong, its whole
// pronunciation. The rules and a page directory are read into PSRAM at load; a
// lookup reads and decodes one page.
class RulesetLexicon {
public:
    // Reads the tables from file, which the caller keeps open.
    bool load(std::FILE* file, uint64_t file_size);
    bool loaded() const { return file_ != nullptr; }
    // Keeps every page in RAM (the file less its tables), so lookups never
    // read the file: faster where RAM allows. Can change any time; false if
    // the pages cannot be read. Lexicons loaded later start with the default.
    bool preload_pages(bool enable);
    static void set_preload_default(bool enable) { preload_default_ = enable; }
    // key: as stored in the replaced lexicon (normalized by its frontend).
    bool lookup(std::string_view key, std::vector<uint8_t>& ids) const;

    uint32_t entry_count() const { return entry_count_; }
    const std::string& language() const { return language_; }
    const std::string& source() const { return source_; }  // "SNL2" or "ALX2"

    struct Code {  // canonical Huffman
        std::array<uint16_t, 17> counts{};
        PsramVector<uint16_t> symbols;  // by code
        std::array<uint16_t, 256> fast{};  // by the next 8 bits: symbol << 4 | length, 0: decode bit by bit
    };
    struct Bits {
        const uint8_t* data;
        size_t size;  // bits
        size_t at = 0;
    };
    struct Level {
        uint8_t left = 0, right = 0;
        PsramVector<uint8_t> records;  // letters[left + 1 + right], u16 chunk
    };

private:
    std::FILE* file_ = nullptr;
    std::string language_;
    std::string source_;
    uint32_t entry_count_ = 0;
    uint32_t page_entries_ = 0;
    uint32_t restart_ = 0;
    uint32_t data_offset_ = 0;
    PsramVector<uint32_t> letters_;        // codepoints, sorted
    PsramVector<uint32_t> chunk_starts_;   // into chunk_ids_, one past the end
    PsramVector<uint8_t> chunk_ids_;
    std::vector<Level> levels_;
    PsramVector<uint32_t> pattern_starts_; // into pattern_marks_: (id, after) pairs
    PsramVector<uint8_t> pattern_marks_;
    std::array<PsramVector<uint16_t>, 2> merges_;  // words, phonemes: (a, b) pairs
    std::array<Code, 6> codes_;
    PsramVector<uint32_t> page_offsets_;   // into the data, one past the end
    PsramVector<uint32_t> key_starts_;     // into keys_, one past the end
    PsramVector<char> keys_;

    static inline bool preload_default_ = false;
    PsramVector<uint8_t> pages_;           // preloaded data, plus a zero byte
    mutable int cached_page_ = -1;
    mutable std::vector<uint8_t> page_;
    mutable std::string word_;

    bool predict(std::string_view word, std::vector<uint8_t>& ids) const;
    bool read_word(Bits& in, std::string& word) const;
    void expand(int table, uint16_t symbol, std::string& out, bool& ok) const;
};

} // namespace inflect
