#include "ruleset_lexicon.h"

#include <algorithm>
#include <climits>
#include <cstring>

namespace inflect {
namespace {

constexpr int kMaxBits = 16;
constexpr int kPad = 3;          // widest rule context on either side
constexpr int kMaxSymbolDepth = 64;

// Little-endian reads, bounded by the table section, straight from the file
// into the tables (no copy of the section is held).
struct Reader {
    std::FILE* file;
    size_t left;
    bool ok = true;

    bool read(void* out, size_t size) {
        ok = ok && size <= left && std::fread(out, 1, size, file) == size;
        if (ok) left -= size;
        return ok;
    }
    uint32_t number(int size) {
        uint8_t bytes[4] = {};
        if (!read(bytes, size)) return 0;
        uint32_t value = 0;
        for (int i = 0; i < size; ++i) value |= static_cast<uint32_t>(bytes[i]) << (8 * i);
        return value;
    }
    template <typename T> bool read_into(T& out, size_t size) {  // a byte vector
        if (!ok || size > left) return ok = false;
        const size_t at = out.size();
        out.resize(at + size);
        return read(&out[at], size);
    }
};

// Canonical Huffman decode: codes of up to 8 bits by table, longer ones one
// bit at a time (as zlib's puff.c). Pages carry a zero byte past the end.
int decode(RulesetLexicon::Bits& in, const RulesetLexicon::Code& code) {
    if (in.at + 8 <= in.size) {
        const uint8_t* bytes = in.data + (in.at >> 3);
        const uint16_t entry = code.fast[((bytes[0] << 8 | bytes[1]) >> (8 - (in.at & 7))) & 0xFF];
        if (entry) {
            in.at += entry & 15;
            return entry >> 4;
        }
    }
    int value = 0, first = 0, index = 0;
    for (int length = 1; length <= kMaxBits; ++length) {
        if (in.at >= in.size) return -1;
        value |= (in.data[in.at >> 3] >> (7 - (in.at & 7))) & 1;
        ++in.at;
        const int count = code.counts[length];
        if (value - count < first) {
            const size_t symbol = static_cast<size_t>(index + value - first);
            return symbol < code.symbols.size() ? code.symbols[symbol] : -1;
        }
        index += count;
        first = (first + count) << 1;
        value <<= 1;
    }
    return -1;
}

bool read_code(Reader& in, size_t max_symbols, RulesetLexicon::Code& code) {
    const uint32_t count = in.number(2);
    std::vector<uint8_t> lengths;
    if (count > max_symbols || !in.read_into(lengths, count)) return false;
    for (uint32_t s = 0; s < count; ++s) {
        if (lengths[s] > kMaxBits) return false;
        ++code.counts[lengths[s]];
    }
    code.counts[0] = 0;
    uint32_t next = 0;
    for (int length = 1; length <= kMaxBits; ++length, next <<= 1) {
        for (uint32_t s = 0; s < count; ++s) {
            if (lengths[s] != length) continue;
            code.symbols.push_back(static_cast<uint16_t>(s));
            if (length <= 8 && s < 4096) {
                const uint32_t from = next << (8 - length), to = (next + 1) << (8 - length);
                if (to > code.fast.size()) return false;
                std::fill(code.fast.begin() + from, code.fast.begin() + to, static_cast<uint16_t>(s << 4 | length));
            }
            ++next;
        }
    }
    return true;
}

// Next UTF-8 codepoint, or UINT32_MAX.
uint32_t next_codepoint(std::string_view text, size_t& pos) {
    const auto byte = [&](size_t i) { return static_cast<unsigned char>(text[i]); };
    const unsigned char lead = byte(pos);
    const int size = lead < 0x80 ? 1 : lead >= 0xF0 ? 4 : lead >= 0xE0 ? 3 : lead >= 0xC0 ? 2 : 0;
    if (size == 0 || pos + size > text.size()) return UINT32_MAX;
    uint32_t value = size == 1 ? lead : lead & (0x7F >> size);
    for (int i = 1; i < size; ++i) {
        if ((byte(pos + i) & 0xC0) != 0x80) return UINT32_MAX;
        value = (value << 6) | (byte(pos + i) & 0x3F);
    }
    pos += size;
    return value;
}

} // namespace

bool RulesetLexicon::load(std::FILE* file, uint64_t file_size) {
    *this = RulesetLexicon();
    std::array<uint8_t, 36> header{};
    if (std::fseek(file, 0, SEEK_SET) != 0 ||
        std::fread(header.data(), 1, header.size(), file) != header.size()) return false;
    const auto number = [&](size_t at, int size) {
        uint32_t value = 0;
        for (int i = 0; i < size; ++i) value |= static_cast<uint32_t>(header[at + i]) << (8 * i);
        return value;
    };
    const uint8_t* magic = header.data();
    const uint32_t version = number(4, 2), header_size = number(6, 2);
    const uint8_t* source = header.data() + 8;
    const uint8_t* language = header.data() + 12;
    entry_count_ = number(20, 4);
    const uint32_t page_entries = number(24, 2);
    restart_ = number(26, 2);
    data_offset_ = number(28, 4);
    const uint32_t stored_size = number(32, 4);
    if (std::memcmp(magic, "SNLR", 4) != 0 || version != 1 || header_size != header.size() ||
        stored_size != file_size || data_offset_ < header_size || data_offset_ > file_size ||
        entry_count_ == 0 || page_entries == 0 || restart_ == 0) return false;
    source_.assign(reinterpret_cast<const char*>(source), 4);
    language_.assign(reinterpret_cast<const char*>(language),
                     strnlen(reinterpret_cast<const char*>(language), 8));

    Reader in{file, data_offset_ - header_size};
    letters_.resize(std::min<uint32_t>(in.number(2), 256));
    for (uint32_t& letter : letters_) letter = in.number(4);
    if (letters_.size() > 255 || !std::is_sorted(letters_.begin(), letters_.end())) return false;

    // Variable-size tables give their sizes first: each is allocated once.
    const uint32_t chunks = in.number(2);
    if (chunks > in.left) return false;
    chunk_starts_.resize(chunks);
    for (uint32_t c = 0, end = 0; c < chunks; ++c) chunk_starts_[c] = end += in.number(1);
    if (!in.read_into(chunk_ids_, chunks ? chunk_starts_.back() : 0)) return false;

    levels_.resize(in.number(1));
    for (Level& level : levels_) {
        level.left = static_cast<uint8_t>(in.number(1));
        level.right = static_cast<uint8_t>(in.number(1));
        const uint32_t count = in.number(4);
        const size_t stride = level.left + 1u + level.right + 2u;
        if (level.left > kPad || level.right > kPad || count > in.left / stride ||
            !in.read_into(level.records, count * stride)) return false;
        for (uint32_t r = 0; r < count; ++r) {
            const uint8_t* chunk = level.records.data() + r * stride + stride - 2;
            if ((chunk[0] | chunk[1] << 8) >= static_cast<int>(chunks)) return false;
        }
    }

    const uint32_t patterns = in.number(2);
    if (patterns > in.left) return false;
    pattern_starts_.resize(patterns + 1);
    for (uint32_t p = 0, end = 0; p < patterns; ++p) pattern_starts_[p + 1] = end += 2 * in.number(1);
    if (!in.read_into(pattern_marks_, pattern_starts_.back())) return false;

    for (PsramVector<uint16_t>& merges : merges_) {
        const uint32_t count = in.number(2);
        if (count * 4 > in.left) return false;
        merges.resize(2 * count);
        for (size_t i = 0; i < merges.size(); ++i) {
            merges[i] = static_cast<uint16_t>(in.number(2));
            if (merges[i] >= 256 + i / 2) return false;  // merges only build on earlier symbols
        }
    }
    const size_t symbols[6] = {256, 256, 256 + merges_[0].size() / 2, 1 + patterns,
                               256, 256 + merges_[1].size() / 2};
    for (int c = 0; c < 6; ++c) {
        if (!read_code(in, symbols[c], codes_[c])) return false;
    }

    const size_t pages = (entry_count_ + page_entries - 1) / page_entries;
    if (pages * 5 + 4 > in.left) return false;
    page_offsets_.resize(pages + 1);
    for (uint32_t& offset : page_offsets_) offset = in.number(4);
    key_starts_.resize(pages + 1);
    for (size_t p = 0, end = 0; p < pages; ++p) key_starts_[p + 1] = end += in.number(1);
    if (!in.ok || !in.read_into(keys_, key_starts_.back())) return false;
    if (!in.ok || in.left != 0 || page_offsets_.back() != file_size - data_offset_ ||
        !std::is_sorted(page_offsets_.begin(), page_offsets_.end())) return false;
    page_entries_ = page_entries;
    file_ = file;
    if (preload_default_) preload_pages(true);
    return true;
}

bool RulesetLexicon::preload_pages(bool enable) {
    PsramVector<uint8_t>().swap(pages_);
    if (!enable || !file_) return !enable;
    const size_t size = page_offsets_.back();
    pages_.assign(size + 1, 0);
    if (std::fseek(file_, static_cast<long>(data_offset_), SEEK_SET) != 0 ||
        std::fread(pages_.data(), 1, size, file_) != size) {
        PsramVector<uint8_t>().swap(pages_);
        return false;
    }
    std::vector<uint8_t>().swap(page_);
    cached_page_ = -1;
    return true;
}

void RulesetLexicon::expand(int table, uint16_t symbol, std::string& out, bool& ok) const {
    uint16_t stack[kMaxSymbolDepth];
    int top = 0;
    stack[top++] = symbol;
    const PsramVector<uint16_t>& merges = merges_[table];
    while (top > 0) {
        const uint16_t s = stack[--top];
        if (s < 256) {
            out.push_back(static_cast<char>(s));
        } else if (top + 2 > kMaxSymbolDepth || 2u * (s - 256) + 1 >= merges.size()) {
            ok = false;
            return;
        } else {
            stack[top++] = merges[2 * (s - 256) + 1];
            stack[top++] = merges[2 * (s - 256)];
        }
    }
}

// Rules read the key after its last ':', ASCII lowercased.
bool RulesetLexicon::predict(std::string_view word, std::vector<uint8_t>& ids) const {
    std::array<uint8_t, kPad + 256 + kPad> padded{};
    size_t count = 0;
    const size_t tag = word.rfind(':');
    for (size_t pos = tag == std::string_view::npos ? 0 : tag + 1; pos < word.size();) {
        uint32_t codepoint = next_codepoint(word, pos);
        if (codepoint >= 'A' && codepoint <= 'Z') codepoint += 'a' - 'A';
        const auto letter = std::lower_bound(letters_.begin(), letters_.end(), codepoint);
        if (letter == letters_.end() || *letter != codepoint || count == 256) return false;
        padded[kPad + count++] = static_cast<uint8_t>(letter - letters_.begin() + 1);
    }
    if (count == 0) return false;
    for (size_t i = 0; i < count; ++i) {
        int chunk = -1;
        // Of the levels with a rule for this context, the last one wins.
        for (const Level& level : levels_) {
            const size_t width = level.left + 1u + level.right, stride = width + 2;
            const uint8_t* key = padded.data() + kPad + i - level.left;
            size_t lo = 0, hi = level.records.size() / stride;
            while (lo < hi) {
                const size_t mid = (lo + hi) / 2;
                const uint8_t* record = level.records.data() + mid * stride;
                const int order = std::memcmp(record, key, width);
                if (order == 0) {
                    chunk = record[width] | record[width + 1] << 8;
                    break;
                }
                if (order < 0) lo = mid + 1;
                else hi = mid;
            }
        }
        if (chunk < 0) return false;
        ids.insert(ids.end(), chunk_ids_.begin() + (chunk ? chunk_starts_[chunk - 1] : 0),
                   chunk_ids_.begin() + chunk_starts_[chunk]);
    }
    return true;
}

// The word's bytes shared with the previous word, then its suffix symbols.
bool RulesetLexicon::read_word(Bits& in, std::string& word) const {
    const int prefix = decode(in, codes_[0]);
    const int symbols = decode(in, codes_[1]);
    if (prefix < 0 || symbols < 0 || static_cast<size_t>(prefix) > word.size()) return false;
    word.resize(prefix);
    bool ok = true;
    for (int s = 0; s < symbols && ok; ++s) {
        const int symbol = decode(in, codes_[2]);
        ok = symbol >= 0;
        if (ok) expand(0, static_cast<uint16_t>(symbol), word, ok);
    }
    return ok;
}

bool RulesetLexicon::lookup(std::string_view key, std::vector<uint8_t>& ids) const {
    ids.clear();
    if (!file_ || key.empty()) return false;
    // The last page whose key sorts at or before this word.
    const auto page_key = [&](size_t p) {
        return std::string_view(keys_.data() + key_starts_[p], key_starts_[p + 1] - key_starts_[p]);
    };
    size_t lo = 0, hi = page_offsets_.size() - 2;
    while (lo < hi) {
        const size_t mid = (lo + hi + 1) / 2;
        if (page_key(mid) <= key) lo = mid;
        else hi = mid - 1;
    }
    // Fallback spelling looks up many fragments of one word, often on one page.
    const uint32_t start = page_offsets_[lo], size = page_offsets_[lo + 1] - start;
    if (pages_.empty() && cached_page_ != static_cast<int>(lo)) {
        page_.assign(size + 1, 0);
        cached_page_ = -1;
        if (std::fseek(file_, static_cast<long>(data_offset_ + start), SEEK_SET) != 0 ||
            std::fread(page_.data(), 1, size, file_) != size) return false;
        cached_page_ = static_cast<int>(lo);
    }
    const uint8_t* page = pages_.empty() ? page_.data() : pages_.data() + start;

    // The page starts with the bit offsets of its restarts, words stored whole.
    const uint32_t entries = std::min<uint32_t>(page_entries_, entry_count_ - lo * page_entries_);
    const uint32_t restarts = (entries + restart_ - 1) / restart_;
    const size_t offsets = 2 * (restarts - 1);
    if (size < offsets) return false;
    const auto restart_at = [&](uint32_t r) {
        return r ? static_cast<size_t>(page[2 * r - 2] | page[2 * r - 1] << 8) : 0;
    };
    Bits in{page + offsets, (size - offsets) * 8u};
    uint32_t first = 0, last = restarts - 1;
    while (first < last) {
        const uint32_t mid = (first + last + 1) / 2;
        in.at = restart_at(mid);
        word_.clear();
        if (!read_word(in, word_)) return false;
        if (word_ <= key) first = mid;
        else last = mid - 1;
    }
    in.at = restart_at(first);
    std::string phonemes;
    bool ok = true;
    word_.clear();
    for (uint32_t entry = first * restart_; entry < std::min(entries, (first + 1) * restart_); ++entry) {
        if (!read_word(in, word_)) return false;
        const int kind = decode(in, codes_[3]);
        if (kind < 0) return false;
        const int order = word_.compare(key);
        if (order > 0) return false;  // words are sorted
        if (kind == 0) {
            const int count = decode(in, codes_[4]);
            if (count < 0) return false;
            phonemes.clear();
            for (int s = 0; s < count && ok; ++s) {
                const int symbol = decode(in, codes_[5]);
                ok = symbol >= 0;
                if (ok && order == 0) expand(1, static_cast<uint16_t>(symbol), phonemes, ok);
            }
            if (!ok) return false;
            if (order == 0) {
                ids.assign(phonemes.begin(), phonemes.end());
                return !ids.empty();
            }
        } else if (order == 0) {
            // Stress marks go before the phoneme that has `after` phonemes left.
            std::vector<uint8_t> plain;
            if (!predict(word_, plain)) return false;
            size_t mark = pattern_starts_[kind - 1];
            const size_t end = pattern_starts_[kind];
            for (size_t j = 0; j <= plain.size(); ++j) {
                for (; mark < end && plain.size() - pattern_marks_[mark + 1] == j; mark += 2) {
                    ids.push_back(pattern_marks_[mark]);
                }
                if (j < plain.size()) ids.push_back(plain[j]);
            }
            if (mark != end) ids.clear();
            return !ids.empty();
        }
    }
    return false;
}

} // namespace inflect
