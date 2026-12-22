// Looks up every word of an SNL2 or ALX2 lexicon in the SNLR ruleset built
// from it (tools/compile-ruleset.py); the pronunciations must be equal. Also
// times lookups through each format's frontend, in shuffled order, and of
// words that are not in the lexicon.
#include "atom_frontend.h"
#include "ruleset_lexicon.h"
#include "sano_config.h"
#include "sano_frontend.h"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <functional>
#include <iterator>
#include <random>
#include <string>
#include <utility>
#include <vector>

using namespace inflect;

namespace {
using Lookup = std::function<bool(const std::string&, std::vector<uint8_t>&)>;

uint32_t le(const std::vector<unsigned char>& data, size_t at, int size) {
    uint32_t value = 0;
    for (int i = 0; i < size; ++i) value |= static_cast<uint32_t>(data[at + i]) << (8 * i);
    return value;
}

// Words and ids of an SNL2/ALX2 lexicon, by decoding its blocks (SNL2_SPEC.md).
std::vector<std::pair<std::string, std::vector<uint8_t>>> entries_of(const std::vector<unsigned char>& data) {
    const uint32_t blocks = le(data, 52, 4), block_offset = le(data, 64, 4), blob_offset = le(data, 68, 4);
    std::vector<std::pair<std::string, std::vector<uint8_t>>> entries;
    for (uint32_t b = 0; b < blocks; ++b) {
        size_t at = blob_offset + le(data, block_offset + 3 * b, 3);
        const size_t end = blob_offset + le(data, block_offset + 3 * b + 3, 3);
        std::string word;
        while (at < end) {
            const unsigned prefix = data[at], suffix = data[at + 1], tokens = data[at + 2];
            word.resize(prefix);
            word.append(reinterpret_cast<const char*>(&data[at + 3]), suffix);
            at += 3 + suffix;
            entries.emplace_back(word, std::vector<uint8_t>(data.begin() + at, data.begin() + at + tokens));
            at += tokens;
        }
    }
    return entries;
}

double time_lookups(const Lookup& lookup, const std::vector<std::string>& words) {
    std::vector<uint8_t> ids;
    const auto start = std::chrono::steady_clock::now();
    for (const std::string& word : words) lookup(word, ids);
    return std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - start).count() /
           words.size();
}
} // namespace

int main(int argc, char** argv) {
    if (argc < 3) {
        std::puts("usage: test-ruleset-lexicon SNL2_OR_ALX2.nvl SNLR.nvl");
        return 2;
    }
    std::ifstream in(argv[1], std::ios::binary);
    const std::vector<unsigned char> data((std::istreambuf_iterator<char>(in)), {});
    if (data.size() < 88) return 1;
    const bool atom = std::memcmp(data.data(), "ALX2", 4) == 0;
    const auto entries = entries_of(data);

    std::FILE* file = std::fopen(argv[2], "rb");
    RulesetLexicon ruleset;
    if (!file || std::fseek(file, 0, SEEK_END) != 0 || !ruleset.load(file, std::ftell(file)) ||
        ruleset.source() != std::string(reinterpret_cast<const char*>(data.data()), 4)) {
        std::puts("FAIL cannot load the ruleset");
        return 1;
    }
    size_t wrong = 0;
    std::vector<uint8_t> got;
    for (const auto& [word, want] : entries) {
        if (!ruleset.lookup(word, got) || got != want) {
            if (++wrong <= 5) std::printf("FAIL %s\n", word.c_str());
        }
    }
    std::printf("%s %zu words, %zu differ\n", wrong ? "FAIL" : "ok  ", entries.size(), wrong);

    // Through the frontends, as the runtime looks words up.
    SanoConfig config;
    config.language = ruleset.language();
    SanoFrontend sano_source, sano_ruleset;
    AtomFrontend atom_source, atom_ruleset;
    Lookup source, rules;
    if (atom) {
        atom_source.load(argv[1]);
        atom_ruleset.load(argv[2]);
        source = [&](const std::string& w, std::vector<uint8_t>& ids) { return atom_source.lookup(w, ids); };
        rules = [&](const std::string& w, std::vector<uint8_t>& ids) { return atom_ruleset.lookup(w, ids); };
    } else {
        if (!sano_source.load_lexicon(argv[1], config) || !sano_ruleset.load_lexicon(argv[2], config)) return 1;
        source = [&](const std::string& w, std::vector<uint8_t>& ids) { return sano_source.lookup(w, ids); };
        rules = [&](const std::string& w, std::vector<uint8_t>& ids) { return sano_ruleset.lookup(w, ids); };
    }
    std::vector<std::string> words;
    for (const auto& entry : entries) words.push_back(entry.first);
    std::shuffle(words.begin(), words.end(), std::mt19937(1));
    words.resize(std::min<size_t>(words.size(), 20000));
    std::vector<std::string> missing;
    for (const std::string& word : words) missing.push_back(word + "q");
    std::printf("info lookup us/word: %s %.2f (missing %.2f), SNLR %.2f (missing %.2f)\n", atom ? "ALX2" : "SNL2",
                time_lookups(source, words), time_lookups(source, missing),
                time_lookups(rules, words), time_lookups(rules, missing));
    std::fclose(file);
    return wrong ? 1 : 0;
}
