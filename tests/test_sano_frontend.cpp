#include "sano_config.h"
#include "sano_frontend.h"

#include <algorithm>
#include <array>
#include <cstdio>
#include <cstdint>
#include <fstream>
#include <string>
#include <vector>

namespace {

template <typename T>
void append_le(std::vector<unsigned char>& bytes, T value) {
    using U = std::make_unsigned_t<T>;
    U encoded = static_cast<U>(value);
    for (size_t i = 0; i < sizeof(T); ++i) {
        bytes.push_back(static_cast<unsigned char>(encoded & 0xff));
        encoded >>= 8;
    }
}

uint64_t fnv1a(const std::string& value) {
    uint64_t hash = 14695981039346656037ULL;
    for (unsigned char c : value) {
        if (c >= 'A' && c <= 'Z') c = static_cast<unsigned char>(c + 32);
        hash ^= c;
        hash *= 1099511628211ULL;
    }
    return hash == 0 ? 1 : hash;
}

std::vector<std::pair<std::string, std::vector<unsigned char>>> test_entries(bool phonetic = false) {
    if (phonetic) {
        return {
            {"@g2p:a", {14}}, {"@g2p:i", {21}}, {"@g2p:k", {23}},
            {"@g2p:n", {26}}, {"@g2p:ng", {44}}, {"@g2p:o", {27}},
            {"@g2p:s", {31}}, {"@g2p:stress", {120}}, {"hello", {14, 59}},
            {"li", {24, 21}}, {"lite", {24, 21, 32}}, {"no", {26, 27}},
            {"piper", {28, 21, 28, 59, 30}}, {"sa", {31, 14}}, {"san", {31, 14, 26}},
        };
    }
    return {
        {"2", {27}}, {"a", {14}}, {"e", {18}}, {"hello", {14, 59}},
        {"i", {21}}, {"l", {24}}, {"lite", {22}}, {"n", {26}},
        {"o", {27}}, {"p", {28}}, {"piper", {21}}, {"r", {30}},
        {"s", {31}}, {"t", {32}}, {"ể", {61}},
    };
}

bool write_test_lexicon(const std::string& path, const std::string& language = "en",
                        bool phonetic = false) {
    constexpr uint16_t header_size = 88;
    constexpr uint16_t bucket_size = 24;
    constexpr uint32_t bucket_count = 32;
    constexpr uint64_t bucket_offset = header_size;
    constexpr uint64_t blob_offset = header_size + bucket_size;
    const auto entries = test_entries(phonetic);
    std::vector<unsigned char> blob;
    struct Row {
        uint64_t hash;
        uint32_t word_offset;
        uint32_t token_offset;
        uint16_t word_size;
        uint16_t token_size;
    };
    std::vector<Row> rows(bucket_count, Row{});
    for (const auto& [word, pronunciation] : entries) {
        const size_t word_offset = blob.size();
        blob.insert(blob.end(), word.begin(), word.end());
        const size_t token_offset = blob.size();
        blob.insert(blob.end(), pronunciation.begin(), pronunciation.end());
        size_t bucket = fnv1a(word) & (bucket_count - 1);
        while (rows[bucket].hash != 0) bucket = (bucket + 1) & (bucket_count - 1);
        rows[bucket] = {
            fnv1a(word), static_cast<uint32_t>(word_offset),
            static_cast<uint32_t>(token_offset), static_cast<uint16_t>(word.size()),
            static_cast<uint16_t>(pronunciation.size()),
        };
    }
    const uint64_t blob_start = bucket_offset + bucket_count * bucket_size;
    const uint64_t file_size = blob_start + blob.size();

    std::vector<unsigned char> bytes;
    bytes.insert(bytes.end(), {'S', 'N', 'L', '1'});
    append_le<uint16_t>(bytes, 1);
    append_le<uint16_t>(bytes, header_size);
    bytes.insert(bytes.end(), 32, 0);
    append_le<uint32_t>(bytes, static_cast<uint32_t>(entries.size()));
    append_le<uint32_t>(bytes, bucket_count);
    append_le<uint64_t>(bytes, bucket_offset);
    append_le<uint64_t>(bytes, blob_start);
    append_le<uint64_t>(bytes, file_size);
    bytes.insert(bytes.end(), language.begin(), language.end());
    bytes.insert(bytes.end(), 8 - language.size(), 0);
    append_le<uint16_t>(bytes, 32);
    append_le<uint16_t>(bytes, 32);
    append_le<uint32_t>(bytes, 0);

    for (const Row& row : rows) {
        append_le<uint64_t>(bytes, row.hash);
        append_le<uint32_t>(bytes, row.word_offset);
        append_le<uint32_t>(bytes, row.token_offset);
        append_le<uint16_t>(bytes, row.word_size);
        append_le<uint16_t>(bytes, row.token_size);
        append_le<uint32_t>(bytes, 0);
    }
    bytes.insert(bytes.end(), blob.begin(), blob.end());

    std::ofstream output(path, std::ios::binary);
    output.write(reinterpret_cast<const char*>(bytes.data()), bytes.size());
    return output.good() && bytes.size() == file_size;
}

void append_u24(std::vector<unsigned char>& bytes, uint32_t value) {
    bytes.push_back(static_cast<unsigned char>(value));
    bytes.push_back(static_cast<unsigned char>(value >> 8));
    bytes.push_back(static_cast<unsigned char>(value >> 16));
}

bool write_test_snl2(const std::string& path, const std::string& language = "en",
                     bool phonetic = false) {
    const auto entries = test_entries(phonetic);
    constexpr uint32_t bucket_count = 2;
    std::vector<unsigned char> blob;
    std::vector<uint32_t> block_offsets{0};
    std::string previous;
    for (size_t index = 0; index < entries.size(); ++index) {
        const auto& [word, ids] = entries[index];
        size_t prefix = index == 0 ? 0 : 0;
        while (prefix < previous.size() && prefix < word.size() &&
               previous[prefix] == word[prefix]) {
            ++prefix;
        }
        const size_t suffix = word.size() - prefix;
        blob.push_back(static_cast<unsigned char>(prefix));
        blob.push_back(static_cast<unsigned char>(suffix));
        blob.push_back(static_cast<unsigned char>(ids.size()));
        blob.insert(blob.end(), word.begin() + prefix, word.end());
        blob.insert(blob.end(), ids.begin(), ids.end());
        previous = word;
    }
    block_offsets.push_back(static_cast<uint32_t>(blob.size()));

    std::vector<std::vector<std::pair<uint16_t, uint32_t>>> buckets(bucket_count);
    for (uint32_t index = 0; index < entries.size(); ++index) {
        const uint64_t hash = fnv1a(entries[index].first);
        buckets[hash % bucket_count].push_back({
            static_cast<uint16_t>(hash >> 48), index,
        });
    }
    std::vector<uint32_t> bucket_offsets{0};
    std::vector<std::pair<uint16_t, uint32_t>> records;
    for (auto& bucket : buckets) {
        std::sort(bucket.begin(), bucket.end());
        records.insert(records.end(), bucket.begin(), bucket.end());
        bucket_offsets.push_back(records.size());
    }

    constexpr uint32_t bucket_offset = 88;
    const uint32_t hash_offset = bucket_offset + 3 * (bucket_count + 1);
    const uint32_t block_offset = hash_offset + 5 * records.size();
    const uint32_t blob_offset = block_offset + 3 * block_offsets.size();
    const uint32_t file_size = blob_offset + blob.size();
    std::vector<unsigned char> bytes;
    bytes.insert(bytes.end(), {'S', 'N', 'L', '2'});
    append_le<uint16_t>(bytes, 1);
    append_le<uint16_t>(bytes, 88);
    append_le<uint32_t>(bytes, 0);
    bytes.insert(bytes.end(), 32, 0);
    append_le<uint32_t>(bytes, entries.size());
    append_le<uint32_t>(bytes, bucket_count);
    append_le<uint32_t>(bytes, 1);
    append_le<uint32_t>(bytes, bucket_offset);
    append_le<uint32_t>(bytes, hash_offset);
    append_le<uint32_t>(bytes, block_offset);
    append_le<uint32_t>(bytes, blob_offset);
    append_le<uint32_t>(bytes, file_size);
    bytes.insert(bytes.end(), language.begin(), language.end());
    bytes.insert(bytes.end(), 8 - language.size(), 0);
    bytes.push_back(16);
    bytes.push_back(16);
    append_le<uint16_t>(bytes, 0);
    for (uint32_t value : bucket_offsets) append_u24(bytes, value);
    for (const auto& [fingerprint, index] : records) {
        append_le<uint16_t>(bytes, fingerprint);
        append_u24(bytes, index);
    }
    for (uint32_t value : block_offsets) append_u24(bytes, value);
    bytes.insert(bytes.end(), blob.begin(), blob.end());
    std::ofstream output(path, std::ios::binary);
    output.write(reinterpret_cast<const char*>(bytes.data()), bytes.size());
    return output.good() && bytes.size() == file_size;
}

} // namespace

int main() {
    const std::string path = "sano_frontend_test.snl";
    if (!write_test_lexicon(path)) return 1;

    inflect::SanoPiperConfig config;
    config.language = "en";
    config.voice = "amy";
    config.frontend_hash = std::string(64, '0');
    config.duration_max_tokens = 64;
    config.space_id = 3;
    config.bang_id = 4;

    inflect::SanoFrontend frontend;
    if (!frontend.load_lexicon(path, config)) return 2;

    std::vector<uint8_t> ids;
    if (!frontend.lookup("HELLO", ids) || ids != std::vector<uint8_t>({14, 59})) {
        return 3;
    }
    const auto result = frontend.process("hello!", config);
    if (!result.ok || result.tokens != std::vector<int32_t>({1, 0, 14, 0, 59, 0, 4, 0, 2})) {
        return 4;
    }
    const auto product = frontend.process("Piperlite!", config);
    if (!product.ok || product.phoneme_ids !=
        std::vector<uint8_t>({21, 22, 4}) ||
        product.approximated_words != std::vector<std::string>({"Piperlite"}) ||
        !product.spelled_words.empty()) {
        return 5;
    }

    const std::string snl2_path = "sano_frontend_test.snl2";
    if (!write_test_snl2(snl2_path)) return 6;
    inflect::SanoFrontend snl2;
    if (!snl2.load_lexicon(snl2_path, config)) return 7;
    if (!snl2.lookup("HELLO", ids) || ids != std::vector<uint8_t>({14, 59})) {
        return 8;
    }
    if (!snl2.lookup("PIPER", ids) || ids != std::vector<uint8_t>({21})) {
        return 9;
    }

    for (const std::string language : {"id", "vi"}) {
        config.language = language;
        config.duration_max_tokens = 256;
        for (bool compact : {false, true}) {
            const std::string fallback_path = "sano_frontend_fallback_test.snl";
            if (!(compact ? write_test_snl2(fallback_path, language)
                          : write_test_lexicon(fallback_path, language))) return 10;
            inflect::SanoFrontend fallback;
            if (!fallback.load_lexicon(fallback_path, config)) return 11;
            const auto spelled = fallback.process("hello Sano Piperlite!", config);
            const std::vector<uint8_t> expected = {
                14, 59, 3, 31, 3, 14, 3, 26, 3, 27, 3,
                21, 22, 4,
            };
            if (!spelled.ok || spelled.phoneme_ids != expected ||
                spelled.spelled_words != std::vector<std::string>({"Sano"}) ||
                spelled.approximated_words != std::vector<std::string>({"Piperlite"}) ||
                spelled.oov_words != std::vector<std::string>({"Sano", "Piperlite"}) ||
                !spelled.unpronounceable_words.empty()) return 12;
            if (spelled.tokens.size() != 3 + expected.size() * 2 ||
                spelled.tokens.front() != 1 || spelled.tokens.back() != 2) return 13;
            for (size_t i = 0; i < expected.size(); ++i) {
                if (spelled.tokens[2 + i * 2] != expected[i] ||
                    spelled.tokens[3 + i * 2] != 0) return 14;
            }
            const auto accented = fallback.process("Sể2", config);
            if (!accented.ok || accented.phoneme_ids !=
                std::vector<uint8_t>({31, 3, 61, 3, 27})) return 15;
            const auto failed = fallback.process("hello Saz!", config);
            if (failed.ok || !failed.tokens.empty() ||
                !failed.spelled_words.empty() ||
                failed.unpronounceable_words != std::vector<std::string>({"Saz"})) return 16;
            // Failed spelling must not leak the successfully spelled prefix.
            if (failed.phoneme_ids != std::vector<uint8_t>({14, 59, 4})) return 17;
            config.duration_max_tokens = 8;
            const auto too_long = fallback.process("Sano", config);
            if (too_long.ok || !too_long.tokens.empty()) return 18;
            config.duration_max_tokens = 256;
            const auto acronym = fallback.process("SA", config);
            if (!acronym.ok || acronym.phoneme_ids != std::vector<uint8_t>({31, 3, 14}) ||
                acronym.spelled_words != std::vector<std::string>({"SA"})) return 19;
            std::remove(fallback_path.c_str());

            const std::string phonetic_path = "sano_frontend_phonetic_test.snl";
            if (!(compact ? write_test_snl2(phonetic_path, language, true)
                          : write_test_lexicon(phonetic_path, language, true))) return 20;
            inflect::SanoFrontend phonetic;
            if (!phonetic.load_lexicon(phonetic_path, config)) return 21;
            const auto compound = phonetic.process("Sano Piperlite!", config);
            if (!compound.ok || compound.phoneme_ids !=
                std::vector<uint8_t>({31, 14, 26, 27, 3, 28, 21, 28, 59, 30, 24, 21, 32, 4}) ||
                !compound.spelled_words.empty() || compound.approximated_words.size() != 2) return 22;
            const auto guessed = phonetic.process("Kinano", config);
            const std::vector<uint8_t> expected_guess = language == "vi"
                ? std::vector<uint8_t>({23, 120, 21, 26, 120, 14, 26, 120, 27})
                : std::vector<uint8_t>({23, 21, 26, 120, 14, 26, 27});
            if (!guessed.ok || guessed.phoneme_ids != expected_guess ||
                !guessed.spelled_words.empty()) return 23;
            const auto digraph = phonetic.process("Ngino", config);
            const std::vector<uint8_t> expected_digraph = language == "vi"
                ? std::vector<uint8_t>({44, 120, 21, 26, 120, 27})
                : std::vector<uint8_t>({44, 120, 21, 26, 27});
            if (!digraph.ok || digraph.phoneme_ids != expected_digraph) return 24;
            const auto adjacent = phonetic.process("Kiano", config);
            const std::vector<uint8_t> expected_adjacent = language == "vi"
                ? std::vector<uint8_t>({23, 120, 21, 14, 26, 120, 27})
                : std::vector<uint8_t>({23, 21, 120, 14, 26, 27});
            if (!adjacent.ok || adjacent.phoneme_ids != expected_adjacent) return 26;
            const auto unavailable = phonetic.process("Kiz", config);
            if (unavailable.ok || !unavailable.phoneme_ids.empty() ||
                !unavailable.tokens.empty()) return 25;
            std::remove(phonetic_path.c_str());
        }
    }

    std::remove(path.c_str());
    std::remove(snl2_path.c_str());
    return 0;
}
