#include "chotu_synthesizer.h"
#include "parallel.h"
#include <algorithm>
#include <cctype>
#include <cstdio>
#include <memory>
#include <stdexcept>

namespace inflect {
bool ChotuSynthesizer::load(const std::string& model_path, const std::string& lexicon_path) {
    loaded_ = false;
    try {
        const uint32_t started = runtime_now_ms();
        model_.load(model_path);
        const uint32_t model_loaded = runtime_now_ms();
        if (!lexicon_path.empty()) frontend_.load(lexicon_path);
        loaded_ = true;
        runtime_log("[Chotu] load model_ms=%u lexicon_ms=%u\n",
                     model_loaded - started, runtime_now_ms() - model_loaded);
    } catch (const std::exception& error) {
        runtime_log("[Chotu] load failed: %s\n", error.what());
    }
    return loaded_;
}

bool ChotuSynthesizer::synthesize_ids(const std::vector<int32_t>& ids, int voice, AudioCallback callback) {
    if (!loaded_ || !callback || ids.size() < 3) return false;
    try {
        ParallelScope parallel; // second core for the model's heavy loops
        // ~850 KB of attention caches, held only while speaking.
        const auto state = std::make_unique<ChotuState>();
        state->reset();
        std::vector<int32_t> chunk;
        for (size_t pos = 0; pos < ids.size();) {
            if (runtime_cancelled()) return false;
            const size_t commit = std::min<size_t>(ChotuModel::kChunk, ids.size() - pos);
            const size_t end = std::min(ids.size(), pos + commit + ChotuModel::kLookahead);
            chunk.assign(ids.begin() + pos, ids.begin() + end);
            std::vector<float> audio;
            model_.step(chunk, static_cast<int>(commit), model_.voice(voice), *state, audio);
            if (!audio.empty()) callback(audio.data(), audio.size());
            pos += commit;
#if defined(LOW_MEMORY_DEVICE)
            runtime_cooperate();
#endif
        }
    } catch (const std::exception& error) {
        runtime_log("[Chotu] synthesis failed: %s\n", error.what());
        return false;
    }
    return !runtime_cancelled();
}

bool ChotuSynthesizer::synthesize(const std::string& text, int voice, AudioCallback callback) {
    if (!loaded_ || !callback) return false;
    try {
        ParallelScope parallel; // one helper thread for all sentences
        size_t cursor = 0, samples = 0;
        const uint32_t started = runtime_now_ms();
        AudioCallback counted = [&](const float* data, size_t count) { samples += count; callback(data, count); };
        while (cursor < text.size()) {
            while (cursor < text.size() && std::isspace(static_cast<unsigned char>(text[cursor]))) ++cursor;
            if (cursor == text.size()) break;
            const std::string sentence = frontend_.next_sentence(text, cursor);
            const auto front = frontend_.process(sentence);
            for (const auto& word : front.spelled_words)
                runtime_log("[ChotuFrontend] spelling fallback: %s\n", word.c_str());
            if (front.tokens.size() < 3) continue;
            if (!synthesize_ids(front.tokens, voice, counted)) return false;
        }
        const uint32_t elapsed = runtime_now_ms() - started;
        runtime_log("[Chotu] samples=%zu elapsed_ms=%u RTF=%.4f\n",
                    samples, elapsed, samples ? elapsed * 24.0 / samples : 0);
        return samples != 0;
    } catch (const std::exception& error) {
        runtime_log("[Chotu] synthesis failed: %s\n", error.what());
        return false;
    }
}
} // namespace inflect
