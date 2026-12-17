#include "chotu_synthesizer.h"
#include "memory_trace.h"
#include <algorithm>
#include <cctype>
#include <cstdio>
#include <stdexcept>

namespace inflect {
bool ChotuSynthesizer::load(const std::string& model_path, const std::string& lexicon_path) {
    loaded_ = false;
    try {
        const uint32_t started = runtime_now_ms();
        model_.load(model_path);
        const uint32_t model_loaded = runtime_now_ms();
        if (!lexicon_path.empty()) frontend_.load(lexicon_path);
        state_.reset();
        loaded_ = true;
        std::fprintf(stderr, "[Chotu] load model_ms=%u lexicon_ms=%u\n",
                     model_loaded - started, runtime_now_ms() - model_loaded);
    } catch (const std::exception& error) {
        std::fprintf(stderr, "[Chotu] load failed: %s\n", error.what());
    }
    return loaded_;
}

bool ChotuSynthesizer::synthesize_ids(const std::vector<int32_t>& ids, int voice, AudioCallback callback) {
    if (!loaded_ || !callback || ids.size() < 3) return false;
    try {
        state_.reset();
        std::vector<float> audio;
        std::vector<int32_t> chunk;
        for (size_t pos = 0; pos < ids.size();) {
            if (runtime_cancelled()) return false;
            const size_t commit = std::min<size_t>(ChotuModel::kChunk, ids.size() - pos);
            const size_t end = std::min(ids.size(), pos + commit + ChotuModel::kLookahead);
            chunk.assign(ids.begin() + pos, ids.begin() + end);
            audio.clear();
            model_.step(chunk, static_cast<int>(commit), model_.voice(voice), state_, audio);
            if (!audio.empty()) callback(audio.data(), audio.size());
            pos += commit;
#if defined(INFLECT_LOW_MEMORY)
            runtime_cooperate();
#endif
        }
    } catch (const std::exception& error) {
        std::fprintf(stderr, "[Chotu] synthesis failed: %s\n", error.what());
        return false;
    }
    return !runtime_cancelled();
}

bool ChotuSynthesizer::synthesize(const std::string& text, int voice, AudioCallback callback) {
    if (!loaded_ || !callback) return false;
    try {
        size_t cursor = 0, sentences = 0, samples = 0;
        const uint32_t started = runtime_now_ms();
        AudioCallback counted = [&](const float* data, size_t count) { samples += count; callback(data, count); };
        while (cursor < text.size()) {
            while (cursor < text.size() && std::isspace(static_cast<unsigned char>(text[cursor]))) ++cursor;
            if (cursor == text.size()) break;
            const std::string sentence = atom_next_sentence(text, cursor);
            const uint32_t sentence_started = runtime_now_ms();
            const auto front = frontend_.process(sentence);
            for (const auto& word : front.spelled_words)
                std::fprintf(stderr, "[ChotuFrontend] spelling fallback: %s\n", word.c_str());
            if (front.tokens.size() < 3) continue;
            if (!synthesize_ids(front.tokens, voice, counted)) return false;
            std::fprintf(stderr, "[ChotuStage] sentence=%zu tokens=%zu elapsed_ms=%u\n",
                         ++sentences, front.tokens.size(), runtime_now_ms() - sentence_started);
        }
        const uint32_t elapsed = runtime_now_ms() - started;
        std::fprintf(stderr, "[ChotuStage] total_samples=%zu elapsed_ms=%u RTF=%.4f\n",
                     samples, elapsed, samples ? elapsed * 24.0 / samples : 0);
        mem_trace_heap("Chotu synthesis complete");
        return samples != 0;
    } catch (const std::exception& error) {
        std::fprintf(stderr, "[Chotu] synthesis failed: %s\n", error.what());
        return false;
    }
}
} // namespace inflect
