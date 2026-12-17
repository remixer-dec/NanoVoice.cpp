#pragma once
#include "atom_model.h"
#include <array>
#include <cstdint>
#include <map>
#include <string>
#include <vector>

namespace inflect {
using ChotuFloats = AtomFloats;

// Carried between streaming calls, as in the reference ONNX loop. Caches hold
// RoPE-rotated keys and raw values, [loop][k/v][head][slot][head_dim].
// Vocoder buffers are frame-major ([frame][channel]), unlike ONNX.
struct ChotuState {
    ChotuFloats enc_kv, dec_kv;
    std::array<float,3*88> stem{};
    std::array<float,90*120> conv{}; // blocks' 6, 12, 24 and 48 frame tails
    std::array<float,212> ola_tail{};
    float phase = 0;
    int64_t enc_pos = 0, dec_pos = 0, noise_pos = 0;
    void reset();
};

// Chotu-TTS v0.3: weight-tied streaming transformer predictor plus a
// source-filter FFT vocoder. Every call commits `commit` phonemes of `ids`;
// the rest are lookahead that is recomputed by the next call.
class ChotuModel {
public:
    static constexpr int kVoices = 8, kVoiceWidth = 224, kHop = 300;
    static constexpr int kChunk = 8, kLookahead = 8;
    void load(const std::string& path);
    const std::vector<std::string>& voices() const { return voices_; }
    const float* voice(int index) const;
    // Appends commit-frames*300 samples to `audio`.
    void step(const std::vector<int32_t>& ids, int commit, const float* voice,
              ChotuState& state, std::vector<float>& audio) const;
private:
    const ChotuFloats& w(const std::string& name) const;
    std::map<std::string, ChotuFloats> weights_;
    std::vector<std::string> voices_;
    std::vector<float> twiddles_; // 512-point FFT, cos/sin interleaved
};

// Optional probe of intermediate tensors for golden comparison (tests only).
using ChotuProbe = void (*)(const char* name, const std::vector<float>& values, void* user);
void chotu_set_probe(ChotuProbe probe, void* user);
} // namespace inflect
