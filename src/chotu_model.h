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
    uint32_t stage_ms[4] = {}; // encoder, decoder, vocoder network, synthesis
    uint64_t matrix_cycles[4] = {}; // the stages' matrix time, fused input preparation included
    uint64_t attention_cycles = 0; // part of the decoder
    void reset();
};

// Chotu-TTS v0.3: weight-tied streaming transformer predictor plus a
// source-filter FFT vocoder. Every call commits `commit` phonemes of `ids`;
// the rest are lookahead that is recomputed by the next call.
class ChotuModel {
public:
    static constexpr int kVoices = 8, kVoiceWidth = 224, kHop = 300;
    // The reference streams 8 phonemes per call. The 8-phoneme lookahead
    // covers the encoder's receptive field (4 loops x 2 phonemes) and far
    // more than the decoder's 16 frames, so larger commits give the same
    // audio with less recomputed lookahead.
    static constexpr int kChunk = 32, kLookahead = 8;
    void load(const std::string& path);
    const std::vector<std::string>& voices() const { return voices_; }
    const float* voice(int index) const;
    // Appends commit-frames*300 samples to `audio`.
    void step(const std::vector<int32_t>& ids, int commit, const float* voice,
              ChotuState& state, std::vector<float>& audio) const;
private:
    // A matrix as stored in the GGUF, expanded row by row where it is used.
    struct Packed {
        int type = 0;
        bool flat = false; // Q2_K blocks run across rows
        size_t size = 0;   // logical values
        std::vector<uint8_t, AtomAllocator<uint8_t>> bytes;
    };
    const ChotuFloats& w(const std::string& name) const;
    // y[rows, out] = (accumulate ? y : 0) + load(...) . W^T + b, for the
    // matrix `name` and, for "*.weight", its "*.bias".
    void dense_into(const std::string& name, int rows, int in, int out, const AtomRowLoader& load,
                    float* y, bool accumulate = false) const;
    ChotuFloats dense(const ChotuFloats& x, int rows, int in, int out, const std::string& name) const;
    std::map<std::string, ChotuFloats> weights_;
    std::map<std::string, Packed> matrices_;
    std::vector<std::string> voices_;
    std::vector<float> twiddles_; // 512-point FFT, cos/sin interleaved
};

// Optional probe of intermediate tensors for golden comparison (tests only).
using ChotuProbe = void (*)(const char* name, const std::vector<float>& values, void* user);
void chotu_set_probe(ChotuProbe probe, void* user);
} // namespace inflect
