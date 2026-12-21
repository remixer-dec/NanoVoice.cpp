#pragma once

#include "atom_model.h"
#include "model_config.h"
#include "sano_config.h"

#include <array>
#include <cstdint>
#include <string>
#include <vector>

namespace inflect {

using SanoFloats = AtomFloats;

// The harmonic-plus-noise half of the nano and tiny Sano graphs (sanotts
// nano_dsp and nano_tiny). Per 256-sample frame a small network predicts 66
// controls: log pitch, a voicing logit, 40 harmonic and 24 noise band log
// envelopes. A fixed synthesizer renders up to 80 pitch-locked harmonics from
// per-frame wavetables, with minimum-phase harmonic phases, plus band-shaped
// noise overlap-added through an inverse FFT. All math is float; matrices
// use atom_matrix (both cores inside a ParallelScope).
class SanoDsp {
public:
    static constexpr int kControls = 66;

    bool load(ModelLoader& loader, const SanoConfig& config);

    // Nano: mel frames [mels][frames], channel-major -> controls [frames][66].
    SanoFloats mel_controls(const float* mel, int mels, int frames) const;
    // Tiny: framed ids -> frames per id (states keeps the token states).
    std::vector<int32_t> tiny_durations(const std::vector<int32_t>& ids, float length_scale,
                                        int max_frames, SanoFloats& states) const;
    SanoFloats tiny_controls(const SanoFloats& states, const std::vector<int32_t>& durations) const;
    // Controls [frames][66] -> (frames - 1) * 256 samples, clipped to [-1, 1],
    // passed to sink in order, a few thousand at a time.
    bool render(const float* controls, int frames, const AudioCallback& sink) const;

private:
    // Depthwise conv -> LayerNorm -> GELU MLP, gated residual (x += gamma * y).
    struct Dense { std::string name; SanoFloats w, b; int in = 0, out = 0; }; // name: weight tensor
    struct Block {
        SanoFloats dw_w, dw_b, norm_w, norm_b, gamma;
        Dense fc1, fc2;
        int kernel = 0, left = 0;
    };

    bool load_block(ModelLoader& loader, const std::string& prefix, int width, int kernel, int hidden, int left,
                    Block& block);
    void run_block(const Block& block, float* x, int frames, bool replicate) const;
    static bool read_dense(ModelLoader& loader, const std::string& prefix, int in, int out, Dense& layer);
    void dense(const Dense& layer, int rows, const AtomRowLoader& load, float* y) const;
    void harmonic_table(const float* control, float f0, float* spectrum, float* table) const;
    void noise_frame(const float* control, int frame, float* spectrum) const;

    int width_ = 0, vocab_ = 0;
    // Nano: input conv over normalized mel frames, blocks, final LayerNorm, head.
    Dense input_;
    int input_kernel_ = 0, input_left_ = 0;
    SanoFloats norm_w_, norm_b_;
    // Tiny: embedding, projection, token blocks, duration, position features,
    // frame blocks, head.
    SanoFloats embedding_, duration_w_, position_w_, position_b_;
    Dense projection_, head_;
    float duration_b_ = 0;
    int embedding_width_ = 0;
    std::vector<Block> token_blocks_, frame_blocks_; // nano uses frame_blocks_

    // Synthesizer tables.
    bool minphase_ = false;
    int noise_fft_ = 512;
    uint64_t seed_ = 7;
    std::array<float, 80> theta_{};
    SanoFloats twiddles_;       // cos/sin(2 pi k / 1024), k < 512
    SanoFloats minphase_bins_;  // [513][40]: harmonic band b's phase at bin k
    SanoFloats window_, norm_reciprocal_;
    std::vector<uint8_t> noise_lo_;
    SanoFloats noise_frac_;
};

// Calibration (tools/quant_calibrate.cpp): every matrix's input rows, as
// "x:<weight tensor>".
void sano_set_probe(AtomProbe probe, void* user);

} // namespace inflect
