#pragma once

#include "sano_config.h"
#include "sano_dsp.h"
#include "sano_piper_decoder.h"

#include <cstdint>
#include <cmath>
#include <vector>

namespace inflect {

// Duration/acoustic front output: nano mel frames, or Piperlite's hidden
// states, which its decoder widens to latents block by block (4x smaller).
struct SanoFrontOutput {
    std::vector<int32_t> durations;
    std::vector<float> latent; // GGML/channel-major [channels][frames]
    int frames = 0;
    int channels = 0;
};

// Routes a Sano voice through its graph (SanoConfig::graph): the shared
// duration/acoustic front feeds the Piperlite decoder (piperlite) or the
// harmonic-plus-noise synthesizer (nano); tiny voices go straight to SanoDsp.
class SanoModel {
public:
    SanoModel() = default;

    bool configure(ModelLoader& loader);

    std::vector<int32_t> predict_durations(
        ModelLoader& loader,
        const std::vector<int32_t>& token_ids,
        float speaking_rate,
        ggml_backend_t backend) const;

    SanoFrontOutput predict_latent(
        ModelLoader& loader,
        const std::vector<int32_t>& token_ids,
        const std::vector<int32_t>& durations,
        ggml_backend_t backend) const;

    // Audio goes to sink in order, in chunks as it is computed.
    bool synthesize(
        ModelLoader& loader,
        const std::vector<int32_t>& token_ids,
        float speaking_rate,
        ggml_backend_t backend,
        const AudioCallback& sink);

    const SanoConfig& config() const { return config_; }
    const SanoDsp& dsp() const { return dsp_; }

private:
    SanoConfig config_;
    SanoPiperDecoder decoder_;
    SanoDsp dsp_;
};

} // namespace inflect
