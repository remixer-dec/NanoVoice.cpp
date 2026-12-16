#pragma once
#include "atom_model.h"
#include <vector>

namespace inflect {
// Float output halves PSRAM use; the exact renderer still computes in double.
struct AtomAudio {
    AtomFloats harmonic, noise, sum;
};

// Desktop oracle. All DSP calculations, FFTs and FIR accumulation use double.
class AtomDspExact {
public:
    AtomAudio render(const AtomModel& model, const AtomFeatures& features,
                     const std::vector<float>& noise) const;
};

struct AtomFastOptions {
    int control_step = 15;
    float prune_db = 60;
    // Experimental until measured. Time-domain FIR is the conservative path.
    bool fold_harmonic_fir = false;
    bool fold_noise_fir = false;
    // The FIR is linear, so by default only the sum is filtered. Diagnostics
    // that compare each branch against the exact renderer must filter both.
    bool filter_branches = false;
    uint32_t noise_seed = 7717;
};
struct AtomFastStats {
    size_t blocks = 0, skipped_blocks = 0, kept_harmonics = 0;
    size_t skipped_samples = 0;
};
class AtomDspFast {
public:
    // Empty noise generates the integer source on demand in a 1024-sample
    // ring, including the reflected edges. Saved noise supports host parity.
    AtomAudio render(const AtomModel& model, const AtomFeatures& features,
                     const std::vector<float>& noise,
                     const AtomFastOptions& options = {},
                     AtomFastStats* stats = nullptr) const;
};
std::vector<float> atom_fast_noise(size_t samples, uint32_t seed);

// Read the saved F32 feature contract independently of the acoustic network.
AtomFeatures atom_read_features(const std::string& directory, int speaker);
std::vector<float> atom_read_f32(const std::string& path);
void atom_validate_features(const AtomFeatures& features);
} // namespace inflect
