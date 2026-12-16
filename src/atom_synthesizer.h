#pragma once
#include "atom_model.h"
#include "atom_dsp.h"
#include "atom_frontend.h"
#include "inflect-nano.h"

namespace inflect {
struct AtomSynthParams {
    int speaker = 0;
    int max_frames = 4096;
    uint32_t seed = 7717;
    bool exact_dsp = false;
    bool table_activations = false;
    AtomModel::Precision precision = AtomModel::Precision::F32;
    AtomFastOptions fast;
};

// Sentence-at-a-time network/DSP. Callbacks borrow <=512 float samples;
// discard any earlier sentences when false is returned, including cancellation.
class AtomSynthesizer {
public:
    bool load(const std::string& model_path,const std::string& lexicon_path);
    bool synthesize(const std::string& text,const AtomSynthParams& params,AudioCallback callback);
private:
    AtomModel model_;
    AtomFrontend frontend_;
    bool loaded_ = false;
};
} // namespace inflect
