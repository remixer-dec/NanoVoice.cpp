#pragma once
#include "atom_frontend.h"
#include "chotu_model.h"
#include "inflect-nano.h"

namespace inflect {
// Text -> Misaki phonemes (Atom's ALX2 frontend code; the phoneme
// vocabularies are identical) -> streaming Chotu calls. Each sentence starts from a fresh
// state; audio is emitted after every call (up to 32 phonemes), so playback
// can begin before the sentence is finished. Callbacks borrow the samples.
class ChotuSynthesizer {
public:
    bool load(const std::string& model_path, const std::string& lexicon_path);
    const ChotuModel& model() const { return model_; }
    bool synthesize(const std::string& text, int voice, AudioCallback callback);
    // Already framed IDs (leading and trailing 0), one utterance.
    bool synthesize_ids(const std::vector<int32_t>& ids, int voice, AudioCallback callback);
private:
    ChotuModel model_;
    AtomFrontend frontend_;
    ChotuState state_;
    bool loaded_ = false;
};
} // namespace inflect
