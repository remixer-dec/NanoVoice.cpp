#pragma once
#include "inflect-nano.h"
#include "model_loader.h"
#include "sano_config.h"
#include <vector>

namespace inflect {

// Piperlite's neural decoder: the acoustic front's hidden states to audio, 256 samples each. It
// runs as a pipeline in which every layer keeps only the few frames its
// window spans, so memory does not grow with the sentence and nothing is
// computed twice. The samples are those of one pass over the whole sentence.
class SanoPiperDecoder {
public:
    void configure(const SanoConfig& config) { config_ = config; }
    // `hidden` is [channel][frame]. Audio reaches `sink` in short blocks; on
    // failure or cancellation the rest is missing and the result is false.
    bool decode(ModelLoader& loader, const std::vector<float>& hidden, int frames, const AudioCallback& sink) const;
private:
    SanoConfig config_;
};

} // namespace inflect
