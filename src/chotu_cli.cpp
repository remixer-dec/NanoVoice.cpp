#include "chotu_cli.h"
#include "atom_symbols.h"
#include "chotu_synthesizer.h"
#include "utils.h"
#include <algorithm>
#include <cstdio>
#include <stdexcept>
#include <string>

namespace inflect {
int chotu_main(int argc, char** argv) {
    try {
        std::string model_path, lexicon_path, text, phonemes, output = "output.wav", voice = "af_heart";
        for (int i = 1; i < argc; ++i) {
            const std::string option = argv[i];
            auto value = [&]() -> std::string {
                if (i + 1 >= argc) throw std::invalid_argument("missing value for " + option);
                return argv[++i];
            };
            if (option == "--model-family") { if (value() != "chotu") throw std::invalid_argument("expected --model-family chotu"); }
            else if (option == "--chotu-model") model_path = value();
            else if (option == "--chotu-lexicon") lexicon_path = value();
            else if (option == "-t") text = value();
            else if (option == "--phonemes") phonemes = value();
            else if (option == "--voice") voice = value();
            else if (option == "-o") output = value();
            else if (option == "-j" || option == "--threads") value();
            else if (option == "--help" || option == "-h") {
                std::puts("--chotu-model MODEL.gguf (--chotu-lexicon lexicon.alx -t TEXT | --phonemes PHONES)\n"
                          "  --voice af_heart|af_bella|af_nicole|am_adam|am_fenrir|am_michael|bf_emma|bm_lewis\n"
                          "  -o audio.wav");
                return 0;
            } else throw std::invalid_argument("unknown Chotu option: " + option);
        }
        if (model_path.empty()) throw std::invalid_argument("--chotu-model is required");
        if (text.empty() == phonemes.empty()) throw std::invalid_argument("choose exactly one of -t, --phonemes");
        if (!text.empty() && lexicon_path.empty()) throw std::invalid_argument("text requires --chotu-lexicon");
        const uint32_t start = runtime_now_ms();
        ChotuSynthesizer synth;
        if (!synth.load(model_path, text.empty() ? "" : lexicon_path)) return 1;
        const auto& voices = synth.model().voices();
        const auto it = std::find(voices.begin(), voices.end(), voice);
        if (it == voices.end()) throw std::invalid_argument("unknown Chotu voice: " + voice);
        const int index = static_cast<int>(it - voices.begin());
        std::vector<float> wave;
        auto collect = [&](const float* samples, size_t count) { wave.insert(wave.end(), samples, samples + count); };
        const bool ok = text.empty() ? synth.synthesize_ids(atom_phoneme_ids(phonemes), index, collect)
                                     : synth.synthesize(text, index, collect);
        if (!ok) return 1;
        if (!write_wav(output, wave, 24000)) throw std::runtime_error("cannot write WAV: " + output);
        const uint32_t elapsed = runtime_now_ms() - start;
        std::fprintf(stderr, "[Chotu] wrote %s samples=%zu elapsed_ms=%u RTF=%.4f\n",
                     output.c_str(), wave.size(), elapsed, elapsed * 24.0 / wave.size());
        return 0;
    } catch (const std::exception& error) {
        std::fprintf(stderr, "[Chotu] %s\n", error.what());
        return 1;
    }
}
} // namespace inflect
