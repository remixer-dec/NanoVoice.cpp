// Input statistics for tools/quantize_{chotu,atom,sano}.py --stats: for every
// matrix, the number of input rows n, sum(x) and sum(x x^T) over all rows it
// sees while synthesizing TEXT_FILE (one utterance per line) with every voice.
//
// Output, per matrix: "name in n\n", then in float64 sums, then in*in
// float64 products.
#include "atom_frontend.h"
#include "chotu_synthesizer.h"
#include "inflect-nano.h"
#include "sano_dsp.h"
#include "vocoder_model.h"
#include "model_loader.h"
#include <algorithm>
#include <cstdio>
#include <fstream>
#include <map>
#include <string>
#include <vector>

using namespace inflect;

namespace {
struct Stats {
    int in = 0;
    int64_t n = 0;
    std::vector<double> sum, products;
};
std::map<std::string, Stats> g_stats;
std::map<std::string, int> g_widths;

void collect(const char* probe, const float* x, size_t count, void*) {
    if (std::string(probe).rfind("x:", 0) != 0) return;
    const std::string name = probe + 2;
    Stats& s = g_stats[name];
    if (!s.in) {
        s.in = g_widths.at(name);
        s.sum.assign(s.in, 0);
        s.products.assign(static_cast<size_t>(s.in) * s.in, 0);
    }
    const int in = s.in;
    // Upper triangle here, mirrored once at the end.
    for (size_t r = 0; r + in <= count; r += in, ++s.n)
        for (int i = 0; i < in; ++i) {
            s.sum[i] += x[r + i];
            double* row = s.products.data() + static_cast<size_t>(i) * in;
            const double xi = x[r + i];
            for (int j = i; j < in; ++j) row[j] += xi * x[r + j];
        }
}

void mirror(Stats& s) {
    for (int i = 0; i < s.in; ++i)
        for (int j = 0; j < i; ++j)
            s.products[static_cast<size_t>(i) * s.in + j] = s.products[static_cast<size_t>(j) * s.in + i];
}

bool run_chotu(const char* model, const char* lexicon, const std::vector<std::string>& lines) {
    ChotuSynthesizer synth;
    if (!synth.load(model, lexicon)) return false;
    chotu_set_probe([](const char* name, const std::vector<float>& x, void*) {
        collect(name, x.data(), x.size(), nullptr);
    }, nullptr);
    for (int voice = 0; voice < ChotuModel::kVoices; ++voice)
        for (const auto& line : lines)
            if (!synth.synthesize(line, voice, [](const float*, size_t) {})) return false;
    chotu_set_probe(nullptr, nullptr);
    return true;
}

// The network alone: the DSP has no weights.
bool run_atom(const char* model_path, const char* lexicon, const std::vector<std::string>& lines) {
    AtomModel model;
    AtomFrontend frontend;
    model.load(model_path);
    frontend.load(lexicon);
    atom_set_probe(collect, nullptr);
    for (int speaker = 0; speaker < 6; ++speaker)
        for (const auto& line : lines) model.predict(frontend.process(line).tokens, speaker);
    atom_set_probe(nullptr, nullptr);
    return true;
}
// Sano: the Conv1d layers of the GGML graphs (Piperlite, the nano front) and
// the nano/tiny synth-control network. Transposed convolutions are not probed.
bool run_sano(const char* model, const char* lexicon, const std::vector<std::string>& lines) {
    Synthesizer::init_backend(1);
    Synthesizer synth;
    if (!synth.load_sano(model, lexicon)) return false;
    sano_set_probe(collect, nullptr);
    packed_conv::set_probe(collect, nullptr);
    for (const auto& line : lines)
        if (synth.synthesize_sano(line, SanoSynthParams{}).empty()) return false;
    sano_set_probe(nullptr, nullptr);
    packed_conv::set_probe(nullptr, nullptr);
    return true;
}
} // namespace

int main(int argc, char** argv) {
    const std::string family = argc > 1 ? argv[1] : "";
    if (argc != 6 || (family != "chotu" && family != "atom" && family != "sano")) {
        std::fprintf(stderr, "usage: %s chotu|atom|sano MODEL_F32.gguf LEXICON TEXT_FILE OUT.stats\n", argv[0]);
        return 2;
    }
    {
        // Matrix input widths: rows are the outermost dimension, so Atom's
        // [out, in, kernel] convolutions read in * kernel values per row.
        ModelLoader loader;
        if (!loader.open(argv[2]) || !loader.select({})) return 1;
        // A ".bias" gives the row count where GGML dropped a trailing 1.
        for (const auto& name : loader.tensor_names()) {
            const auto* t = loader.get_tensor(name);
            const size_t dot = name.rfind(".weight");
            const std::string bias_name = dot != std::string::npos && dot + 7 == name.size()
                ? name.substr(0, dot) + ".bias" : "";
            const auto* bias = loader.has_tensor(bias_name) ? loader.get_tensor(bias_name) : nullptr;
            g_widths[name] = ggml_nelements(t) /
                (bias ? ggml_nelements(bias) : t->ne[std::max(ggml_n_dims(t), 2) - 1]);
        }
    }
    std::vector<std::string> lines;
    std::ifstream text(argv[4]);
    for (std::string line; std::getline(text, line);)
        if (!line.empty()) lines.push_back(line);
    const auto run = family == "chotu" ? run_chotu : family == "atom" ? run_atom : run_sano;
    if (!run(argv[2], argv[3], lines)) return 1;

    std::FILE* out = std::fopen(argv[5], "wb");
    if (!out) return 1;
    for (auto& [name, s] : g_stats) {
        mirror(s);
        std::fprintf(out, "%s %d %lld\n", name.c_str(), s.in, static_cast<long long>(s.n));
        std::fwrite(s.sum.data(), sizeof(double), s.sum.size(), out);
        std::fwrite(s.products.data(), sizeof(double), s.products.size(), out);
        std::fprintf(stderr, "%-32s in=%3d rows=%lld\n", name.c_str(), s.in, static_cast<long long>(s.n));
    }
    return std::fclose(out) == 0 ? 0 : 1;
}
