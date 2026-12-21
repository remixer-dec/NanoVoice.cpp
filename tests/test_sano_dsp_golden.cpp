// Replays golden/sano-<voice> (tools/dump-sano-golden.py) through SanoModel:
// durations, nano mel frames, synth controls and audio. Each stage also runs
// from the reference's own input, so an error is attributed to one stage.
#include "parallel.h"
#include "sano_model.h"

#include "../ggml/include/ggml-cpu.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <regex>
#include <string>
#include <vector>

using namespace inflect;

namespace {
bool g_ok = true;

template<class T> bool read_raw(const std::string& path, std::vector<T>& out) {
    std::ifstream in(path, std::ios::binary);
    if (!in) return false;
    std::vector<char> bytes((std::istreambuf_iterator<char>(in)), {});
    out.resize(bytes.size() / sizeof(T));
    std::memcpy(out.data(), bytes.data(), out.size() * sizeof(T));
    return true;
}

// Network tensors: max error relative to the reference peak. Audio: SNR.
template<class A, class B>
void compare(const std::string& label, const A& got, const B& want, double tolerance, double min_snr_db = 0) {
    if (got.size() != want.size()) {
        std::printf("FAIL %-28s size %zu != %zu\n", label.c_str(), got.size(), want.size());
        g_ok = false;
        return;
    }
    double peak = 1e-12, err = 0, signal = 1e-30, noise = 1e-30;
    for (size_t i = 0; i < want.size(); ++i) {
        const double d = static_cast<double>(got[i]) - want[i];
        peak = std::max(peak, std::abs(static_cast<double>(want[i])));
        err = std::max(err, std::abs(d));
        signal += static_cast<double>(want[i]) * want[i];
        noise += d * d;
    }
    const double snr = 10 * std::log10(signal / noise);
    const bool pass = min_snr_db > 0 ? snr >= min_snr_db : err / peak <= tolerance;
    std::printf("%s %-28s max_err=%.3g rel=%.3g snr=%.1fdB\n", pass ? "ok  " : "FAIL", label.c_str(), err,
                err / peak, snr);
    g_ok &= pass;
}
// Pitch is the most audible control: f0 = 200 exp(h0 / 2), so a small error
// in h0 is a large pitch error. Reported, not judged: quantized files differ.
void report_pitch(const std::string& label, const SanoFloats& got, const std::vector<float>& want) {
    double sum = 0, worst = 0;
    int voiced = 0, flips = 0;
    for (size_t f = 0; f + SanoDsp::kControls <= std::min(got.size(), want.size()); f += SanoDsp::kControls) {
        flips += (got[f + 1] > 0) != (want[f + 1] > 0);
        if (want[f + 1] <= 0) continue;
        const double cents = 600.0 / std::log(2.0) * (got[f] - want[f]);
        sum += cents * cents, worst = std::max(worst, std::abs(cents)), ++voiced;
    }
    std::printf("info %-28s f0 rms=%.1f max=%.1f cents, voicing flips=%d/%zu\n", label.c_str(),
                voiced ? std::sqrt(sum / voiced) : 0.0, worst, flips, want.size() / SanoDsp::kControls);
}

AudioCallback append_to(std::vector<float>& out) {
    return [&out](const float* audio, size_t count) { out.insert(out.end(), audio, audio + count); };
}
} // namespace

int main(int argc, char** argv) {
    if (argc < 3) {
        std::puts("usage: test-sano-dsp-golden MODEL.gguf GOLDEN_DIR");
        return 2;
    }
    const std::string dir = argv[2];
    ModelLoader loader;
    SanoModel model;
    if (!loader.open(argv[1]) || !model.configure(loader)) return 1;
    ggml_backend_t backend = ggml_backend_cpu_init();
    std::ifstream manifest_file(dir + "/manifest.json");
    const std::string manifest((std::istreambuf_iterator<char>(manifest_file)), {});
    const std::regex name_pattern("\"name\": \"([a-z_]+)\"");
    int cases = 0;
    for (std::sregex_iterator it(manifest.begin(), manifest.end(), name_pattern), end; it != end; ++it, ++cases) {
        const std::string name = (*it)[1], base = dir + "/" + name;
        std::vector<int32_t> ids, durations;
        std::vector<float> controls, audio, mel;
        if (!read_raw(base + ".ids.i32", ids) || !read_raw(base + ".durations.i32", durations) ||
            !read_raw(base + ".controls.f32", controls) || !read_raw(base + ".audio.f32", audio)) {
            std::printf("missing golden case %s\n", name.c_str());
            return 1;
        }
        const int frames = static_cast<int>(controls.size() / SanoDsp::kControls);
        const SanoDsp& dsp = model.dsp();
        SanoFloats got_controls;
        if (model.config().graph == SanoGraph::Tiny) {
            SanoFloats states;
            const auto got = dsp.tiny_durations(ids, 1.0f, 1 << 20, states);
            compare(name + "/durations", got, durations, 0);
            got_controls = dsp.tiny_controls(states, durations);
        } else {
            read_raw(base + ".mel.f32", mel);
            loader.select({"duration.", "acoustic."});
            const auto got = model.predict_durations(loader, ids, 1.0f, backend);
            compare(name + "/durations", got, durations, 0);
            const SanoFrontOutput front = model.predict_latent(loader, ids, durations, backend);
            loader.release_selected();
            compare(name + "/mel", front.latent, mel, 1e-4);
            const int channels = static_cast<int>(mel.size() / frames);
            got_controls = dsp.mel_controls(mel.data(), channels, frames);
            // From the model's own mel: front and network errors together.
            report_pitch(name + "/pitch_front", dsp.mel_controls(front.latent.data(), channels, frames), controls);
        }
        compare(name + "/controls", got_controls, controls, 1e-4);
        report_pitch(name + "/pitch", got_controls, controls);
        std::vector<float> rendered;
        dsp.render(controls.data(), frames, append_to(rendered));
        compare(name + "/render", rendered, audio, 0, 40);
        // End to end from the ids, both cores; must equal one core exactly.
        std::vector<float> whole, cores_audio;
        model.synthesize(loader, ids, 1.0f, backend, append_to(whole));
        compare(name + "/audio", whole, audio, 0, 30);
        {
            ParallelScope cores;
            model.synthesize(loader, ids, 1.0f, backend, append_to(cores_audio));
            const bool same = cores_audio == whole;
            std::printf("%s %s/two-cores identical\n", same ? "ok  " : "FAIL", name.c_str());
            g_ok &= same;
        }
        if (const char* out = std::getenv("SANO_GOLDEN_WAV_DIR")) {
            std::ofstream raw(std::string(out) + "/" + name + ".f32", std::ios::binary);
            raw.write(reinterpret_cast<const char*>(whole.data()), whole.size() * sizeof(float));
        }
    }
    ggml_backend_free(backend);
    g_ok &= cases > 0;
    std::puts(g_ok ? "sano dsp golden: PASS" : "sano dsp golden: FAIL");
    return g_ok ? 0 : 1;
}
