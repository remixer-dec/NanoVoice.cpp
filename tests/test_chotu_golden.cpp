// Replays golden/chotu-v0.3 (tools/dump-chotu-golden.py) through ChotuModel and
// compares every probed intermediate, the carried state and the audio.
#include "chotu_model.h"
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <cstdio>
#include <fstream>
#include <map>
#include <sstream>
#include <string>
#include <vector>

using namespace inflect;

namespace {
std::string g_dir;
bool g_ok = true;
std::map<std::string, std::vector<float>> g_probes;

bool read_raw(const std::string& base, std::vector<float>& out) {
    for (const char* ext : {".f32", ".i32"}) {
        std::ifstream in(base + ext, std::ios::binary);
        if (!in) continue;
        std::vector<char> bytes((std::istreambuf_iterator<char>(in)), {});
        out.resize(bytes.size() / 4);
        for (size_t i = 0; i < out.size(); ++i) {
            if (ext[1] == 'f') std::memcpy(&out[i], &bytes[i * 4], 4);
            else { int32_t v; std::memcpy(&v, &bytes[i * 4], 4); out[i] = static_cast<float>(v); }
        }
        return true;
    }
    return false;
}

// Network tensors are judged by error relative to the reference peak. The
// vocoder integrates f0 into phase across frames, so ~1e-6 upstream rounding
// grows into ~1e-3 sample differences; synthesis outputs are judged by SNR.
void compare(const std::string& label, const std::vector<float>& got, const std::vector<float>& want,
             double tolerance, double min_snr_db = 0) {
    if (got.size() != want.size()) {
        std::printf("FAIL %-32s size %zu != %zu\n", label.c_str(), got.size(), want.size());
        g_ok = false; return;
    }
    double peak = 1e-12, err = 0, signal = 1e-30, noise = 1e-30;
    size_t changed = 0; // elements off by more than 0.5, e.g. durations in frames
    for (size_t i = 0; i < want.size(); ++i) {
        const double d = static_cast<double>(got[i]) - want[i];
        peak = std::max(peak, std::abs(static_cast<double>(want[i])));
        err = std::max(err, std::abs(d));
        signal += static_cast<double>(want[i]) * want[i];
        noise += d * d;
        changed += std::abs(d) > 0.5;
    }
    const double snr = 10 * std::log10(signal / noise);
    const bool pass = min_snr_db > 0 ? snr >= min_snr_db : err / peak <= tolerance;
    if (!pass || std::getenv("CHOTU_VERBOSE"))
        std::printf("%s %-32s max_err=%.3g rel=%.3g snr=%.1fdB changed=%zu/%zu\n", pass ? "ok  " : "FAIL",
                    label.c_str(), err, err / peak, snr, changed, want.size());
    g_ok &= pass;
}

std::vector<float> channel_major(const float* data, int frames, int channels) {
    std::vector<float> out(static_cast<size_t>(frames) * channels);
    for (int f = 0; f < frames; ++f)
        for (int c = 0; c < channels; ++c) out[c * frames + f] = data[f * channels + c];
    return out;
}
} // namespace

int main(int argc, char** argv) {
    const std::string model_path = argc > 1 ? argv[1] : "models/chotu-v0.3-f32.gguf";
    g_dir = argc > 2 ? argv[2] : "golden/chotu-v0.3";
    ChotuModel model;
    model.load(model_path);
    chotu_set_probe([](const char* name, const std::vector<float>& v, void*) { g_probes[name] = v; }, nullptr);
    for (const char* name : {"hello", "hello_lewis", "long"}) {
        std::ifstream script(g_dir + "/" + name + "/chunks.txt");
        if (!script) { std::printf("missing golden case %s\n", name); return 1; }
        std::string voice_name, line;
        std::getline(script, voice_name);
        int voice = -1;
        for (size_t i = 0; i < model.voices().size(); ++i) if (model.voices()[i] == voice_name) voice = i;
        ChotuState state; state.reset();
        std::vector<float> audio;
        for (int chunk = 0; std::getline(script, line); ++chunk) {
            std::istringstream fields(line);
            int commit; fields >> commit;
            std::vector<int32_t> ids; for (int id; fields >> id;) ids.push_back(id);
            const size_t before = audio.size();
            g_probes.clear();
            model.step(ids, commit, model.voice(voice), state, audio);
            const std::string prefix = g_dir + "/" + name + "/chunk" + std::to_string(chunk) + "/";
            const std::string label = std::string(name) + "/" + std::to_string(chunk) + "/";
            std::vector<float> want;
            for (const auto& [probe, got] : g_probes)
                if (read_raw(prefix + probe, want))
                    compare(label + probe, got, want, 2e-4, probe.rfind("voc_pulse", 0) == 0 ||
                            probe.rfind("voc_spec", 0) == 0 || probe == "voc_frames" ? 40 : 0);
            if (read_raw(prefix + "audio", want))
                compare(label + "audio", std::vector<float>(audio.begin() + before, audio.end()), want, 0, 40);
            if (read_raw(prefix + "state_enc_kv", want))
                compare(label + "state_enc_kv", {state.enc_kv.begin(), state.enc_kv.end()}, want, 2e-4);
            if (read_raw(prefix + "state_dec_kv", want))
                compare(label + "state_dec_kv", {state.dec_kv.begin(), state.dec_kv.end()}, want, 2e-4);
            if (read_raw(prefix + "state_stem_buf", want))
                compare(label + "state_stem_buf", channel_major(state.stem.data(), 3, 88), want, 2e-4);
            if (read_raw(prefix + "state_conv_buf", want))
                compare(label + "state_conv_buf", channel_major(state.conv.data(), 90, 120), want, 2e-4);
            if (read_raw(prefix + "state_ola_tail", want))
                compare(label + "state_ola_tail", {state.ola_tail.begin(), state.ola_tail.end()}, want, 0, 40);
            if (read_raw(prefix + "state_phase_state", want))
                compare(label + "state_phase", {state.phase}, want, 1e-3);
        }
        std::vector<float> want;
        if (read_raw(g_dir + "/" + name + "/audio", want)) compare(std::string(name) + "/audio", audio, want, 0, 40);
    }
    std::puts(g_ok ? "chotu golden: PASS" : "chotu golden: FAIL");
    return g_ok ? 0 : 1;
}
