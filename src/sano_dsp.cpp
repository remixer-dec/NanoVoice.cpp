#include "sano_dsp.h"

#include "fast_math.h"
#include "inflect-nano.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>

namespace inflect {
namespace {

constexpr int kHop = 256, kSampleRate = 24000, kHarmonics = 80, kHarmBands = 40, kNoiseBands = 24;
constexpr int kTable = 1024;           // wavetable points per period
constexpr int kPhaseBins = kTable / 2 + 1;

// Band position of a frequency, linear in mel: mel(f) / mel(Nyquist) * (bands - 1).
double band_position(double frequency, int bands) {
    const double position = std::log1p(frequency / 700.0) /
        std::log1p(0.5 * kSampleRate / 700.0) * (bands - 1);
    return std::clamp(position, 0.0, static_cast<double>(bands - 1));
}

// In-place radix-2 FFT of n <= 1024 interleaved complex values, exp(-i...)
// forward; tw holds cos/sin(2 pi k / 1024), k < 512.
void fft(float* x, int n, bool inverse, const float* tw) {
    for (int i = 1, j = 0; i < n; ++i) {
        int bit = n >> 1;
        for (; j & bit; bit >>= 1) j ^= bit;
        j ^= bit;
        if (i < j) { std::swap(x[2 * i], x[2 * j]); std::swap(x[2 * i + 1], x[2 * j + 1]); }
    }
    for (int len = 2; len <= n; len <<= 1) {
        const int step = 1024 / len, half = len / 2;
        for (int k = 0; k < half; ++k) {
            const float wr = tw[2 * k * step], wi = inverse ? tw[2 * k * step + 1] : -tw[2 * k * step + 1];
            for (int i = k; i < n; i += len) {
                float* a = x + 2 * i;
                float* b = x + 2 * (i + half);
                const float br = b[0] * wr - b[1] * wi, bi = b[0] * wi + b[1] * wr;
                b[0] = a[0] - br; b[1] = a[1] - bi;
                a[0] += br; a[1] += bi;
            }
        }
    }
}

// n real samples (n <= 1024) from bins 0..n/2 (interleaved), scaled by 1/n
// like numpy's irfft, through an n/2-point complex FFT. As in irfft, the
// imaginary parts of bins 0 and n/2 are ignored. spectrum is overwritten.
void inverse_real_fft(float* spectrum, float* out, int n, const float* tw) {
    const int half = n / 2, step = 1024 / n;
    spectrum[1] = spectrum[2 * half + 1] = 0.0f;
    for (int k = 0; k < half; ++k) {
        const float xr = spectrum[2 * k], xi = spectrum[2 * k + 1];
        const float cr = spectrum[2 * (half - k)], ci = -spectrum[2 * (half - k) + 1];
        const float dr = xr - cr, di = xi - ci, c = tw[2 * k * step], s = tw[2 * k * step + 1];
        const float odd_r = dr * c - di * s, odd_i = dr * s + di * c;
        out[2 * k] = (xr + cr) - odd_i;
        out[2 * k + 1] = (xi + ci) + odd_r;
    }
    fft(out, half, true, tw);
    const float scale = 1.0f / n;
    for (int i = 0; i < n; ++i) out[i] *= scale;
}

uint64_t splitmix64(uint64_t z) {
    z += 0x9E3779B97F4A7C15ull;
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
    return z ^ (z >> 31);
}

void layer_norm(const float* x, const SanoFloats& w, const SanoFloats& b, int width, float* y) {
    float mean = 0, variance = 0;
    for (int c = 0; c < width; ++c) mean += x[c];
    mean /= width;
    for (int c = 0; c < width; ++c) variance += (x[c] - mean) * (x[c] - mean);
    const float inv = 1.0f / std::sqrt(variance / width + 1e-5f);
    for (int c = 0; c < width; ++c) y[c] = (x[c] - mean) * inv * w[c] + b[c];
}

// Exact-erf GELU, as torch's default.
float gelu(float x) { return 0.5f * x * (1.0f + std::erf(x * 0.70710678f)); }

bool read(ModelLoader& loader, const std::string& name, size_t count, SanoFloats& out) {
    if (!loader.has_tensor(name)) {
        runtime_log("[SanoDsp] missing tensor %s\n", name.c_str());
        return false;
    }
    loader.read_f32(name, "sanotts", out);
    if (count && out.size() != count) {
        runtime_log("[SanoDsp] tensor %s has %zu values, expected %zu\n", name.c_str(), out.size(), count);
        return false;
    }
    return true;
}

AtomProbe g_probe = nullptr;
void* g_probe_user = nullptr;

bool read_vectors(ModelLoader& loader, const std::string& prefix, int in, int out, SanoFloats& w, SanoFloats& b) {
    return read(loader, prefix + ".weight", static_cast<size_t>(in) * out, w) &&
           read(loader, prefix + ".bias", out, b);
}

} // namespace

bool SanoDsp::load_block(ModelLoader& loader, const std::string& prefix, int width, int kernel, int hidden,
                         int left, Block& block) {
    block.kernel = kernel;
    block.left = left < 0 ? kernel / 2 : left;
    return kernel % 2 == 1 && hidden > 0 && block.left < kernel &&
           read_vectors(loader, prefix + ".dw", block.kernel, width, block.dw_w, block.dw_b) &&
           read(loader, prefix + ".norm.weight", width, block.norm_w) &&
           read(loader, prefix + ".norm.bias", width, block.norm_b) &&
           read_dense(loader, prefix + ".fc1", width, hidden, block.fc1) &&
           read_dense(loader, prefix + ".fc2", hidden, width, block.fc2) &&
           read(loader, prefix + ".gamma", width, block.gamma);
}

bool SanoDsp::load(ModelLoader& loader, const SanoConfig& config) {
    if (!loader.select({"dsp.", "tiny.", "synth."})) return false;
    bool ok = true;
    // Layer sizes are metadata: quantized tensors are stored as flat rows.
    const std::string net = config.graph == SanoGraph::Nano ? "sanotts.dsp." : "sanotts.tiny.";
    width_ = loader.get_i32(net + "width", 0);
    const int kernel = loader.get_i32(net + "kernel", 0), hidden = loader.get_i32(net + "hidden", 0);
    if (config.graph == SanoGraph::Nano) {
        input_kernel_ = loader.get_i32("sanotts.dsp.input_kernel", 0);
        ok = width_ > 0 && input_kernel_ > 0;
        if (ok) {
            input_left_ = loader.get_i32("sanotts.dsp.input_left", input_kernel_ / 2);
            ok = read_dense(loader, "dsp.input", config.acoustic_out_channels * input_kernel_, width_, input_) &&
                 read(loader, "dsp.norm.weight", width_, norm_w_) && read(loader, "dsp.norm.bias", width_, norm_b_);
        }
        frame_blocks_.resize(std::max<int32_t>(0, loader.get_i32("sanotts.dsp.blocks", 0)));
        for (size_t b = 0; ok && b < frame_blocks_.size(); ++b) {
            const std::string key = "sanotts.dsp.block" + std::to_string(b) + "_left";
            ok = load_block(loader, "dsp.blocks." + std::to_string(b), width_, kernel, hidden,
                            loader.get_i32(key, -1), frame_blocks_[b]);
        }
        ok = ok && !frame_blocks_.empty() && read_dense(loader, "dsp.head", width_, kControls, head_);
    } else {
        embedding_width_ = loader.get_i32("sanotts.tiny.embedding", 0);
        vocab_ = config.duration_vocab;
        ok = width_ > 0 && embedding_width_ > 0;
        if (ok) {
            SanoFloats bias;
            ok = read(loader, "tiny.embedding.weight", static_cast<size_t>(vocab_) * embedding_width_, embedding_) &&
                 read_dense(loader, "tiny.input_proj", embedding_width_, width_, projection_) &&
                 read_vectors(loader, "tiny.duration", width_, 1, duration_w_, bias) &&
                 read_vectors(loader, "tiny.position", 3, width_, position_w_, position_b_) &&
                 read_dense(loader, "tiny.head", width_, kControls, head_);
            if (ok) duration_b_ = bias[0];
        }
        token_blocks_.resize(std::max<int32_t>(0, loader.get_i32("sanotts.tiny.token_blocks", 0)));
        frame_blocks_.resize(std::max<int32_t>(0, loader.get_i32("sanotts.tiny.frame_blocks", 0)));
        for (size_t b = 0; ok && b < token_blocks_.size(); ++b)
            ok = load_block(loader, "tiny.token_blocks." + std::to_string(b), width_, kernel, hidden, -1,
                            token_blocks_[b]);
        for (size_t b = 0; ok && b < frame_blocks_.size(); ++b)
            ok = load_block(loader, "tiny.frame_blocks." + std::to_string(b), width_, kernel, hidden, -1,
                            frame_blocks_[b]);
    }
    SanoFloats theta;
    ok = ok && read(loader, "synth.theta", kHarmonics, theta);
    loader.release_selected();
    if (!ok || loader.get_i32("sanotts.synth.harm_bands", 0) != kHarmBands ||
        loader.get_i32("sanotts.synth.noise_bands", 0) != kNoiseBands) {
        runtime_log("[SanoDsp] invalid %s network or synth tensors\n",
                    config.graph == SanoGraph::Nano ? "nano" : "tiny");
        return false;
    }
    std::copy(theta.begin(), theta.end(), theta_.begin());
    minphase_ = loader.get_i32("sanotts.synth.minphase", 0) != 0;
    noise_fft_ = loader.get_i32("sanotts.synth.noise_fft", 512);
    seed_ = static_cast<uint32_t>(loader.get_i32("sanotts.synth.seed", 7));
    if (noise_fft_ != 512 && noise_fft_ != 1024) return false;

    // One-time tables, in double where cheap.
    twiddles_.resize(1024);
    for (int k = 0; k < 512; ++k) {
        twiddles_[2 * k] = static_cast<float>(std::cos(2 * M_PI * k / 1024));
        twiddles_[2 * k + 1] = static_cast<float>(std::sin(2 * M_PI * k / 1024));
    }
    const int noise_bins = noise_fft_ / 2 + 1;
    noise_lo_.resize(noise_bins);
    noise_frac_.resize(noise_bins);
    for (int k = 0; k < noise_bins; ++k) {
        const double position = band_position(static_cast<double>(k) * kSampleRate / noise_fft_, kNoiseBands);
        noise_lo_[k] = static_cast<uint8_t>(std::min(static_cast<int>(position), kNoiseBands - 2));
        noise_frac_[k] = static_cast<float>(position - noise_lo_[k]);
    }
    window_.resize(noise_fft_);
    for (int i = 0; i < noise_fft_; ++i)
        window_[i] = static_cast<float>(0.5 - 0.5 * std::cos(2 * M_PI * i / noise_fft_));
    // Interior overlap-add normalization: summed squared windows per hop phase.
    norm_reciprocal_.resize(kHop);
    for (int x = 0; x < kHop; ++x) {
        double sum = 0;
        for (int q = x; q < noise_fft_; q += kHop) sum += static_cast<double>(window_[q]) * window_[q];
        norm_reciprocal_[x] = static_cast<float>(1.0 / sum);
    }
    if (minphase_) {
        // The minimum phase of a log magnitude is linear in it (a Hilbert
        // transform via the real cepstrum), and the log magnitude at the bins
        // is linear in the 40 bands: each band's phase response is a basis.
        minphase_bins_.assign(static_cast<size_t>(kPhaseBins) * kHarmBands, 0.0f);
        SanoFloats spectrum(2 * kPhaseBins), signal(2 * kTable);
        // Once per bin, not per band: double math is in software on the ESP32.
        std::vector<double> positions(kPhaseBins);
        for (int k = 0; k < kPhaseBins; ++k)
            positions[k] = band_position(static_cast<double>(k) * kSampleRate / kTable, kHarmBands);
        for (int band = 0; band < kHarmBands; ++band) {
            std::fill(spectrum.begin(), spectrum.end(), 0.0f);
            for (int k = 0; k < kPhaseBins; ++k) {
                const int lo = std::min(static_cast<int>(positions[k]), kHarmBands - 2);
                const double frac = positions[k] - lo;
                spectrum[2 * k] = static_cast<float>(lo == band ? 1 - frac : lo + 1 == band ? frac : 0);
            }
            inverse_real_fft(spectrum.data(), signal.data(), kTable, twiddles_.data());
            // Fold the cepstrum (1, 2 x 511, 1, zeros) and transform as complex.
            for (int i = kTable - 1; i >= 0; --i) {
                const float fold = i == 0 || i == kTable / 2 ? 1.0f : i < kTable / 2 ? 2.0f : 0.0f;
                signal[2 * i] = signal[i] * fold;
                signal[2 * i + 1] = 0.0f;
            }
            fft(signal.data(), kTable, false, twiddles_.data());
            for (int k = 0; k < kPhaseBins; ++k)
                minphase_bins_[static_cast<size_t>(k) * kHarmBands + band] = signal[2 * k + 1];
        }
    }
    return true;
}

void sano_set_probe(AtomProbe probe, void* user) {
    g_probe = probe;
    g_probe_user = user;
}

bool SanoDsp::read_dense(ModelLoader& loader, const std::string& prefix, int in, int out, Dense& layer) {
    layer.name = prefix + ".weight";
    layer.in = in;
    layer.out = out;
    return read_vectors(loader, prefix, in, out, layer.w, layer.b);
}

void SanoDsp::dense(const Dense& layer, int rows, const AtomRowLoader& load, float* y) const {
    if (g_probe) {
        SanoFloats x(static_cast<size_t>(rows) * layer.in);
        for (int r = 0; r < rows; ++r) load(r, x.data() + static_cast<size_t>(r) * layer.in);
        g_probe(("x:" + layer.name).c_str(), x.data(), x.size(), g_probe_user);
    }
    const AtomMatrix matrix{layer.w.data(), GGML_TYPE_F32, layer.in, layer.out, layer.in * sizeof(float)};
    atom_matrix(matrix, rows, load, layer.b.data(), false, y);
}

// x [frames][width_]. Nano blocks replicate the edge frames (its windows
// keep real context except at utterance edges); tiny blocks zero-pad.
void SanoDsp::run_block(const Block& b, float* x, int frames, bool replicate) const {
    const int width = width_;
    const int hidden = b.fc1.out;
    SanoFloats y(static_cast<size_t>(frames) * width), h(static_cast<size_t>(frames) * hidden);
    for (int t = 0; t < frames; ++t) {
        float* out = y.data() + static_cast<size_t>(t) * width;
        std::copy(b.dw_b.begin(), b.dw_b.end(), out);
        for (int j = 0; j < b.kernel; ++j) {
            int s = t + j - b.left;
            if (s < 0 || s >= frames) {
                if (!replicate) continue;
                s = std::clamp(s, 0, frames - 1);
            }
            const float* in = x + static_cast<size_t>(s) * width;
            for (int c = 0; c < width; ++c) out[c] += in[c] * b.dw_w[c * b.kernel + j];
        }
        layer_norm(out, b.norm_w, b.norm_b, width, out);
    }
    dense(b.fc1, frames, [&](int r, float* row) { std::copy_n(y.data() + static_cast<size_t>(r) * width, width, row); },
          h.data());
    for (float& v : h) v = gelu(v);
    dense(b.fc2, frames, [&](int r, float* row) {
        std::copy_n(h.data() + static_cast<size_t>(r) * hidden, hidden, row);
    }, y.data());
    for (int t = 0; t < frames; ++t)
        for (int c = 0; c < width; ++c) x[static_cast<size_t>(t) * width + c] += b.gamma[c] * y[static_cast<size_t>(t) * width + c];
}

SanoFloats SanoDsp::mel_controls(const float* mel, int mels, int frames) const {
    SanoFloats x(static_cast<size_t>(frames) * width_), controls(static_cast<size_t>(frames) * kControls);
    // Input conv over normalized mel ((mel + 4) / 4), edge frames replicated;
    // a row holds [mel][tap] like the weight.
    dense(input_, frames, [&](int t, float* row) {
        for (int m = 0; m < mels; ++m)
            for (int j = 0; j < input_kernel_; ++j) {
                const int s = std::clamp(t + j - input_left_, 0, frames - 1);
                row[m * input_kernel_ + j] = (mel[static_cast<size_t>(m) * frames + s] + 4.0f) * 0.25f;
            }
    }, x.data());
    for (const Block& block : frame_blocks_) run_block(block, x.data(), frames, true);
    dense(head_, frames, [&](int t, float* row) {
        layer_norm(x.data() + static_cast<size_t>(t) * width_, norm_w_, norm_b_, width_, row);
    }, controls.data());
    return controls;
}

std::vector<int32_t> SanoDsp::tiny_durations(const std::vector<int32_t>& ids, float length_scale,
                                             int max_frames, SanoFloats& states) const {
    const int count = static_cast<int>(ids.size());
    for (int32_t id : ids)
        if (id < 0 || id >= vocab_) return {};
    states.assign(static_cast<size_t>(count) * width_, 0.0f);
    dense(projection_, count, [&](int n, float* row) {
        std::copy_n(embedding_.data() + static_cast<size_t>(ids[n]) * embedding_width_, embedding_width_, row);
    }, states.data());
    for (const Block& block : token_blocks_) run_block(block, states.data(), count, false);
    std::vector<int32_t> durations(count);
    int64_t total = 0;
    for (int n = 0; n < count; ++n) {
        float log_duration = duration_b_;
        for (int c = 0; c < width_; ++c) log_duration += states[static_cast<size_t>(n) * width_ + c] * duration_w_[c];
        // round(expm1(x) * scale), at least one frame; clamped first so the
        // integer conversion stays defined (longer totals are rejected).
        const float value = std::min(std::expm1(log_duration) * length_scale, static_cast<float>(max_frames));
        if (!std::isfinite(value)) return {};
        durations[n] = std::max<int32_t>(1, sano_round_half_even(value));
        total += durations[n];
    }
    if (total > max_frames) {
        runtime_log("[SanoDsp] frame cap exceeded: %lld > %d; split text into shorter phrases\n",
                    static_cast<long long>(total), max_frames);
        return {};
    }
    return durations;
}

SanoFloats SanoDsp::tiny_controls(const SanoFloats& states, const std::vector<int32_t>& durations) const {
    int frames = 0;
    for (int32_t d : durations) frames += d;
    SanoFloats x(static_cast<size_t>(frames) * width_), controls(static_cast<size_t>(frames) * kControls);
    // Each frame: its token's state plus (a, 1 - a, log(duration) / 3) with a
    // its relative position inside the token.
    float* out = x.data();
    for (size_t n = 0; n < durations.size(); ++n) {
        const float duration = static_cast<float>(durations[n]), log_term = std::log(duration) / 3.0f;
        for (int p = 0; p < durations[n]; ++p, out += width_) {
            const float a = (p + 0.5f) / duration;
            for (int c = 0; c < width_; ++c)
                out[c] = states[n * width_ + c] + position_b_[c] + a * position_w_[c * 3] +
                         (1.0f - a) * position_w_[c * 3 + 1] + log_term * position_w_[c * 3 + 2];
        }
    }
    for (const Block& block : frame_blocks_) run_block(block, x.data(), frames, false);
    dense(head_, frames, [&](int t, float* row) {
        std::copy_n(x.data() + static_cast<size_t>(t) * width_, width_, row);
    }, controls.data());
    return controls;
}

// One period of sum_k amp_k sin(k phi + theta_k), sampled at 1024 points plus
// wrap samples (one before, two after) for cubic reads: table[1027].
void SanoDsp::harmonic_table(const float* control, float f0, float* spectrum, float* table) const {
    const float* bands = control + 2;
    const float voiced = fast_sigmoid(control[1]);
    const float mel_scale = static_cast<float>((kHarmBands - 1) / std::log1p(0.5 * kSampleRate / 700.0));
    std::fill_n(spectrum, 2 * kPhaseBins, 0.0f);
    for (int k = 1; k <= kHarmonics; ++k) {
        const float kf = f0 * k;
        // Fade harmonics out between 95% and 100% of Nyquist.
        const float fade = std::clamp((0.95f * 0.5f * kSampleRate - kf) * (1.0f / (0.05f * 0.5f * kSampleRate)), 0.0f, 1.0f);
        if (fade * voiced == 0.0f) continue;
        const float position = std::clamp(std::log1p(kf * (1.0f / 700.0f)) * mel_scale, 0.0f,
                                          static_cast<float>(kHarmBands - 1));
        const int lo = std::min(static_cast<int>(position), kHarmBands - 2);
        const float level = bands[lo] + (bands[lo + 1] - bands[lo]) * (position - lo);
        const float amp = fast_exp(std::min(level, 4.0f)) * fade * voiced;
        float phase = theta_[k - 1];
        if (minphase_) {
            const float bin = std::clamp(kf * (static_cast<float>(kTable) / kSampleRate), 0.0f,
                                         static_cast<float>(kPhaseBins - 1));
            const int b0 = std::min(static_cast<int>(bin), kPhaseBins - 2);
            const float* r0 = minphase_bins_.data() + static_cast<size_t>(b0) * kHarmBands;
            const float* r1 = r0 + kHarmBands;
            float g0 = 0, g1 = 0;
            for (int b = 0; b < kHarmBands; ++b) { g0 += bands[b] * r0[b]; g1 += bands[b] * r1[b]; }
            phase += g0 + (g1 - g0) * (bin - b0);
        }
        float sine, cosine;
        fast_sincos(phase, sine, cosine);
        // (N / 2) amp exp(i (phase - pi / 2)) makes irfft give amp sin(.).
        spectrum[2 * k] = 0.5f * kTable * amp * sine;
        spectrum[2 * k + 1] = -0.5f * kTable * amp * cosine;
    }
    inverse_real_fft(spectrum, table + 1, kTable, twiddles_.data());
    table[0] = table[kTable];
    table[kTable + 1] = table[1];
    table[kTable + 2] = table[2];
}

// Frame `frame`'s windowed noise: the noise envelope times a counter-based
// complex normal per bin (Box-Muller of two splitmix64 hashes of seed, frame
// and bin, so it does not depend on chunking), through an inverse FFT.
void SanoDsp::noise_frame(const float* control, int frame, float* spectrum) const {
    const float* bands = control + 2 + kHarmBands;
    const int bins = noise_fft_ / 2 + 1;
    const uint64_t base = (seed_ * 0x9E3779B97F4A7C15ull) ^ (static_cast<uint64_t>(frame) << 20);
    for (int k = 0; k < bins; ++k) {
        const int lo = noise_lo_[k];
        const float level = bands[lo] + (bands[lo + 1] - bands[lo]) * noise_frac_[k];
        const uint64_t key = base ^ static_cast<uint64_t>(k);
        // 1 - u1 in (0, 1] from its 53-bit integer, so the log keeps full
        // relative precision near u1 = 1.
        const float one_minus_u1 = static_cast<float>((1ull << 53) - (splitmix64(key) >> 11)) * 0x1p-53f;
        const float u2 = static_cast<float>(splitmix64(key ^ 0xD1B54A32D192ED03ull) >> 40) * 0x1p-24f;
        const float radius = std::sqrt(-2.0f * std::log(one_minus_u1)) * fast_exp(std::min(level, 4.0f));
        float sine, cosine;
        fast_sincos(6.28318531f * u2, sine, cosine);
        spectrum[2 * k] = radius * cosine;
        spectrum[2 * k + 1] = radius * sine;
    }
}

bool SanoDsp::render(const float* controls, int frames, const AudioCallback& sink) const {
    if (frames < 2) return false;
    const size_t samples = static_cast<size_t>(frames - 1) * kHop;
    SanoFloats f0(frames), spectrum(2 * kPhaseBins), tables(2 * (kTable + 3)), noise(2 * kPhaseBins);
    // Pitch below Nyquist keeps the 32-bit phase step defined.
    for (int t = 0; t < frames; ++t)
        f0[t] = std::min(200.0f * fast_exp(0.5f * controls[static_cast<size_t>(t) * kControls]), 0.5f * kSampleRate);

    // Streamed kBlock noise frames at a time. The harmonics run `lead` frames
    // ahead so that every sample is set by its harmonic frame before noise
    // frames add to it, in frame order as over the whole sentence, and samples
    // no later noise frame reaches go to the sink. audio[0] is sample `base`.
    constexpr int kBlock = 16;
    const int pad = noise_fft_ / 2, lead = (noise_fft_ - pad + kHop - 1) / kHop;
    SanoFloats audio(static_cast<size_t>(kBlock + lead + 1) * kHop + noise_fft_);
    size_t base = 0;

    // Harmonics: the pitch is interpolated per sample and integrated into a
    // wrapping 32-bit phase (one turn = 2^32); amplitudes crossfade between
    // the two frames' wavetables, read with Catmull-Rom interpolation.
    float* previous = tables.data();
    float* next = previous + kTable + 3;
    harmonic_table(controls, f0[0], spectrum.data(), previous);
    uint32_t phase = 0;
    constexpr float kTurn = 4294967296.0f / kSampleRate, kStep = 1.0f / kHop;
    int t = 0;
    for (int j = 0; j < frames;) {
        for (const int t_end = std::min(frames - 1, j + kBlock + lead); t < t_end; ++t) {
            harmonic_table(controls + static_cast<size_t>(t + 1) * kControls, f0[t + 1], spectrum.data(), next);
            float* out = audio.data() + (static_cast<size_t>(t) * kHop - base);
            const float pitch = f0[t], slope = f0[t + 1] - f0[t];
            for (int s = 0; s < kHop; ++s) {
                const float a = s * kStep;
                phase += static_cast<uint32_t>((pitch + slope * a) * kTurn);
                const uint32_t i = phase >> 22;
                const float f = static_cast<float>(phase & 0x3FFFFF) * 0x1p-22f;
                auto cubic = [&](const float* p) {
                    return p[1] + 0.5f * f * (p[2] - p[0] + f * (2.0f * p[0] - 5.0f * p[1] + 4.0f * p[2] - p[3] +
                                                                 f * (3.0f * (p[1] - p[2]) + p[3] - p[0])));
                };
                const float low = cubic(previous + i);
                out[s] = low + (cubic(next + i) - low) * a;
            }
            std::swap(previous, next);
        }

        // Noise: centred overlap-add (frame j covers samples 256 j - n_fft / 2
        // onwards), Hann window, normalized by the summed squared window.
        for (const int j_end = std::min(frames, j + kBlock); j < j_end; ++j) {
            noise_frame(controls + static_cast<size_t>(j) * kControls, j, spectrum.data());
            inverse_real_fft(spectrum.data(), noise.data(), noise_fft_, twiddles_.data());
            const int64_t first = static_cast<int64_t>(j) * kHop - pad;
            for (int m = 0; m < noise_fft_; ++m) {
                const int64_t i = first + m;
                if (i < 0 || i >= static_cast<int64_t>(samples)) continue;
                // Positions with fewer overlapping frames (only near the edges
                // when n_fft > 512) sum their own windows.
                const int64_t p = i + pad, last = p / kHop;
                float reciprocal = norm_reciprocal_[p % kHop];
                if (p < noise_fft_ - kHop || last > frames - 1) {
                    double sum = 0;
                    for (int64_t q = 0; q <= std::min<int64_t>(frames - 1, last); ++q)
                        if (p - q * kHop < noise_fft_)
                        sum += static_cast<double>(window_[p - q * kHop]) * window_[p - q * kHop];
                    reciprocal = sum > 1e-11 ? static_cast<float>(1.0 / sum) : 0.0f;
                }
                audio[static_cast<size_t>(i) - base] += noise[m] * window_[m] * reciprocal;
            }
        }

        // Noise frame j starts at 256 j - n_fft / 2: everything before is final.
        const size_t ready = j == frames ? samples
            : static_cast<size_t>(std::clamp<int64_t>(static_cast<int64_t>(j) * kHop - pad, 0, samples));
        if (ready > base) {
            const size_t count = ready - base;
            for (size_t i = 0; i < count; ++i) audio[i] = std::clamp(audio[i], -1.0f, 1.0f);
            sink(audio.data(), count);
            std::copy(audio.begin() + count, audio.end(), audio.begin());
            base = ready;
        }
    }
    return true;
}

} // namespace inflect
