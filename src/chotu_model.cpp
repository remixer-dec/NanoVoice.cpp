#include "chotu_model.h"
#include "inflect-nano.h"
#include "memory_trace.h"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <stdexcept>

namespace inflect {
namespace {
using Values = ChotuFloats;
constexpr float kTwoPi = 6.2831854820251465f; // the export's float constant

ChotuProbe g_probe = nullptr;
void* g_probe_user = nullptr;
void probe(const char* name, const float* data, size_t count) {
    if (g_probe) g_probe(name, std::vector<float>(data, data + count), g_probe_user);
}
void probe(const char* name, const Values& values) { probe(name, values.data(), values.size()); }

float sigmoid(float x) { return 1.0f / (1.0f + std::exp(-x)); }
float silu(float x) { return x * sigmoid(x); }
float wrap(float x) { return x - std::floor(x / kTwoPi) * kTwoPi; }

// y[rows, out] = x[rows, in] . w[out, in]^T + b
Values linear(const Values& x, int rows, int in, int out, const Values& w, const Values* b) {
    if (w.size() != static_cast<size_t>(in) * out) throw std::logic_error("Chotu matrix shape mismatch");
    Values y(static_cast<size_t>(rows) * out);
    atom_float_matrix(x.data(), rows, in, out, w, y.data());
    if (b)
        for (int r = 0; r < rows; ++r)
            for (int o = 0; o < out; ++o) y[static_cast<size_t>(r) * out + o] += (*b)[o];
    return y;
}

void layer_norm(float* x, int width, const float* gain, const float* bias) {
    float mean = 0, var = 0;
    for (int i = 0; i < width; ++i) mean += x[i];
    mean /= width;
    for (int i = 0; i < width; ++i) var += (x[i] - mean) * (x[i] - mean);
    const float scale = 1.0f / std::sqrt(var / width + 1e-5f);
    for (int i = 0; i < width; ++i) x[i] = (x[i] - mean) * scale * gain[i] + bias[i];
}
Values layer_norm(const Values& x, int rows, int width, const Values& gain, const Values& bias) {
    Values y(x);
    for (int r = 0; r < rows; ++r) layer_norm(y.data() + static_cast<size_t>(r) * width, width,
                                              gain.data(), bias.data());
    return y;
}

struct Attention {
    int width, heads, head_dim, window, ahead;
};

// Sliding-window attention with two learned sinks, RoPE and exclusive
// self-attention (the output's component along the query token's own
// normalized value is removed). `qkv` rows are [q | k | v], each [head][dim].
// The first `commit` rows' keys/values enter the cache.
Values attention(const Attention& a, Values& qkv, int rows, int commit, int64_t pos0,
                 const float* freq, const float* sink, float* cache) {
    const int half = a.head_dim / 2, stride = 3 * a.width;
    for (int r = 0; r < rows; ++r) {
        for (int i = 0; i < half; ++i) {
            const float angle = static_cast<float>(pos0 + r) * freq[i];
            const float c = std::cos(angle), s = std::sin(angle);
            for (int part = 0; part < 2; ++part)
                for (int h = 0; h < a.heads; ++h) {
                    float* x = qkv.data() + static_cast<size_t>(r) * stride + part * a.width + h * a.head_dim;
                    const float x0 = x[i], x1 = x[i + half];
                    x[i] = x0 * c - x1 * s;
                    x[i + half] = x0 * s + x1 * c;
                }
        }
    }
    const float scale = 1.0f / std::sqrt(static_cast<float>(a.head_dim));
    const size_t slot = a.head_dim, plane = static_cast<size_t>(a.window) * slot;
    Values out(static_cast<size_t>(rows) * a.width);
    std::vector<float> score(2 + a.window + rows);
    for (int h = 0; h < a.heads; ++h) {
        const float* sink_k = sink + h * 2 * slot;
        const float* sink_v = sink + (a.heads + h) * 2 * slot;
        const float* cache_k = cache + h * plane;
        const float* cache_v = cache + (a.heads + h) * plane;
        auto key = [&](int j) -> const float* {
            if (j < 2) return sink_k + j * slot;
            if (j < 2 + a.window) return cache_k + (j - 2) * slot;
            return qkv.data() + static_cast<size_t>(j - 2 - a.window) * stride + a.width + h * slot;
        };
        auto value = [&](int j) -> const float* {
            if (j < 2) return sink_v + j * slot;
            if (j < 2 + a.window) return cache_v + (j - 2) * slot;
            return qkv.data() + static_cast<size_t>(j - 2 - a.window) * stride + 2 * a.width + h * slot;
        };
        for (int r = 0; r < rows; ++r) {
            const float* q = qkv.data() + static_cast<size_t>(r) * stride + h * slot;
            const int64_t p = pos0 + r;
            auto valid = [&](int j) {
                if (j < 2) return true;
                const int64_t at = j < 2 + a.window ? pos0 - a.window + (j - 2) : pos0 + (j - 2 - a.window);
                return at >= 0 && at >= p - a.window + 1 && at <= p + a.ahead;
            };
            float best = -INFINITY;
            for (int j = 0; j < 2 + a.window + rows; ++j) {
                if (!valid(j)) { score[j] = -INFINITY; continue; }
                const float* k = key(j);
                float dot = 0;
                for (int d = 0; d < a.head_dim; ++d) dot += q[d] * k[d];
                score[j] = dot * scale;
                best = std::max(best, score[j]);
            }
            float total = 0;
            for (int j = 0; j < 2 + a.window + rows; ++j) {
                score[j] = score[j] == -INFINITY ? 0 : std::exp(score[j] - best);
                total += score[j];
            }
            float* o = out.data() + static_cast<size_t>(r) * a.width + h * slot;
            for (int j = 0; j < 2 + a.window + rows; ++j) {
                if (score[j] == 0) continue;
                const float weight = score[j] / total;
                const float* v = value(j);
                for (int d = 0; d < a.head_dim; ++d) o[d] += weight * v[d];
            }
            const float* own = value(2 + a.window + r);
            float norm = 0, along = 0;
            for (int d = 0; d < a.head_dim; ++d) norm += own[d] * own[d];
            norm = std::sqrt(std::max(norm, 1e-12f));
            for (int d = 0; d < a.head_dim; ++d) along += o[d] * (own[d] / norm);
            for (int d = 0; d < a.head_dim; ++d) o[d] -= along * (own[d] / norm);
        }
    }
    // Slide the committed keys/values into the window.
    const int keep = std::max(0, a.window - commit), take = std::min(commit, a.window);
    for (int h = 0; h < a.heads; ++h)
        for (int part = 0; part < 2; ++part) {
            float* c = cache + (part * a.heads + h) * plane;
            std::move(c + (a.window - keep) * slot, c + plane, c);
            for (int s = 0; s < take; ++s) {
                const float* src = qkv.data() + static_cast<size_t>(commit - take + s) * stride
                    + (part + 1) * a.width + h * slot;
                std::copy(src, src + slot, c + (keep + s) * slot);
            }
        }
    return out;
}

// In-place radix-2 FFT of 512 interleaved complex values, exp(-i...) forward.
void fft512(float* x, bool inverse, const std::vector<float>& tw) {
    constexpr int n = 512;
    for (int i = 1, j = 0; i < n; ++i) {
        int bit = n >> 1;
        for (; j & bit; bit >>= 1) j ^= bit;
        j ^= bit;
        if (i < j) { std::swap(x[2 * i], x[2 * j]); std::swap(x[2 * i + 1], x[2 * j + 1]); }
    }
    for (int len = 2; len <= n; len <<= 1) {
        const int step = n / len;
        for (int i = 0; i < n; i += len)
            for (int k = 0; k < len / 2; ++k) {
                const float wr = tw[2 * k * step], wi = inverse ? tw[2 * k * step + 1] : -tw[2 * k * step + 1];
                float* a = x + 2 * (i + k);
                float* b = x + 2 * (i + k + len / 2);
                const float br = b[0] * wr - b[1] * wi, bi = b[0] * wi + b[1] * wr;
                b[0] = a[0] - br; b[1] = a[1] - bi;
                a[0] += br; a[1] += bi;
            }
    }
}
} // namespace

void chotu_set_probe(ChotuProbe probe_fn, void* user) { g_probe = probe_fn; g_probe_user = user; }

void ChotuState::reset() {
    enc_kv.assign(4 * 2 * 4 * 60 * 24, 0.0f);
    dec_kv.assign(4 * 2 * 4 * 122 * 40, 0.0f);
    stem.fill(0); conv.fill(0); ola_tail.fill(0);
    phase = 0; enc_pos = dec_pos = noise_pos = 0;
}

const ChotuFloats& ChotuModel::w(const std::string& name) const {
    auto it = weights_.find(name);
    if (it == weights_.end()) throw std::runtime_error("missing Chotu tensor: " + name);
    return it->second;
}
const float* ChotuModel::voice(int index) const {
    if (index < 0 || index >= kVoices) throw std::invalid_argument("invalid Chotu voice");
    return w("voices").data() + index * kVoiceWidth;
}

void ChotuModel::load(const std::string& path) {
    ModelLoader loader;
    if (!loader.open(path)) throw std::runtime_error("could not open Chotu GGUF");
    if (loader.get_string("general.architecture") != "chotu-tts-v0.3" ||
        loader.get_i32("chotu.layout_version") != 1)
        throw std::runtime_error("incompatible Chotu GGUF");
    if (!loader.select({})) throw std::runtime_error("could not load Chotu weights");
    // Lossy GGUFs (tools/quantize_chotu.py) are dequantized here: the math
    // stays F32 and only the download shrinks. Padded rows are trimmed back
    // to their logical width; flat Q2_K tensors to their logical size.
    std::map<std::string, ChotuFloats> loaded;
    std::vector<uint8_t> raw;
    for (const auto& name : loader.tensor_names()) {
        auto* tensor = loader.get_tensor(name);
        auto& values = loaded[name];
        values.resize(ggml_nelements(tensor));
        if (tensor->type == GGML_TYPE_F32) {
            ggml_backend_tensor_get(tensor, values.data(), 0, values.size() * sizeof(float));
        } else {
            const auto* traits = ggml_get_type_traits(tensor->type);
            if (!traits->to_float) throw std::runtime_error("unsupported Chotu tensor type: " + name);
            raw.resize(ggml_nbytes(tensor));
            ggml_backend_tensor_get(tensor, raw.data(), 0, raw.size());
            traits->to_float(raw.data(), values.data(), static_cast<int64_t>(values.size()));
        }
        // Flat Q2_K: blocks run across rows; drop the tail padding.
        const std::string flat = "chotu.flat." + name;
        if (loader.has_key(flat)) {
            const int64_t count = loader.get_i32(flat);
            if (count < 1 || count > static_cast<int64_t>(values.size()))
                throw std::runtime_error("invalid Chotu flat size: " + name);
            values.resize(count);
        }
        const std::string pad = "chotu.pad." + name;
        if (loader.has_key(pad)) {
            const int64_t width = loader.get_i32(pad), stride = tensor->ne[0];
            if (width < 1 || width > stride) throw std::runtime_error("invalid Chotu padding: " + name);
            const int64_t rows = static_cast<int64_t>(values.size()) / stride;
            for (int64_t r = 0; r < rows; ++r)
                std::copy_n(values.begin() + r * stride, width, values.begin() + r * width);
            values.resize(rows * width);
        }
    }
    raw.clear(); raw.shrink_to_fit();
    weights_.swap(loaded);
    if (w("voices").size() != kVoices * kVoiceWidth) throw std::runtime_error("Chotu voice table mismatch");
    // The GGUF voice names array is informational; the order is fixed by the converter.
    voices_ = {"af_heart", "af_bella", "af_nicole", "am_adam", "am_fenrir", "am_michael", "bf_emma", "bm_lewis"};
    twiddles_.resize(512);
    for (int k = 0; k < 256; ++k) {
        twiddles_[2 * k] = static_cast<float>(std::cos(2 * M_PI * k / 512));
        twiddles_[2 * k + 1] = static_cast<float>(std::sin(2 * M_PI * k / 512));
    }
    mem_trace_heap("Chotu weights loaded");
    std::fprintf(stderr, "[Chotu] loaded %zu F32 tensors\n", weights_.size());
}

void ChotuModel::step(const std::vector<int32_t>& ids, int commit, const float* voice,
                      ChotuState& state, std::vector<float>& audio) const {
    const int rows = static_cast<int>(ids.size());
    if (rows < 1 || commit < 1 || commit > rows) throw std::invalid_argument("invalid Chotu chunk");
    const float* speaker = voice + 96;

    // ── Encoder: 4 weight-tied loops over 96 channels ──
    Values x(static_cast<size_t>(rows) * 96);
    for (int r = 0; r < rows; ++r) {
        const int id = std::clamp(ids[r], 0, 178);
        for (int c = 0; c < 96; ++c) x[r * 96 + c] = w("emb")[id * 96 + c] + voice[c];
    }
    probe("enc_x0", x);
    const Attention enc{96, 4, 24, 60, 2};
    for (int loop = 0; loop < 4; ++loop) {
        Values h(x);
        for (int r = 0; r < rows; ++r)
            for (int c = 0; c < 96; ++c) h[r * 96 + c] += w("enc.loop_emb")[loop * 96 + c];
        h = layer_norm(h, rows, 96, w("enc.norm1.weight"), w("enc.norm1.bias"));
        Values qkv = linear(h, rows, 96, 288, w("enc.qkv.weight"), &w("enc.qkv.bias"));
        Values a = attention(enc, qkv, rows, commit, state.enc_pos, w("enc.rope_freq").data(),
                             w("enc.sink").data() + loop * 2 * 4 * 2 * 24,
                             state.enc_kv.data() + loop * 2 * 4 * 60 * 24);
        if (loop == 0) probe("enc_attn0", a);
        a = linear(a, rows, 96, 96, w("enc.out.weight"), &w("enc.out.bias"));
        for (size_t i = 0; i < x.size(); ++i) x[i] += a[i];
        h = layer_norm(x, rows, 96, w("enc.norm2.weight"), w("enc.norm2.bias"));
        Values u = linear(h, rows, 96, 384, w("enc.up.weight"), &w("enc.up.bias"));
        Values g(static_cast<size_t>(rows) * 192);
        for (int r = 0; r < rows; ++r)
            for (int c = 0; c < 192; ++c) g[r * 192 + c] = silu(u[r * 384 + c]) * u[r * 384 + 192 + c];
        a = linear(g, rows, 192, 96, w("enc.down.weight"), &w("enc.down.bias"));
        for (size_t i = 0; i < x.size(); ++i) x[i] += a[i];
        probe(("enc_loop" + std::to_string(loop)).c_str(), x);
    }

    // ── Durations: exp of a clipped log, rounded half-to-even, at least 1 ──
    Values hidden = linear(x, rows, 96, 32, w("dur.0.weight"), &w("dur.0.bias"));
    for (float& v : hidden) v = silu(v);
    Values dur_log = linear(hidden, rows, 32, 1, w("dur.2.weight"), &w("dur.2.bias"));
    probe("dur_log", dur_log);
    std::vector<int> dur(rows), end(rows);
    for (int r = 0; r < rows; ++r) {
        dur[r] = std::max(1, static_cast<int>(std::nearbyint(std::exp(std::clamp(dur_log[r], 0.0f, 4.5f)))));
        end[r] = dur[r] + (r ? end[r - 1] : 0);
    }
    { Values d(dur.begin(), dur.end()); probe("dur_frames", d); }
    const int frames = end.back(), committed = end[commit - 1];

    // ── Decoder input: token state plus 6 in-token position features ──
    Values dec_in(static_cast<size_t>(frames) * 102);
    for (int f = 0, tok = 0; f < frames; ++f) {
        while (f >= end[tok]) ++tok;
        const int d = dur[tok], pos = f - (end[tok] - d);
        float* row = dec_in.data() + static_cast<size_t>(f) * 102;
        std::copy_n(x.data() + tok * 96, 96, row);
        const float rel = d > 1 ? pos / std::max(d - 1.0f, 1.0f) : 0.5f;
        row[96] = rel; row[97] = rel * rel;
        row[98] = std::min<float>(pos, 10) / 10; row[99] = std::min<float>(d - 1 - pos, 10) / 10;
        row[100] = std::log(static_cast<float>(d));
        row[101] = std::tanh((static_cast<float>(f) + static_cast<float>(state.dec_pos)) / 300);
    }
    probe("dec_in", dec_in);
    const Values spk(speaker, speaker + 128);
    Values spk_proj = linear(spk, 1, 128, 160, w("dec.spk.weight"), &w("dec.spk.bias"));
    Values film = linear(spk, 1, 128, 16, w("dec.film0.weight"), &w("dec.film0.bias"));
    for (float& v : film) v = silu(v);
    film = linear(film, 1, 16, 1280, w("dec.film2.weight"), &w("dec.film2.bias")); // [loop][scale/shift][160]
    Values y = linear(dec_in, frames, 102, 160, w("dec.in.weight"), &w("dec.in.bias"));
    for (int f = 0; f < frames; ++f)
        for (int c = 0; c < 160; ++c) y[f * 160 + c] += spk_proj[c];
    probe("dec_x0", y);
    const Attention dec{160, 4, 40, 122, 4};
    for (int loop = 0; loop < 4; ++loop) {
        Values h(y);
        for (int f = 0; f < frames; ++f) {
            float* row = h.data() + static_cast<size_t>(f) * 160;
            for (int c = 0; c < 160; ++c) row[c] += w("dec.loop_emb")[loop * 160 + c];
            layer_norm(row, 160, w("dec.norm1.weight").data(), w("dec.norm1.bias").data());
            for (int c = 0; c < 160; ++c)
                row[c] = row[c] * (1 + film[loop * 320 + c]) + film[loop * 320 + 160 + c];
        }
        Values qkv = linear(h, frames, 160, 480, w("dec.qkv.weight"), &w("dec.qkv.bias"));
        Values a = attention(dec, qkv, frames, committed, state.dec_pos, w("dec.rope_freq").data(),
                             w("dec.sink").data() + loop * 2 * 4 * 2 * 40,
                             state.dec_kv.data() + loop * 2 * 4 * 122 * 40);
        a = linear(a, frames, 160, 160, w("dec.out.weight"), &w("dec.out.bias"));
        for (size_t i = 0; i < y.size(); ++i) y[i] += a[i];
        h = layer_norm(y, frames, 160, w("dec.norm2.weight"), w("dec.norm2.bias"));
        Values u = linear(h, frames, 160, 640, w("dec.up.weight"), &w("dec.up.bias"));
        Values g(static_cast<size_t>(frames) * 320);
        for (int f = 0; f < frames; ++f)
            for (int c = 0; c < 320; ++c) g[f * 320 + c] = silu(u[f * 640 + c]) * u[f * 640 + 320 + c];
        a = linear(g, frames, 320, 160, w("dec.down.weight"), &w("dec.down.bias"));
        for (size_t i = 0; i < y.size(); ++i) y[i] += a[i];
        probe(("dec_loop" + std::to_string(loop)).c_str(), y);
        if (runtime_cancelled()) throw std::runtime_error("Chotu cancelled");
    }
    const Values head = linear(y, frames, 160, 88, w("head.weight"), &w("head.bias"));
    probe("head", head);

    // ── Vocoder features: committed frames plus one lookahead frame ──
    // [log-f0 | voicing | mcep/4 (48) | band aperiodicity (5) | latent (32) | extra]
    const int n = committed;
    Values feat(static_cast<size_t>(n + 4) * 88), lf0(n), voicing(n), mcep(static_cast<size_t>(n) * 48),
        bap(static_cast<size_t>(n) * 5);
    std::copy(state.stem.begin(), state.stem.end(), feat.begin());
    for (int f = 0; f < n + 1 && f < frames; ++f) {
        const float* hr = head.data() + static_cast<size_t>(f) * 88;
        float* row = feat.data() + static_cast<size_t>(f + 3) * 88;
        const float l = std::clamp(hr[0] * 0.32925286889076233f + 4.953090667724609f, 3.85f, 6.2f);
        const float v = std::clamp(sigmoid(hr[1]), 0.0f, 1.0f);
        row[0] = (l - 5.2f) * 2.5f; row[1] = v;
        for (int c = 0; c < 48; ++c) row[2 + c] = (hr[2 + c] * w("mcep_std")[c] + w("mcep_mean")[c]) * 0.25f;
        for (int c = 0; c < 5; ++c) row[50 + c] = sigmoid(hr[50 + c]) * 0.97f + 0.03f;
        for (int c = 0; c < 33; ++c) row[55 + c] = hr[55 + c];
        if (f == n) break;
        lf0[f] = l; voicing[f] = v;
        for (int c = 0; c < 48; ++c) mcep[f * 48 + c] = hr[2 + c] * w("mcep_std")[c] + w("mcep_mean")[c];
        std::copy_n(row + 50, 5, bap.data() + f * 5);
    }
    probe("voc_feat", feat);
    std::copy_n(feat.data() + static_cast<size_t>(n) * 88, 3 * 88, state.stem.begin());

    // Causal stem conv (3 past frames, 1 lookahead) then channel LayerNorm.
    Values z(static_cast<size_t>(n) * 120);
    for (int f = 0; f < n; ++f) {
        float* zr = z.data() + static_cast<size_t>(f) * 120;
        // The 5 taps of frame f are 440 contiguous features starting at row f.
        atom_float_matrix(feat.data() + static_cast<size_t>(f) * 88, 1, 440, 120, w("voc.stem.weight"), zr);
        for (int o = 0; o < 120; ++o) zr[o] += w("voc.stem.bias")[o];
        layer_norm(zr, 120, w("voc.stem_norm.weight").data(), w("voc.stem_norm.bias").data());
    }
    probe("voc_stem", z);
    Values vfilm = linear(spk, 1, 128, 16, w("voc.film0.weight"), &w("voc.film0.bias"));
    for (float& v : vfilm) v = silu(v);
    vfilm = linear(vfilm, 1, 16, 960, w("voc.film2.weight"), &w("voc.film2.bias")); // [block][scale/shift][120]

    // Four ConvNeXt blocks: causal depthwise k=7 with dilation 1, 2, 4, 8.
    for (int b = 0, offset = 0; b < 4; ++b) {
        const std::string p = "voc.blocks." + std::to_string(b) + ".";
        const int dil = 1 << b, tail = 6 * dil;
        Values in(static_cast<size_t>(tail + n) * 120);
        std::copy_n(state.conv.data() + offset * 120, tail * 120, in.begin());
        std::copy(z.begin(), z.end(), in.begin() + tail * 120);
        std::copy(in.end() - tail * 120, in.end(), state.conv.data() + offset * 120);
        offset += tail;
        Values h(static_cast<size_t>(n) * 120);
        const auto& dw = w(p + "dwconv.weight");
        for (int f = 0; f < n; ++f) {
            float* hr = h.data() + static_cast<size_t>(f) * 120;
            for (int c = 0; c < 120; ++c) {
                float s = w(p + "dwconv.bias")[c];
                for (int k = 0; k < 7; ++k) s += dw[c * 7 + k] * in[(f + k * dil) * 120 + c];
                hr[c] = s;
            }
            layer_norm(hr, 120, w(p + "norm.weight").data(), w(p + "norm.bias").data());
            for (int c = 0; c < 120; ++c)
                hr[c] = hr[c] * (1 + vfilm[b * 240 + c]) + vfilm[b * 240 + 120 + c];
        }
        Values u = linear(h, n, 120, 240, w(p + "pw1.weight"), &w(p + "pw1.bias"));
        for (float& v : u) v = silu(v);
        u = linear(u, n, 240, 120, w(p + "pw2.weight"), &w(p + "pw2.bias"));
        for (size_t i = 0; i < z.size(); ++i) z[i] += u[i];
        probe(("voc_block" + std::to_string(b)).c_str(), z);
    }
    z = layer_norm(z, n, 120, w("voc.out_norm.weight"), w("voc.out_norm.bias"));
    Values g0 = linear(z, n, 120, 48, w("voc.head0.weight"), &w("voc.head0.bias"));
    for (float& v : g0) v = 0.5f * v * (1 + std::erf(v / 1.4142135381698608f));
    const Values h2 = linear(g0, n, 48, 771, w("voc.head2.weight"), &w("voc.head2.bias"));
    probe("voc_head2", h2);
    Values creak = linear(g0, n, 48, 1, w("voc.creak.weight"), &w("voc.creak.bias"));
    Values tilt = linear(z, n, 120, 1, w("voc.tilt.weight"), &w("voc.tilt.bias"));
    for (int f = 0; f < n; ++f) {
        creak[f] = sigmoid(creak[f]) * 0.15f * voicing[f];
        tilt[f] = sigmoid(tilt[f] + 1.5f) * 0.435f + 0.55f;
    }
    probe("voc_tilt", tilt);
    const Values env = linear(mcep, n, 48, 514, w("voc.phi"), nullptr);
    const Values ap = linear(bap, n, 5, 257, w("voc.bap"), nullptr);

    // ── Source-filter synthesis per frame, 512-point FFT, 300-sample OLA ──
    const auto& window = w("voc.window");
    std::vector<float> spec(1024), frame_out(512);
    Values pulses, pulse_a, pulse_b, spec_a, spec_b, frames_out;
    const bool probing = g_probe != nullptr;
    float sum = 0, start = state.phase;
    audio.reserve(audio.size() + static_cast<size_t>(n) * kHop);
    for (int f = 0; f < n; ++f) {
        // Band-limited pulse train: closed-form sum of N tilted harmonics.
        const float f0 = std::exp(std::clamp(lf0[f], 3.85f, 6.2f));
        const float omega = f0 * 0.0002617993741296232f;
        const float harmonics = std::max(1.0f, std::floor(10800.0f * (1.0f / f0)));
        const float a = tilt[f], a2 = a * a, an = std::pow(a, harmonics);
        const float gain = 1.0f / std::sqrt(a2 * 0.5f * (1 - an * an) / (1 - a2) + 1e-8f);
        const float phi = wrap(start);
        for (int i = 0; i < 512; ++i) {
            const float t = phi + omega * static_cast<float>(i);
            const float c1 = std::cos(t);
            const float num = a * c1 - a2 - an * a * std::cos((harmonics + 1) * t) + an * a2 * std::cos(harmonics * t);
            spec[2 * i] = num / (1 - 2 * a * c1 + a2) * gain * (voicing[f] * window[i]);
            spec[2 * i + 1] = 0;
        }
        if (probing) for (int i = 0; i < 512; ++i) pulses.push_back(spec[2 * i]);
        sum += wrap(omega * 300.0f);
        start = state.phase + sum;
        fft512(spec.data(), false, twiddles_);
        if (probing) for (int k = 0; k < 257; ++k) { pulse_a.push_back(spec[2 * k]); pulse_b.push_back(spec[2 * k + 1]); }

        const int64_t index = (state.noise_pos + f) * 7;
        const float* noise_re = w("voc.noise_re").data() + (index % 64) * 257;
        const float* noise_im = w("voc.noise_im").data() + (index % 64) * 257;
        const float* creak_re = w("voc.creak_re").data() + (index % 32) * 257;
        const float* creak_im = w("voc.creak_im").data() + (index % 32) * 257;
        const float* e = env.data() + static_cast<size_t>(f) * 514;
        const float* hh = h2.data() + static_cast<size_t>(f) * 771;
        const float level = sigmoid((mcep[f * 48] + 9.0f) * 1.5f);
        for (int k = 0; k < 257; ++k) {
            const float m = std::exp(std::clamp(e[k], -12.0f, 6.0f)) * level;
            const float re = m * (hh[k] + 1), im = m * hh[257 + k];
            const float angle = e[257 + k] * 0.06771985441446304f;
            const float c = std::cos(angle), s = std::sin(angle);
            const float fr = re * c - im * s, fi = re * s + im * c;
            const float aper = 1 - voicing[f] * (1 - std::clamp(ap[f * 257 + k], 0.03f, 1.0f));
            const float noise = m * aper * std::exp(std::clamp(hh[514 + k], -4.0f, 3.0f));
            const float pa = spec[2 * k] + creak[f] * creak_re[k], pb = spec[2 * k + 1] + creak[f] * creak_im[k];
            spec[2 * k] = pa * fr - pb * fi + noise_re[k] * noise;
            spec[2 * k + 1] = pa * fi + pb * fr + noise_im[k] * noise;
        }
        if (probing) for (int k = 0; k < 257; ++k) { spec_a.push_back(spec[2 * k]); spec_b.push_back(spec[2 * k + 1]); }
        // Hermitian extension; imaginary DC/Nyquist parts do not reach the real output.
        spec[1] = spec[513] = 0;
        for (int k = 1; k < 256; ++k) { spec[2 * (512 - k)] = spec[2 * k]; spec[2 * (512 - k) + 1] = -spec[2 * k + 1]; }
        fft512(spec.data(), true, twiddles_);
        for (int i = 0; i < 512; ++i) frame_out[i] = spec[2 * i] * 0.001953125f * window[i];
        if (probing) frames_out.insert(frames_out.end(), frame_out.begin(), frame_out.end());
        for (int i = 0; i < kHop; ++i) {
            const float s = frame_out[i] + (i < 212 ? state.ola_tail[i] : 0.0f);
            audio.push_back(std::clamp(s, -0.99f, 0.99f));
        }
        std::copy(frame_out.begin() + kHop, frame_out.end(), state.ola_tail.begin());
    }
    if (probing) {
        probe("voc_pulse", pulses); probe("voc_pulse_a", pulse_a); probe("voc_pulse_b", pulse_b);
        probe("voc_spec_a", spec_a); probe("voc_spec_b", spec_b); probe("voc_frames", frames_out);
    }
    state.phase = wrap(start);
    state.enc_pos += commit;
    state.dec_pos += committed;
    state.noise_pos += committed;
}
} // namespace inflect
