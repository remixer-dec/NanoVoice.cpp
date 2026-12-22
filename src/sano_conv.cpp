#include "sano_conv.h"
#include "inflect-nano.h"
#include "parallel.h"
#include "vocoder_model.h"
#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <stdexcept>
#if defined(ESP_PLATFORM)
#include <sdkconfig.h>
#endif

// Arduino builds sketches at -Os; these loops dominate the decoder's time.
#if defined(ESP_PLATFORM)
#pragma GCC optimize("O2")
#endif
namespace inflect {
namespace {
constexpr int kLanes = 8, kMaxSlice = 7, kMaxGroup = 16;

// y[r] += w[r][count * 8] . x for `rows` rows of contiguous 16-byte aligned
// weights; x is `count` (1-7) vectors `step` int16 values apart.
using SanoMac = void (*)(const int16_t* x, ptrdiff_t step, const int16_t* w, int32_t* y, int rows, int count);

void mac_portable(const int16_t* x, ptrdiff_t step, const int16_t* w, int32_t* y, int rows, int count) {
    for (int r = 0; r < rows; ++r)
        for (int v = 0; v < count; ++v, w += kLanes) {
            int32_t sum = 0;
            for (int l = 0; l < kLanes; ++l) sum += int32_t(x[v * step + l]) * w[l];
            y[r] += sum;
        }
}

#if defined(CONFIG_IDF_TARGET_ESP32S3)
// The input stays in q0-q6 while the weights stream through q7, each load
// fused with the previous multiply: 8 multiply-adds per instruction. noinline
// keeps the hardware loop out of loops the compiler may put in LCOUNT itself.
#define SANO_LOAD(q) "ee.vld.128.xp " #q ",%[x],%[step]\n"
#define SANO_MAC(q) "ee.vmulas.s16.accx.ld.ip q7,%[w],16," #q ",q7\n"
#define SANO_KERNEL(count, loads, macs)                                                          \
    __attribute__((noinline)) void mac_##count(const int16_t* x, int step, const int16_t* w,     \
                                               int32_t* y, int rows) {                           \
        int32_t sum, old;                                                                        \
        __asm__ volatile(loads                                                                   \
            "ee.vld.128.ip q7,%[w],16\n"                                                         \
            "loopnez %[rows],.Lsano_mac%=\n"                                                     \
            "ee.zero.accx\n"                                                                     \
            macs                                                                                 \
            "l32i %[old],%[y],0\n"                                                               \
            "nop\n"                                                                              \
            "rur.accx_0 %[sum]\n"                                                                \
            "add %[sum],%[sum],%[old]\n"                                                         \
            "s32i %[sum],%[y],0\n"                                                               \
            "addi %[y],%[y],4\n"                                                                 \
            ".Lsano_mac%=:\n"                                                                    \
            : [x] "+r"(x), [w] "+r"(w), [y] "+r"(y), [sum] "=&r"(sum), [old] "=&r"(old)          \
            : [step] "r"(step), [rows] "r"(rows) : "memory");                                    \
    }
SANO_KERNEL(1, SANO_LOAD(q0), SANO_MAC(q0))
SANO_KERNEL(2, SANO_LOAD(q0) SANO_LOAD(q1), SANO_MAC(q0) SANO_MAC(q1))
SANO_KERNEL(3, SANO_LOAD(q0) SANO_LOAD(q1) SANO_LOAD(q2), SANO_MAC(q0) SANO_MAC(q1) SANO_MAC(q2))
SANO_KERNEL(4, SANO_LOAD(q0) SANO_LOAD(q1) SANO_LOAD(q2) SANO_LOAD(q3),
            SANO_MAC(q0) SANO_MAC(q1) SANO_MAC(q2) SANO_MAC(q3))
SANO_KERNEL(5, SANO_LOAD(q0) SANO_LOAD(q1) SANO_LOAD(q2) SANO_LOAD(q3) SANO_LOAD(q4),
            SANO_MAC(q0) SANO_MAC(q1) SANO_MAC(q2) SANO_MAC(q3) SANO_MAC(q4))
SANO_KERNEL(6, SANO_LOAD(q0) SANO_LOAD(q1) SANO_LOAD(q2) SANO_LOAD(q3) SANO_LOAD(q4) SANO_LOAD(q5),
            SANO_MAC(q0) SANO_MAC(q1) SANO_MAC(q2) SANO_MAC(q3) SANO_MAC(q4) SANO_MAC(q5))
SANO_KERNEL(7, SANO_LOAD(q0) SANO_LOAD(q1) SANO_LOAD(q2) SANO_LOAD(q3) SANO_LOAD(q4) SANO_LOAD(q5) SANO_LOAD(q6),
            SANO_MAC(q0) SANO_MAC(q1) SANO_MAC(q2) SANO_MAC(q3) SANO_MAC(q4) SANO_MAC(q5) SANO_MAC(q6))
#undef SANO_KERNEL
#undef SANO_MAC
#undef SANO_LOAD

void mac_s3(const int16_t* x, ptrdiff_t step, const int16_t* w, int32_t* y, int rows, int count) {
    static constexpr void (*kernels[])(const int16_t*, int, const int16_t*, int32_t*, int) =
        {mac_1, mac_2, mac_3, mac_4, mac_5, mac_6, mac_7};
    kernels[count - 1](x, static_cast<int>(step * sizeof(int16_t)), w, y, rows);
}

// The kernels cannot run in host tests, so they are compared with the
// portable loop once per boot, and dropped if they ever disagree.
bool mac_s3_works() {
    alignas(16) int16_t x[2 * kMaxSlice * kLanes], w[(3 * kMaxSlice + 1) * kLanes];
    uint32_t random = 1;
    auto next = [&](int limit) { random = random * 1664525u + 1013904223u; return int16_t(int(random >> 16) % (2 * limit + 1) - limit); };
    for (int16_t& v : x) v = next(32767);
    for (int16_t& v : w) v = next(1000);
    for (int count = 1; count <= kMaxSlice; ++count) {
        int32_t expected[3] = {1, -2, 3}, actual[3] = {1, -2, 3};
        mac_portable(x, 2 * kLanes, w, expected, 3, count);
        mac_s3(x, 2 * kLanes, w, actual, 3, count);
        if (std::memcmp(expected, actual, sizeof(actual)) != 0) {
            runtime_log("[SanoConv] vector kernel %d disagrees; using the portable loop\n", count);
            return false;
        }
    }
    return true;
}
#endif

// Each evaluation of a guarded static takes a global mutex on ESP-IDF, so
// callers look the kernel up once per run, never per call.
SanoMac sano_mac_s16() {
#if defined(CONFIG_IDF_TARGET_ESP32S3)
    static const bool vector = mac_s3_works();
    if (vector) return mac_s3;
#endif
    return mac_portable;
}
} // namespace

SanoStream::SanoStream(int channels, int total, int pad, float slope)
    : channels_(channels), stride_((channels + kLanes - 1) / kLanes * kLanes), total_(total), pad_(pad),
      slope_(slope), first_(-pad), keep_(-pad), data_(static_cast<size_t>(pad) * stride_) {}

void SanoStream::push(const float* rows, int count) {
    if (count <= 0) return;
    const int last = end_ + count == total_ ? total_ + pad_ : end_ + count; // zeros after the final frame
    const size_t needed = static_cast<size_t>(last - keep_) * stride_;
    if (static_cast<size_t>(last - first_) * stride_ > data_.size()) {
        // Slide the kept frames to the front; the buffer grows only until it
        // holds the largest window plus one block.
        const int16_t* kept = frame(keep_);
        const size_t values = static_cast<size_t>(end_ - keep_) * stride_;
        if (needed > data_.size()) {
            std::vector<int16_t, AtomAllocator<int16_t>> larger(needed);
            std::copy_n(kept, values, larger.data());
            data_.swap(larger);
        } else {
            std::memmove(data_.data(), kept, values * sizeof(int16_t));
        }
        first_ = keep_;
    }
    float loudest = 0;
    for (const float *v = rows, *stop = rows + static_cast<size_t>(count) * channels_; v != stop; ++v) {
        const float magnitude = *v < 0 ? -*v * slope_ : *v;
        loudest = magnitude > loudest ? magnitude : loudest;
    }
    if (loudest > 32767 * scale_) {
        // A factor of two of headroom: rescaling is rare after the first blocks.
        const float grown = loudest * (2.0f / 32767), ratio = scale_ / grown;
        if (scale_ > 0)
            for (int16_t *v = data_.data() + static_cast<size_t>(keep_ - first_) * stride_,
                         *stop = data_.data() + static_cast<size_t>(end_ - first_) * stride_; v != stop; ++v)
                *v = static_cast<int16_t>(std::lrintf(*v * ratio));
        scale_ = grown;
    }
    int16_t* out = data_.data() + static_cast<size_t>(end_ - first_) * stride_;
    const float positive = scale_ > 0 ? 1 / scale_ : 0, negative = positive * slope_;
    for (int t = 0; t < count; ++t, rows += channels_, out += stride_) {
        for (int c = 0; c < channels_; ++c) {
            const float v = rows[c] * (rows[c] < 0 ? negative : positive);
            out[c] = static_cast<int16_t>(static_cast<int32_t>(v + 32768.5f) - 32768); // rounds to nearest
        }
        std::fill(out + channels_, out + stride_, int16_t(0));
    }
    end_ += count;
    std::fill_n(out, static_cast<size_t>(last - end_) * stride_, int16_t(0));
}

SanoConv::SanoConv(const ModelLoader& loader, const std::string& name, int in, int out, int kernel,
                   int dilation, int upsample, bool keep)
    : name_(name + ".weight"), in_(in), out_(out), taps_(upsample > 1 ? 2 : kernel), dilation_(dilation),
      upsample_(upsample), pad_(upsample > 1 ? 1 : kernel / 2 * dilation),
      vectors_((in + kLanes - 1) / kLanes), rows_(out * upsample) {
    const ggml_tensor* w = loader.get_tensor(name_);
    const int64_t values = static_cast<int64_t>(in) * kernel;
    const bool quantized = w && ggml_is_quantized(w->type);
    const bool shaped = w && (quantized ? w->ne[0] >= values && w->ne[1] == out
        : w->ne[0] == kernel && w->ne[1] == (upsample > 1 ? out : in) && w->ne[2] == (upsample > 1 ? in : out));
    if (!shaped || (upsample > 1 ? kernel != 2 * upsample : kernel % 2 == 0))
        throw std::runtime_error("invalid Sano convolution: " + name);
    loader.read_f32(name + ".bias", "sanotts", bias_);
    if (bias_.size() != static_cast<size_t>(out)) throw std::runtime_error("invalid Sano bias: " + name);
    weight_ = {w->data, w->type, static_cast<int>(values), out, quantized ? w->nb[1] : w->nb[2]};
    if (upsample > 1 && !quantized) { // [K, out, in] to tap-major rows
        AtomFloats raw;
        loader.read_f32(name_, "sanotts", raw);
        transposed_.resize(raw.size());
        for (int c = 0; c < in; ++c)
            for (int o = 0; o < out; ++o)
                for (int k = 0; k < kernel; ++k)
                    transposed_[(static_cast<size_t>(o) * kernel + k) * in + c] = raw[(static_cast<size_t>(c) * out + o) * kernel + k];
        weight_ = {transposed_.data(), GGML_TYPE_F32, static_cast<int>(values), out, values * sizeof(float)};
    }

    // Walk the window along whichever axis needs fewer slices.
    auto pieces = [](int n) { return (n + kMaxSlice - 1) / kMaxSlice; };
    const bool along_taps = vectors_ * pieces(taps_) < taps_ * pieces(vectors_);
    const int lines = along_taps ? vectors_ : taps_, length = along_taps ? taps_ : vectors_;
    for (int line = 0; line < lines; ++line)
        for (int at = 0; at < length; at += kMaxSlice)
            slices_.push_back({along_taps ? at : line, along_taps ? line : at, std::min(kMaxSlice, length - at), along_taps});

    // Groups fit about 8 KB of weights and never split an output's phases.
    const int fits = 8 * 1024 / (taps_ * vectors_ * kLanes * static_cast<int>(sizeof(int16_t)));
    group_ = std::max(1, std::min({fits, kMaxGroup, rows_}) / upsample_) * upsample_;
    scales_.assign(rows_, 0.0f);
    const int groups = (rows_ + group_ - 1) / group_;
    std::vector<int16_t, AtomAllocator<int16_t>> packed(keep ? static_cast<size_t>(groups) * group_values() : 0);
    ScratchBuffer row((values + 512) * sizeof(float));
    ScratchBuffer spill((values + 512) * sizeof(float), ScratchMemoryKind::Psram);
    for (int o = 0; o < out; ++o) {
        // |sum| <= 32767 * L1(row) stays within int32, for any input.
        const float* v = static_cast<const float*>(row.data);
        atom_matrix_row(weight_, o, static_cast<float*>(row.data), static_cast<float*>(spill.data));
        for (int phase = 0; phase < upsample_; ++phase) {
            float total = 0, largest = 0;
            for (int k = phase; k < kernel; k += upsample_)
                for (int c = 0; c < in; ++c) {
                    const float magnitude = std::fabs(upsample_ > 1 ? v[k * in + c] : v[c * kernel + k]);
                    total += magnitude;
                    largest = std::max(largest, magnitude);
                }
            scales_[o * upsample_ + phase] = std::max(total / (65535 - taps_ * in), largest / 32767);
        }
    }
    if (keep) {
        parallel_for(groups, [&](int g0, int g1) {
            for (int g = g0; g < g1; ++g)
                pack(g * group_, std::min(group_, rows_ - g * group_), packed.data() + static_cast<size_t>(g) * group_values());
        });
        packed_.swap(packed);
    }
}

// int16 weights of rows [first, first + count): [slice][row][slice vectors][8].
void SanoConv::pack(int first, int count, int16_t* dst) const {
    const int kernel = weight_.in / in_;
    ScratchBuffer row((weight_.in + 512) * sizeof(float));
    ScratchBuffer spill((weight_.in + 512) * sizeof(float), ScratchMemoryKind::Psram);
    const float* v = static_cast<const float*>(row.data);
    for (int r = 0, loaded = -1; r < count; ++r) {
        const int o = (first + r) / upsample_, phase = (first + r) % upsample_;
        if (o != loaded) {
            atom_matrix_row(weight_, o, static_cast<float*>(row.data), static_cast<float*>(spill.data));
            loaded = o;
        }
        const float scale = scales_[first + r], inverse = scale > 0 ? 1 / scale : 0;
        // Channel c of a tap: [c][tap] for Conv1d, [tap][c] for ConvTranspose1d.
        const int step = upsample_ > 1 ? 1 : kernel;
        int16_t* base = dst;
        for (const Slice& s : slices_) {
            int16_t* out = base + static_cast<size_t>(r) * s.count * kLanes;
            for (int i = 0; i < s.count; ++i, out += kLanes) {
                const int tap = s.tap + (s.along_taps ? i : 0), c0 = (s.vector + (s.along_taps ? 0 : i)) * kLanes;
                const float* src = upsample_ > 1 ? v + (phase + tap * upsample_) * in_ + c0 : v + c0 * kernel + tap;
                const int real = std::min(kLanes, in_ - c0);
                for (int l = 0; l < real; ++l)
                    out[l] = static_cast<int16_t>(static_cast<int32_t>(src[l * step] * inverse + 32768.5f) - 32768);
                std::fill(out + real, out + kLanes, int16_t(0));
            }
            base += static_cast<size_t>(count) * s.count * kLanes;
        }
    }
    std::fill_n(dst + static_cast<size_t>(count) * taps_ * vectors_ * kLanes, kLanes, int16_t(0));
}

void SanoConv::run(const SanoStream& x, int t0, int t1, float* y, const SanoStream* residual, float gain,
                   bool accumulate) const {
    if (packed_conv::probing() && upsample_ == 1) probe(x, t0, t1);
    // Input frames whose outputs fall in [t0, t1): output t is phase
    // (t + padding) % upsample of input frame (t + padding) / upsample.
    const int padding = upsample_ / 2, phases = upsample_, in0 = (t0 + padding) / phases, in1 = (t1 + padding - 1) / phases + 1;
    // From the first tap of a window to the next; upsampling looks back.
    const ptrdiff_t tap_step = upsample_ > 1 ? -x.stride() : ptrdiff_t(dilation_) * x.stride();
    const int origin = upsample_ > 1 ? 0 : -pad_;
    const SanoMac mac = sano_mac_s16();
    const float undo = residual ? residual->scale() / residual->slope() : 0;
    parallel_for((rows_ + group_ - 1) / group_, [&](int g0, int g1) {
        std::unique_ptr<ScratchBuffer> expanded;
        if (packed_.empty()) expanded = std::make_unique<ScratchBuffer>(group_values() * sizeof(int16_t));
        for (int g = g0; g < g1; ++g) {
            const int first = g * group_, count = std::min(group_, rows_ - first), o0 = first / phases, outs = count / phases;
            const int16_t* weights = packed_.empty() ? static_cast<int16_t*>(expanded->data)
                                                     : packed_.data() + static_cast<size_t>(g) * group_values();
            if (packed_.empty()) pack(first, count, static_cast<int16_t*>(expanded->data));
            float scale[kMaxGroup], bias[kMaxGroup];
            for (int r = 0; r < count; ++r) scale[r] = scales_[first + r] * x.scale() * gain;
            for (int o = 0; o < outs; ++o) bias[o] = bias_[o0 + o] * gain;
            for (int i = in0; i < in1; ++i) {
                int32_t sums[kMaxGroup] = {};
                const int16_t* window = x.frame(i + origin);
                const int16_t* w = weights;
                for (const Slice& s : slices_) {
                    mac(window + s.tap * tap_step + s.vector * kLanes, s.along_taps ? tap_step : kLanes,
                        w, sums, count, s.count);
                    w += static_cast<size_t>(count) * s.count * kLanes;
                }
                if (phases > 1) {
                    const int begin = std::max(0, t0 + padding - i * phases), end = std::min(phases, t1 + padding - i * phases);
                    for (int p = begin; p < end; ++p) {
                        float* out = y + static_cast<size_t>(i * phases + p - padding - t0) * out_ + o0;
                        for (int o = 0; o < outs; ++o) out[o] = sums[o * phases + p] * scale[o * phases + p] + bias[o];
                    }
                    continue;
                }
                float* out = y + static_cast<size_t>(i - t0) * out_ + o0;
                if (residual) {
                    const int16_t* r = residual->frame(i) + o0;
                    for (int o = 0; o < outs; ++o) {
                        const float v = sums[o] * scale[o] + bias[o] + r[o] * (r[o] < 0 ? undo : residual->scale());
                        out[o] = accumulate ? out[o] + v : v;
                    }
                } else {
                    for (int o = 0; o < outs; ++o) out[o] = sums[o] * scale[o] + bias[o];
                }
            }
        }
    });
}

// Calibration: about one input row in 16, channel-major as the stored weights.
void SanoConv::probe(const SanoStream& x, int t0, int t1) const {
    std::vector<float> rows;
    for (int t = t0; t < t1; ++t) {
        if ((t * 2654435761u) >> 28) continue;
        for (int c = 0; c < in_; ++c)
            for (int k = 0; k < taps_; ++k) rows.push_back(x.frame(t - pad_ + k * dilation_)[c] * x.scale());
    }
    if (!rows.empty()) packed_conv::report_probe(name_, rows.data(), rows.size());
}
} // namespace inflect
