#include "sano_piper_decoder.h"
#include "sano_model.h"
#include "inference_runtime.h"
#include "vocoder_model.h"
#include "../ggml/include/ggml-cpu.h"
#include "../ggml/include/gguf.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <unordered_map>
#include <unistd.h>

namespace {
size_t live_bytes = 0, peak_bytes = 0;
bool fail_psram = false;
bool fail_internal_panel = false;
bool fail_panel_after_first = false;
std::atomic<int> panel_requests{0};
std::unordered_map<void*, size_t> allocations;
std::mutex allocation_mutex;
std::atomic<size_t> dot_rows{0};

void require(bool ok, const char* message) {
    if (!ok) { std::fprintf(stderr, "FAIL: %s\n", message); std::exit(1); }
}

void* allocate(size_t bytes, inflect::ScratchMemoryKind kind) {
    if (fail_psram && kind == inflect::ScratchMemoryKind::Psram) return nullptr;
    if (fail_internal_panel && kind == inflect::ScratchMemoryKind::InternalRequired) return nullptr;
    if (fail_panel_after_first && kind == inflect::ScratchMemoryKind::InternalRequired &&
        panel_requests.fetch_add(1, std::memory_order_relaxed) > 0) return nullptr;
    void* ptr = std::malloc(bytes);
    if (ptr) {
        std::lock_guard<std::mutex> lock(allocation_mutex);
        allocations[ptr] = bytes;
        live_bytes += bytes;
        peak_bytes = std::max(peak_bytes, live_bytes);
    }
    return ptr;
}
void release(void* ptr) {
    if (!ptr) return;
    std::lock_guard<std::mutex> lock(allocation_mutex);
    require(allocations.count(ptr) != 0, "untracked scratch free");
    live_bytes -= allocations.at(ptr);
    allocations.erase(ptr);
    std::free(ptr);
}

// Exercise the same Q4/Q8 path selected by the S3 SIMD callback, while keeping
// the numerical oracle portable. Assembly timing remains a device measurement.
void dot(const int8_t* w, const int8_t* x, int32_t* sums, size_t blocks, size_t rows) {
    dot_rows.fetch_add(rows, std::memory_order_relaxed);
    for (size_t row = 0; row < rows; ++row) {
        for (size_t block = 0; block < blocks; ++block) {
            int32_t sum = 0;
            for (size_t k = 0; k < 32; ++k) {
                sum += w[block * 32 + k] * x[(row * blocks + block) * 32 + k];
            }
            sums[row * blocks + block] = sum;
        }
    }
}

void scaled_dot(const int8_t* w, const float* ws, const int8_t* x,
                const float* xs, float* results, size_t blocks, size_t rows,
                bool sparse, uint64_t*, uint64_t*) {
    dot_rows.fetch_add(rows, std::memory_order_relaxed);
    for (size_t row = 0; row < rows; ++row) {
        float result = 0;
        for (size_t block = 0; block < blocks; ++block) {
            const size_t index = row * blocks + block;
            if (sparse && xs[index] == 0) continue;
            int32_t sum = 0;
            for (size_t k = 0; k < 32; ++k)
                sum += w[block * 32 + k] * x[index * 32 + k];
            result += static_cast<float>(sum) * ws[block] * xs[index];
        }
        results[row] = result;
    }
}

float number(size_t index) {
    return static_cast<float>(static_cast<int>((index * 17 + 3) % 31) - 15) * 0.008f;
}

struct Fixture {
    ggml_context* ctx = ggml_init({2 * 1024 * 1024, nullptr, false});
    gguf_context* gguf = gguf_init_empty();
    inflect::SanoConfig config;
    bool quantized;
    int weights = 0;
    explicit Fixture(bool quant) : quantized(quant) {
        config.acoustic_hidden = 12;
        config.acoustic_out_channels = 4;
        config.decoder_channels = {{8, 8, 4, 4}};
        config.post_filter_channels = 4;
        config.post_filter_layers = 2;
        config.post_filter_scale = 0.2f;
        conv("acoustic.output", 12, 4, 1);
        conv("decoder.pre", 4, 8, 7);
        const int kernels[] = {3, 5, 7};
        for (int stage = 0; stage < 3; ++stage) {
            const int in = config.decoder_channels[stage];
            const int out = config.decoder_channels[stage + 1];
            conv("decoder.up" + std::to_string(stage), in, out,
                 config.decoder_up_kernels[stage], true);
            for (int branch = 0; branch < 3; ++branch) {
                const std::string root = "decoder.res" + std::to_string(stage) +
                    ".0.blocks." + std::to_string(branch);
                conv(root + ".conv1", out, out, kernels[branch]);
                conv(root + ".conv2", out, out, kernels[branch]);
            }
        }
        conv("decoder.post", 4, 1, 7);
        conv("decoder.post_filter.in_conv", 1, 4, 9);
        for (int layer = 0; layer < 2; ++layer) {
            const std::string root = "decoder.post_filter.units." + std::to_string(layer);
            conv(root + ".conv1", 4, 4, 3);
            conv(root + ".conv2", 4, 4, 3);
            auto* scale = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 1);
            *static_cast<float*>(scale->data) = 0.15f;
            add(scale, root + ".scale");
        }
        conv("decoder.post_filter.out_conv", 4, 1, 9);
    }
    ~Fixture() { gguf_free(gguf); ggml_free(ctx); }
    void add(ggml_tensor* tensor, const std::string& name) {
        ggml_set_name(tensor, name.c_str());
        gguf_add_tensor(gguf, tensor);
    }
    void conv(const std::string& name, int in, int out, int kernel, bool transpose = false) {
        const bool q4 = quantized && (++weights % 4 != 0);
        ggml_tensor* weight;
        if (q4) {
            const int flat = (in * kernel + 31) / 32 * 32;
            weight = ggml_new_tensor_2d(ctx, GGML_TYPE_Q4_0, flat, out);
            std::vector<float> values(static_cast<size_t>(flat) * out, 0);
            for (int o = 0; o < out; ++o) {
                for (int k = 0; k < in * kernel; ++k) values[o * flat + k] = number(o * in * kernel + k);
            }
            ggml_quantize_chunk(GGML_TYPE_Q4_0, values.data(), weight->data, 0, out, flat, nullptr);
        } else {
            weight = ggml_new_tensor_3d(ctx, GGML_TYPE_F16, kernel,
                                        transpose ? out : in, transpose ? in : out);
            auto* values = static_cast<ggml_fp16_t*>(weight->data);
            for (int64_t i = 0; i < ggml_nelements(weight); ++i) values[i] = ggml_fp32_to_fp16(number(i));
        }
        add(weight, name + ".weight");
        auto* bias = ggml_new_tensor_1d(ctx, GGML_TYPE_F16, out);
        for (int o = 0; o < out; ++o) static_cast<ggml_fp16_t*>(bias->data)[o] = ggml_fp32_to_fp16(number(o + 2));
        add(bias, name + ".bias");
    }
};

void direct_convolutions(ggml_backend_t backend) {
    for (bool transpose : {false, true}) {
        for (int stride : {1, 2, 4, 8}) {
            for (int dilation : {1, 3, 12}) {
                if (transpose && dilation != 1) continue;
                auto* ctx = ggml_init({1024 * 1024, nullptr, false});
                const int frames = 37, in = 3, out = 5, kernel = transpose ? stride * 2 : 7;
                const int pad = transpose ? stride / 2 : dilation * (kernel / 2);
                auto* x = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, frames, in, 1);
                auto* w = ggml_new_tensor_3d(ctx, GGML_TYPE_F16, kernel, transpose ? out : in, transpose ? in : out);
                for (int i = 0; i < frames * in; ++i) static_cast<float*>(x->data)[i] = number(i);
                for (int64_t i = 0; i < ggml_nelements(w); ++i) static_cast<ggml_fp16_t*>(w->data)[i] = ggml_fp32_to_fp16(number(i));
                std::vector<inflect::VocoderQuantConv1dOpData> conv_ops;
                std::vector<inflect::QuantConvTranspose1dOpData> up_ops;
                ggml_tensor* y = transpose
                    ? inflect::packed_conv::conv_transpose1d(ctx, w, x, kernel, stride, pad, up_ops, "test")
                    : inflect::packed_conv::conv1d(ctx, w, nullptr, x, kernel, stride, pad, dilation, conv_ops, "test");
                auto* graph = ggml_new_graph_custom(ctx, 64, false);
                ggml_build_forward_expand(graph, y);
                require(ggml_backend_graph_compute(backend, graph) == GGML_STATUS_SUCCESS, "direct convolution compute");
                for (int o = 0; o < out; ++o) {
                    for (int t = 0; t < y->ne[0]; ++t) {
                        float expected = 0;
                        for (int c = 0; c < in; ++c) {
                            for (int k = 0; k < kernel; ++k) {
                                const int position = transpose ? t + pad - k : t * stride + k * dilation - pad;
                                if (transpose && position % stride != 0) continue;
                                const int source = transpose ? position / stride : position;
                                if (source < 0 || source >= frames) continue;
                                const int wi = transpose ? (c * out + o) * kernel + k : (o * in + c) * kernel + k;
                                expected += static_cast<float*>(x->data)[c * frames + source] *
                                    ggml_fp16_to_fp32(static_cast<ggml_fp16_t*>(w->data)[wi]);
                            }
                        }
                        const float actual = static_cast<float*>(y->data)[o * y->ne[0] + t];
                        require(std::isfinite(actual) && std::abs(actual - expected) < 1e-6f, "direct convolution vs scalar oracle");
                    }
                }
                ggml_free(ctx);
            }
        }
    }
}

void quantized_convolutions(ggml_backend_t backend) {
    struct Q4Block { ggml_fp16_t scale; uint8_t quants[16]; };
    static_assert(sizeof(Q4Block) == 18, "Q4_0 layout");
    for (bool transpose : {false, true}) {
        for (int in : {4, 8, 24, 32, 48, 64, 96, 192}) {
            for (int stride : {1, 4, 8}) {
                for (int conv_kernel : {3, 5, 7}) {
                for (int dilation : {1, 3, 12}) {
                    if (transpose && (dilation != 1 || conv_kernel != 7)) continue;
                    for (int frames : {1, in >= 24 ? 67 : 17}) {
                    auto* ctx = ggml_init({2 * 1024 * 1024, nullptr, false});
                    const int out = 5, batches = 2;
                    const int kernel = transpose ? 2 * stride : conv_kernel;
                    const int pad = transpose ? stride / 2 : dilation * (kernel / 2);
                    const int flat = (in * kernel + 31) / 32 * 32;
                    auto* storage = ggml_new_tensor_3d(ctx, GGML_TYPE_F32,
                        in == 64 ? in : frames, in == 64 ? frames : in, batches);
                    auto* x = in == 64 ? ggml_permute(ctx, storage, 1, 0, 2, 3) : storage;
                    auto* w = ggml_new_tensor_2d(ctx, GGML_TYPE_Q4_0, flat, out);
                    std::vector<float> input(frames * in * batches);
                    // The second batch checks completely zero blocks and strides.
                    for (int b = 0; b < batches; ++b)
                        for (int c = 0; c < in; ++c)
                            for (int t = 0; t < frames; ++t) {
                                const int i = (b * in + c) * frames + t;
                                input[i] = b == 0 ? number(i) : 0.0f;
                                *reinterpret_cast<float*>(static_cast<char*>(x->data) +
                                    b * x->nb[2] + c * x->nb[1] + t * x->nb[0]) = input[i];
                            }
                    auto* bias = !transpose && in == 48 ? ggml_new_tensor_1d(ctx, GGML_TYPE_F32, out) : nullptr;
                    if (bias) for (int o = 0; o < out; ++o)
                        static_cast<float*>(bias->data)[o] = number(o + 41);
                    std::vector<float> weights(flat * out, 0.0f);
                    for (int o = 0; o < out; ++o)
                        for (int k = 0; k < in * kernel; ++k)
                            weights[o * flat + k] = number(o * in * kernel + k);
                    ggml_quantize_chunk(GGML_TYPE_Q4_0, weights.data(), w->data, 0, out, flat, nullptr);
                    std::vector<float> uncached;
                    for (int mode : {0, 1, 2, 3}) {
                        // One representative shape also denies the optional
                        // SRAM panels, exercising the original packed writer.
                        if (mode >= 2 && (transpose || in != 48 || stride != 1)) continue;
                        const size_t budget = mode == 1 ? 64 * 1024 : 0;
                        fail_internal_panel = mode == 2;
                        fail_panel_after_first = mode == 3;
                        panel_requests = 0;
                        inflect::packed_conv::Q4WeightCache cache(budget);
                        std::vector<inflect::VocoderQuantConv1dOpData> conv_ops;
                        std::vector<inflect::QuantConvTranspose1dOpData> up_ops;
                        auto* y = transpose
                            ? inflect::packed_conv::conv_transpose1d(ctx, w, x, kernel, stride, pad, up_ops, "test")
                            : inflect::packed_conv::conv1d(ctx, w, bias, x, kernel, stride, pad, dilation, conv_ops, "test");
                        const auto* cached = transpose ? up_ops.back().cached_values : conv_ops.back().cached_values;
                        require((cached != nullptr) == (budget != 0), "Q4 cache enabled/disabled");
                        auto* graph = ggml_new_graph_custom(ctx, 64, false);
                        ggml_build_forward_expand(graph, y);
                        dot_rows = 0;
                        require(ggml_backend_graph_compute(backend, graph) == GGML_STATUS_SUCCESS, "Q4 convolution compute");
                        require(dot_rows == static_cast<size_t>(ggml_nelements(y)), "all Q4 outputs use packed dot, no float fallback");
                        auto* actual = static_cast<float*>(y->data);
                        // Independent scalar Q4/Q8 oracle: gather a full window,
                        // quantize per 32 values, then decode weight nibbles.
                        std::vector<float> window(flat);
                        for (int b = 0; b < batches; ++b) {
                            for (int t = 0; t < y->ne[0]; ++t) {
                                std::fill(window.begin(), window.end(), 0.0f);
                                for (int c = 0; c < in; ++c) {
                                    for (int k = 0; k < kernel; ++k) {
                                        const int position = transpose ? t + pad - k : t * stride + k * dilation - pad;
                                        if (transpose && position % stride != 0) continue;
                                        const int source = transpose ? position / stride : position;
                                        if (source >= 0 && source < frames)
                                            window[transpose ? k * in + c : c * kernel + k] = input[(b * in + c) * frames + source];
                                    }
                                }
                                for (int o = 0; o < out; ++o) {
                                    const auto* row = reinterpret_cast<const Q4Block*>(static_cast<const char*>(w->data) + o * w->nb[1]);
                                    float expected = 0.0f;
                                    for (int block = 0; block < flat / 32; ++block) {
                                        float maximum = 0.0f;
                                        for (int k = 0; k < 32; ++k) maximum = std::max(maximum, std::fabs(window[block * 32 + k]));
                                        const float scale = maximum / 127.0f;
                                        const float inverse = scale != 0.0f ? 1.0f / scale : 0.0f;
                                        int32_t sum = 0;
                                        for (int k = 0; k < 32; ++k) {
                                            const int q4 = ((row[block].quants[k % 16] >> (k < 16 ? 0 : 4)) & 15) - 8;
                                            const int q8 = static_cast<int>(std::round(window[block * 32 + k] * inverse));
                                            sum += q4 * q8;
                                        }
                                        expected += sum * ggml_fp16_to_fp32(row[block].scale) * ggml_fp16_to_fp32(ggml_fp32_to_fp16(scale));
                                    }
                                    if (bias) expected += static_cast<float*>(bias->data)[o];
                                    const size_t index = (b * out + o) * y->ne[0] + t;
                                    require(std::isfinite(actual[index]) && std::abs(actual[index] - expected) < 1e-6f, "Q4 convolution vs scalar oracle");
                                }
                            }
                        }
                        if (mode == 0) uncached.assign(actual, actual + ggml_nelements(y));
                        else require(std::equal(uncached.begin(), uncached.end(), actual), "Q4 cache preserves exact outputs");
                        fail_internal_panel = false;
                        fail_panel_after_first = false;
                    }
                    ggml_free(ctx);
                    require(live_bytes == 0, "Q4 convolution scratch released");
                    }
                }
                }
            }
        }
    }
    std::puts("PASS Q4 kernels: scalar oracle, cached/uncached, aligned/partial blocks, zero batches");
}
// Scalar float decoder over the whole sentence, straight from the definition.
using Plane = std::vector<std::vector<double>>; // [channel][frame]
struct Reference {
    const inflect::ModelLoader& loader;
    const inflect::SanoConfig& config;
    // [out][in][kernel], from either stored layout.
    double weight(const inflect::AtomFloats& w, const ggml_tensor* t, bool up, int in, int kernel, int o, int c, int k) const {
        if (ggml_is_quantized(t->type)) return w[static_cast<size_t>(o) * t->ne[0] + (up ? k * in + c : c * kernel + k)];
        return up ? w[(static_cast<size_t>(c) * t->ne[1] + o) * kernel + k] : w[(static_cast<size_t>(o) * in + c) * kernel + k];
    }
    Plane conv(const std::string& name, const Plane& x, int out, int kernel, int dilation, double slope, int up = 1) const {
        const int in = static_cast<int>(x.size()), frames = static_cast<int>(x[0].size());
        const ggml_tensor* t = loader.get_tensor(name + ".weight");
        require(t != nullptr, "reference weight");
        // The runtime pads rows without saying so: read whole rows here.
        inflect::AtomFloats w(ggml_nelements(t)), bias;
        if (t->type == GGML_TYPE_F32) std::memcpy(w.data(), t->data, w.size() * sizeof(float));
        else ggml_get_type_traits(t->type)->to_float(t->data, w.data(), static_cast<int64_t>(w.size()));
        loader.read_f32(name + ".bias", "sanotts", bias);
        Plane y(out, std::vector<double>(static_cast<size_t>(frames) * up));
        for (int o = 0; o < out; ++o) {
            for (double& v : y[o]) v = bias[o];
            for (int c = 0; c < in; ++c)
                for (int k = 0; k < kernel; ++k) {
                    const double value = weight(w, t, up > 1, in, kernel, o, c, k);
                    for (int f = 0; f < frames; ++f) {
                        const int at = up > 1 ? f * up + k - up / 2 : f - (k - kernel / 2) * dilation;
                        if (at >= 0 && at < frames * up) y[o][at] += value * x[c][f] * (x[c][f] < 0 ? slope : 1);
                    }
                }
        }
        return y;
    }
    static void add(Plane& y, const Plane& x, double gain = 1) {
        for (size_t c = 0; c < y.size(); ++c) for (size_t f = 0; f < y[c].size(); ++f) y[c][f] = y[c][f] * gain + x[c][f];
    }
    std::vector<double> decode(const std::vector<float>& hidden, int frames) const {
        Plane x(config.acoustic_hidden);
        for (size_t c = 0; c < x.size(); ++c) x[c].assign(hidden.begin() + c * frames, hidden.begin() + (c + 1) * frames);
        x = conv("acoustic.output", x, config.acoustic_out_channels, 1, 1, 1);
        x = conv("decoder.pre", x, config.decoder_channels[0], config.decoder_pre_kernel, 1, 1);
        for (int stage = 0; stage < 3; ++stage) {
            const int out = config.decoder_channels[stage + 1];
            x = conv("decoder.up" + std::to_string(stage), x, out, config.decoder_up_kernels[stage], 1, 0.1, config.decoder_up_strides[stage]);
            Plane sum(out, std::vector<double>(x[0].size()));
            for (int b = 0; b < 3; ++b) {
                if (!config.branch_enabled(stage, b)) continue;
                const std::string root = "decoder.res" + std::to_string(stage) + ".0.blocks." + std::to_string(b);
                Plane y1 = conv(root + ".conv1", x, out, 3 + 2 * b, 1 + b, 0.1);
                add(y1, x);
                Plane y = conv(root + ".conv2", y1, out, 3 + 2 * b, b == 0 ? 2 : 6 * b, 0.1);
                add(y, y1);
                add(sum, y);
            }
            for (auto& channel : sum) for (double& v : channel) v /= config.branch_count(stage);
            x = std::move(sum);
        }
        Plane audio = conv("decoder.post", x, 1, config.decoder_post_kernel, 1, 0.01);
        for (double& v : audio[0]) v = std::tanh(v);
        if (config.post_filter_channels > 0) {
            const int channels = config.post_filter_channels, kernel = config.post_filter_kernel;
            x = conv("decoder.post_filter.in_conv", audio, channels, kernel, 1, 1);
            for (int unit = 0; unit < config.post_filter_layers; ++unit) {
                const std::string root = "decoder.post_filter.units." + std::to_string(unit);
                inflect::AtomFloats scale;
                loader.read_f32(root + ".scale", "sanotts", scale);
                Plane y = conv(root + ".conv2", conv(root + ".conv1", x, channels, 3, 1 + unit, 0.1), channels, 3, 1, 0.1);
                add(y, x, scale[0]);
                x = std::move(y);
            }
            Plane y = conv("decoder.post_filter.out_conv", x, 1, kernel, 1, 1);
            add(y, audio, config.post_filter_scale);
            for (double& v : y[0]) v = std::tanh(v);
            return y[0];
        }
        return audio[0];
    }
};

double signal_to_noise(const std::vector<double>& expected, const std::vector<float>& actual) {
    require(expected.size() == actual.size(), "decoder length");
    double signal = 0, noise = 0;
    for (size_t i = 0; i < expected.size(); ++i) {
        require(std::isfinite(actual[i]), "finite waveform");
        signal += expected[i] * expected[i];
        noise += (expected[i] - actual[i]) * (expected[i] - actual[i]);
    }
    return 10 * std::log10(signal / std::max(noise, 1e-30));
}

void decoder() {
    char path[] = "/tmp/nanovoice-test-XXXXXX";
    const int fd = mkstemp(path);
    require(fd >= 0, "temporary GGUF");
    close(fd);
    for (bool quantized : {false, true}) {
        Fixture fixture(quantized);
        require(gguf_write_to_file(fixture.gguf, path, false), "write fixture GGUF");
        inflect::ModelLoader loader;
        require(loader.open(path), "open fixture GGUF");
        require(!loader.cache_weights(1), "small cache budget falls back");
        require(loader.cache_weights(1024 * 1024), "resident weight cache");
        const size_t before = live_bytes;
        for (int mask : {7, 2}) {
            fixture.config.decoder_branch_masks = {{7, static_cast<uint8_t>(mask), 7}};
            inflect::SanoPiperDecoder decoder;
            decoder.configure(fixture.config);
            size_t peak_short = 0;
            // Shorter than every window, both sides of a block, several blocks.
            for (int frames : {1, 3, 33, 64, 67, 200}) {
                std::vector<float> hidden(static_cast<size_t>(frames) * fixture.config.acoustic_hidden);
                for (size_t i = 0; i < hidden.size(); ++i) hidden[i] = number(i) * (i % 97 < 40 ? 1 : 6);
                require(loader.select({"acoustic.output.", "decoder."}), "select reference weights");
                const auto expected = Reference{loader, fixture.config}.decode(hidden, frames);
                peak_bytes = live_bytes;
                std::vector<float> actual;
                actual.reserve(expected.size());
                size_t largest = 0;
                require(decoder.decode(loader, hidden, frames, [&](const float* samples, size_t count) {
                    actual.insert(actual.end(), samples, samples + count);
                    largest = std::max(largest, count);
                }), "decode");
                const double quality = signal_to_noise(expected, actual);
                std::printf("decoder q4=%d mask=%d frames=%d snr=%.1f dB scratch_peak=%zu\n", quantized, mask, frames, quality, peak_bytes - before);
                require(quality > 60, "int16 pipeline vs float reference");
                require(live_bytes == before, "decoder scratch released");
                if (frames == 67) peak_short = peak_bytes;
                if (frames == 200) require(peak_bytes <= peak_short + 1024, "memory does not grow with the sentence");
            }
            const auto ignore = [](const float*, size_t) {};
            fail_psram = true;
            require(!decoder.decode(loader, std::vector<float>(36, 0.1f), 3, ignore), "allocation failure is recoverable");
            fail_psram = false;
            require(live_bytes == before, "failed decoder releases scratch");
        }
    }
    require(unlink(path) == 0, "remove temporary fixture");
    std::puts("PASS decoder: float reference, sentence edges, constant memory, allocation failure");
}

// A real voice: test-sano-pipeline MODEL.gguf
void voice(ggml_backend_t backend, const char* model_path) {
    inflect::ModelLoader loader;
    inflect::SanoModel model;
    require(loader.open(model_path) && model.configure(loader), "open voice");
    std::vector<int32_t> ids{1, 0};
    for (int i = 0; i < 24; ++i) { ids.push_back(14 + i * 7 % 40); ids.push_back(0); }
    ids.push_back(2);
    require(loader.select({"duration."}), "select durations");
    const auto durations = model.predict_durations(loader, ids, 1, backend);
    require(!durations.empty() && loader.select({"acoustic."}), "durations");
    const auto front = model.predict_latent(loader, ids, durations, backend);
    require(front.frames > 0 && loader.select({"acoustic.output.", "decoder."}), "hidden");
    const auto expected = Reference{loader, model.config()}.decode(front.latent, front.frames);
    inflect::SanoPiperDecoder decoder;
    decoder.configure(model.config());
    std::vector<float> actual;
    require(decoder.decode(loader, front.latent, front.frames, [&](const float* samples, size_t count) {
        actual.insert(actual.end(), samples, samples + count);
    }), "decode");
    std::printf("%s frames=%d snr=%.1f dB\n", model_path, front.frames, signal_to_noise(expected, actual));
}
} // namespace

int main(int argc, char** argv) {
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    inflect::RuntimeConfig runtime;
    runtime.scratch_alloc = allocate;
    runtime.scratch_free = release;
    runtime.dot_s8_blocks_32 = dot;
    runtime.packed_quant_time_tile = 32;
    inflect::configure_runtime(runtime);
    auto* backend = ggml_backend_cpu_init();
    ggml_backend_cpu_set_n_threads(backend, 2);
    {
    inflect::InferenceThreadpoolScope threadpool(backend, 2);
    if (argc > 1) { voice(backend, argv[1]); return 0; }
    direct_convolutions(backend);
    quantized_convolutions(backend);
    runtime.dot_s8_scaled_blocks_32 = scaled_dot;
    inflect::configure_runtime(runtime);
    quantized_convolutions(backend);
    decoder();
    }
    ggml_backend_free(backend);
    return 0;
}
