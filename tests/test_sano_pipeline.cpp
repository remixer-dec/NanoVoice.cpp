#include "sano_piper_decoder.h"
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
    inflect::SanoPiperConfig config;
    bool quantized;
    int weights = 0;
    explicit Fixture(bool quant) : quantized(quant) {
        config.acoustic_out_channels = 4;
        config.decoder_channels = {{8, 8, 4, 4}};
        config.post_filter_channels = 4;
        config.post_filter_layers = 2;
        config.post_filter_scale = 0.2f;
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
void tiled_tail_reuse() {
    for (int halo : {0, 8}) {
        for (int frames : {1, 32, 33, 34, 40, 41, 64, 65, 72, 73}) {
            constexpr int core = 32, channels = 2, rate = 4;
            std::vector<float> input(frames * channels);
            for (size_t i = 0; i < input.size(); ++i) input[i] = static_cast<float>(i + 1);
            int calls = 0;
            auto output = inflect::sano_run_tiled(input.data(), frames, channels, channels,
                rate, core, halo, "test.tail", [&](const float* source, int full, int offset, int count) {
                    ++calls;
                    require(full == frames && offset >= 0 && offset + count <= full,
                            "tail remains within true boundaries");
                    require(count <= core + 2 * halo, "tail reuse does not enlarge graph bound");
                    inflect::SanoBuffer result;
                    require(result.allocate(count * channels * rate), "tail fixture allocation");
                    for (int c = 0; c < channels; ++c)
                        for (int t = 0; t < count * rate; ++t)
                            result.data()[c * count * rate + t] = source[c * full + offset + t / rate];
                    return result;
                });
            require(output.size() == input.size() * rate, "tail output length");
            for (size_t i = 0; i < output.size(); ++i)
                require(output.data()[i] == input[i / rate], "tail output crop and channel order");
            const int expected_calls = std::max(1, (std::max(0, frames - halo) + core - 1) / core);
            require(calls == expected_calls, "tail computed only once");
        }
    }
    require(live_bytes == 0, "tail buffers released");
    std::puts("PASS tiled tail reuse: boundary, crop, graph bound, call count");
}
} // namespace

int main() {
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    inflect::RuntimeConfig runtime;
    runtime.scratch_alloc = allocate;
    runtime.scratch_free = release;
    runtime.dot_s8_blocks_32 = dot;
    runtime.packed_quant_time_tile = 32;
    inflect::configure_runtime(runtime);
    tiled_tail_reuse();
    auto* backend = ggml_backend_cpu_init();
    ggml_backend_cpu_set_n_threads(backend, 2);
    {
    inflect::SanoThreadpoolScope threadpool(backend, 2);
    direct_convolutions(backend);
    quantized_convolutions(backend);
    runtime.dot_s8_scaled_blocks_32 = scaled_dot;
    inflect::configure_runtime(runtime);
    quantized_convolutions(backend);
    char path[] = "/tmp/inflect-sano-test-XXXXXX";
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
        inflect::SanoPiperDecoder decoder(fixture.config);
        for (int frames : {1, 3, 33, 34, 41, 65}) {
            std::vector<float> latent(frames * fixture.config.acoustic_out_channels);
            for (size_t i = 0; i < latent.size(); ++i) latent[i] = number(i);
            const auto reference = decoder.decode(loader, latent, frames, backend, false);
            peak_bytes = live_bytes;
            const auto actual = decoder.decode(loader, latent, frames, backend);
            require(actual.size() == static_cast<size_t>(frames) * 256 && actual.size() == reference.size(), "decoder length");
            float maximum = 0;
            for (size_t i = 0; i < actual.size(); ++i) {
                require(std::isfinite(actual[i]), "finite waveform");
                maximum = std::max(maximum, std::abs(actual[i] - reference[i]));
            }
            require(maximum < 1e-6f, "tiled waveform vs full graph including seams and edges");
            std::printf("PASS mixed_q4=%d frames=%d max_error=%.9g scratch_peak=%zu\n",
                        quantized, frames, maximum, peak_bytes);
            require(live_bytes == 0, "decoder scratch released");
        }
        fail_psram = true;
        require(decoder.decode(loader, std::vector<float>(12, 0.1f), 3, backend).empty(), "allocation failure is recoverable");
        fail_psram = false;
        require(live_bytes == 0, "failed decoder releases scratch");
    }
    require(unlink(path) == 0, "remove temporary fixture");
    }
    ggml_backend_free(backend);
    return 0;
}
