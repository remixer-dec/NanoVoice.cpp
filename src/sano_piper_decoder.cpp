#include "sano_piper_decoder.h"

#include "memory_trace.h"
#include "sano_chunk_reuse.h"

#include "../ggml/include/ggml-alloc.h"

#include <algorithm>
#include <array>
#include <cstdio>
#include <limits>
#include <new>
#include <string>
#include <utility>

#ifndef INFLECT_SANO_DECODER_ACTIVATION_BYTES
#define INFLECT_SANO_DECODER_ACTIVATION_BYTES 0
#endif

namespace inflect {
namespace {

constexpr int kBankKernels[3] = {3, 5, 7};
constexpr int kBankDilations1[3] = {1, 2, 3};
constexpr int kBankDilations2[3] = {2, 6, 12};

int stage_radius(const SanoPiperConfig& config, int stage) {
    int radius = 0;
    for (int branch = 0; branch < 3; ++branch) {
        if (config.branch_enabled(stage, branch)) {
            radius = std::max(radius, (kBankKernels[branch] / 2) *
                (kBankDilations1[branch] + kBankDilations2[branch]));
        }
    }
    return radius;
}

int post_radius(const SanoPiperConfig& config) {
    int radius = config.decoder_post_kernel / 2;
    if (config.post_filter_channels > 0) {
        radius += config.post_filter_kernel - 1;
        for (int layer = 0; layer < config.post_filter_layers; ++layer)
            radius += layer + 2;
    }
    return radius;
}

struct DecoderSpan {
    int begin;
    int end;
    int size() const { return end - begin; }
};

// Outputs of pre, up0, up1, up2 and post, in their own temporal units.
// Back-propagating context lets each stage discard its excess halo before
// the next upsample amplifies both its memory and its compute cost.
struct DecoderGeometry {
    std::array<int, 5> scale{{1, 1, 1, 1, 1}};
    std::array<int, 5> halo{};
    std::array<int, 5> channels;

    explicit DecoderGeometry(const SanoPiperConfig& config)
        : channels{{config.decoder_channels[0], config.decoder_channels[1],
                    config.decoder_channels[2], config.decoder_channels[3], 1}} {
        for (int stage = 0; stage < 3; ++stage)
            scale[stage + 1] = scale[stage] * config.decoder_up_strides[stage];
        scale[4] = scale[3];
        halo[3] = post_radius(config);
        for (int stage = 2; stage >= 0; --stage) {
            const int rate = config.decoder_up_strides[stage];
            halo[stage] = (halo[stage + 1] + stage_radius(config, stage) +
                          config.decoder_up_kernels[stage] + rate - 1) / rate;
        }
    }

    DecoderSpan span(int stage, int full_frames, int first_frame, int frames) const {
        return {
            static_cast<int>(std::max<int64_t>(0,
                static_cast<int64_t>(first_frame) * scale[stage] - halo[stage])),
            static_cast<int>(std::min<int64_t>(
                static_cast<int64_t>(full_frames) * scale[stage],
                static_cast<int64_t>(first_frame + frames) * scale[stage] + halo[stage]))
        };
    }

    // Worst interior window: sentence boundaries can only reduce these spans.
    // The borrowed full latent and retained mono audio are separate overheads.
    uint64_t stage_pair_bytes(int frames) const {
        uint64_t previous = 0, peak = 0;
        for (int stage = 0; stage < 5; ++stage) {
            const uint64_t next = (static_cast<uint64_t>(frames) * scale[stage] +
                                   2ULL * halo[stage]) * channels[stage];
            peak = std::max(peak, previous + next);
            previous = next;
        }
        return peak * sizeof(float);
    }

    int core_frames(int frames, size_t budget) const {
        int low = 1, high = frames;
        while (low < high) {
            const int mid = low + (high - low + 1) / 2;
            if (stage_pair_bytes(mid) <= budget) low = mid;
            else high = mid - 1;
        }
        return low;
    }
};

#if defined(INFLECT_LOW_MEMORY)
size_t decoder_activation_budget(int frames) {
    const RuntimeConfig& runtime = runtime_config();
    const size_t configured = runtime.sano_decoder_activation_bytes
        ? runtime.sano_decoder_activation_bytes : INFLECT_SANO_DECODER_ACTIVATION_BYTES;
    if (configured) return configured;

    size_t free_bytes = 0, largest_block = 0;
    if (!runtime.scratch_memory_info ||
        !runtime.scratch_memory_info(ScratchMemoryKind::Psram, &free_bytes, &largest_block)) {
        // Portable fallback for runtimes without a heap-query hook. ESP32
        // supplies the hook and uses its live PSRAM measurements instead.
        return 2 * 1024 * 1024;
    }
    const unsigned percent = std::max(1u, std::min(100u, runtime.sano_decoder_memory_percent));
    const uint64_t audio_bytes = static_cast<uint64_t>(frames) *
        SanoPiperConfig::kHopLength * sizeof(float);
    // Existing latent/model allocations are already absent from free_bytes.
    // Allow for retained mono audio and its eventual public-vector copy as
    // well as the graph/cache workspace that is allocated during decoding.
    const uint64_t reserve = runtime.sano_decoder_workspace_bytes + 2 * audio_bytes;
    const uint64_t available = free_bytes > reserve ? free_bytes - reserve : 0;
    const size_t budget = static_cast<size_t>(std::min(
        available * percent / 100, static_cast<uint64_t>(largest_block) * percent / 100));
    std::fprintf(stderr,
        "[SanoMemory] auto_budget free=%zu largest=%zu reserve=%llu "
        "percent=%u activation_bytes=%zu\n",
        free_bytes, largest_block, static_cast<unsigned long long>(reserve), percent, budget);
    return budget;
}
#endif

bool valid_bias(const ggml_tensor* bias, int out_channels) {
    return bias != nullptr && bias->ne[0] == out_channels &&
           ggml_nelements(bias) >= out_channels;
}

bool valid_conv(
    const ggml_tensor* weight,
    const ggml_tensor* bias,
    int in_channels,
    int out_channels,
    int kernel
) {
    if (!weight || !valid_bias(bias, out_channels)) return false;
    if (ggml_is_quantized(weight->type)) {
        return weight->ne[0] >= static_cast<int64_t>(in_channels) * kernel &&
               weight->ne[1] == out_channels;
    }
    return weight->ne[0] == kernel && weight->ne[1] == in_channels &&
           weight->ne[2] == out_channels;
}

bool valid_conv_transpose(
    const ggml_tensor* weight,
    const ggml_tensor* bias,
    int in_channels,
    int out_channels,
    int kernel
) {
    if (!weight || !valid_bias(bias, out_channels)) return false;
    if (ggml_is_quantized(weight->type)) {
        return weight->ne[0] >= static_cast<int64_t>(in_channels) * kernel &&
               weight->ne[1] == out_channels;
    }
    // PyTorch ConvTranspose1d [in, out, K] is represented by GGML as
    // ne=[K,out,in].
    return weight->ne[0] == kernel && weight->ne[1] == out_channels &&
           weight->ne[2] == in_channels;
}

bool valid_scalar(const ggml_tensor* value) {
    return value != nullptr && ggml_nelements(value) == 1;
}

ggml_context* new_stage_context(size_t bytes = 192 * 1024) {
    struct ggml_init_params params = {
        .mem_size = bytes,
        .mem_buffer = nullptr,
        .no_alloc = true,
    };
    return ggml_init(params);
}

SanoGraphOutput execute_stage(
    ggml_gallocr_t& allocator,
    ggml_context* ctx,
    ggml_cgraph* graph,
    ggml_tensor* input,
    const float* input_data,
    int full_frames,
    int offset,
    ggml_tensor* output,
    ggml_backend_t backend,
    const char* label
) {
    SanoGraphOutput result;
    if (!ctx || !graph || !input || !output || !backend ||
        input->type != GGML_TYPE_F32 || output->type != GGML_TYPE_F32 ||
        !ggml_is_contiguous(output) ||
        !input_data || offset < 0 || offset + input->ne[0] > full_frames) {
        return result;
    }

    if (!allocator) {
        allocator = ggml_gallocr_new(runtime_weight_buffer_type());
        if (!allocator || !ggml_gallocr_reserve(allocator, graph) ||
            !ggml_gallocr_alloc_graph(allocator, graph)) {
            std::fprintf(stderr, "[SanoDecoder] failed to allocate %s graph\n", label);
            if (allocator) ggml_gallocr_free(allocator);
            allocator = nullptr;
            return result;
        }
        mem_trace_graph(label, ctx, allocator);
        std::fprintf(stderr, "[SanoGraph] %s frames=%lld graph_bytes=%zu\n",
                     label, static_cast<long long>(input->ne[0]),
                     ggml_gallocr_get_buffer_size(allocator, 0));
    }
    for (int channel = 0; channel < input->ne[1]; ++channel) {
        ggml_backend_tensor_set(input,
            input_data + static_cast<size_t>(channel) * full_frames + offset,
            channel * input->nb[1], input->ne[0] * sizeof(float));
    }

    const ggml_status status = ggml_backend_graph_compute(backend, graph);
    if (status != GGML_STATUS_SUCCESS) {
        std::fprintf(stderr,
                     "[SanoDecoder] %s graph failed: %s\n",
                     label, ggml_status_to_string(status));
        return result;
    }

    return {output};
}

ggml_tensor* build_residual_bank(
    ggml_context* ctx,
    ModelLoader& loader,
    const SanoPiperConfig& config,
    int stage,
    ggml_tensor* input,
    std::vector<VocoderQuantConv1dOpData>& conv_ops
) {
    const int channels = config.decoder_channels[stage + 1];
    ggml_tensor* sum = nullptr;
    int active = 0;
    ggml_tensor* activated = ggml_leaky_relu(ctx, input, 0.1f, false);
    for (int branch = 0; branch < 3; ++branch) {
        if (!config.branch_enabled(stage, branch)) continue;
        const std::string root =
            "decoder.res" + std::to_string(stage) + ".0.blocks." +
            std::to_string(branch) + ".";
        ggml_tensor* conv1_w = loader.get_tensor(root + "conv1.weight");
        ggml_tensor* conv1_b = loader.get_tensor(root + "conv1.bias");
        ggml_tensor* conv2_w = loader.get_tensor(root + "conv2.weight");
        ggml_tensor* conv2_b = loader.get_tensor(root + "conv2.bias");
        const int kernel = kBankKernels[branch];
        if (!valid_conv(conv1_w, conv1_b, channels, channels, kernel) ||
            !valid_conv(conv2_w, conv2_b, channels, channels, kernel)) {
            std::fprintf(stderr,
                         "[SanoDecoder] invalid residual bank tensor %s\n",
                         root.c_str());
            return nullptr;
        }

        ggml_tensor* value = activated;
        VocoderConvEpilogue first;
        first.residual = input;
        first.simple_residual = true;
        value = packed_conv::conv1d(
            ctx, conv1_w, conv1_b, value, kernel, 1,
            kBankDilations1[branch] * (kernel / 2),
            kBankDilations1[branch], conv_ops, "sano.res.conv1", first);
        conv_ops.back().sano_reuse_eligible = conv1_w->type == GGML_TYPE_Q4_0;
        ggml_tensor* y1 = value;
        VocoderConvEpilogue second;
        second.residual = y1;
        second.simple_residual = true;
        second.accumulation = sum;
        if (active + 1 == config.branch_count(stage))
            second.output_scale = 1.0f / config.branch_count(stage);
        value = packed_conv::conv1d(
            ctx, conv2_w, conv2_b, value, kernel, 1,
            kBankDilations2[branch] * (kernel / 2),
            kBankDilations2[branch], conv_ops, "sano.res.conv2", second, 0.1f);
        conv_ops.back().sano_reuse_eligible = conv2_w->type == GGML_TYPE_Q4_0;
        sum = value;
        ++active;
    }
    if (!sum || active == 0) return nullptr;
    return sum;
}

ggml_tensor* build_post_filter(
    ggml_context* ctx,
    ModelLoader& loader,
    const SanoPiperConfig& config,
    ggml_tensor* audio,
    std::vector<VocoderQuantConv1dOpData>& conv_ops
) {
    if (config.post_filter_channels <= 0) return audio;
    const int channels = config.post_filter_channels;
    ggml_tensor* in_w = loader.get_tensor("decoder.post_filter.in_conv.weight");
    ggml_tensor* in_b = loader.get_tensor("decoder.post_filter.in_conv.bias");
    if (!valid_conv(in_w, in_b, 1, channels, config.post_filter_kernel)) {
        return nullptr;
    }
    ggml_tensor* value = packed_conv::conv1d(
        ctx, in_w, in_b, audio, config.post_filter_kernel, 1,
        config.post_filter_kernel / 2, 1, conv_ops, "sano.post_filter.in");

    for (int layer = 0; layer < config.post_filter_layers; ++layer) {
        const std::string root =
            "decoder.post_filter.units." + std::to_string(layer) + ".";
        ggml_tensor* scale = loader.get_tensor(root + "scale");
        ggml_tensor* conv1_w = loader.get_tensor(root + "conv1.weight");
        ggml_tensor* conv1_b = loader.get_tensor(root + "conv1.bias");
        ggml_tensor* conv2_w = loader.get_tensor(root + "conv2.weight");
        ggml_tensor* conv2_b = loader.get_tensor(root + "conv2.bias");
        if (!valid_scalar(scale) ||
            !valid_conv(conv1_w, conv1_b, channels, channels, 3) ||
            !valid_conv(conv2_w, conv2_b, channels, channels, 3)) {
            return nullptr;
        }
        ggml_tensor* branch = value;
        const int dilation = 1 + layer;
        VocoderConvEpilogue activated;
        activated.activation = VocoderActivation::LeakyRelu;
        branch = packed_conv::conv1d(
            ctx, conv1_w, conv1_b, branch, 3, 1, dilation, dilation,
            conv_ops, "sano.post_filter.conv1", activated, 0.1f);
        VocoderConvEpilogue finish;
        finish.tensor_scale = scale;
        finish.residual = value;
        branch = packed_conv::conv1d(
            ctx, conv2_w, conv2_b, branch, 3, 1, 1, 1,
            conv_ops, "sano.post_filter.conv2", finish);
        value = branch;
    }

    ggml_tensor* out_w = loader.get_tensor("decoder.post_filter.out_conv.weight");
    ggml_tensor* out_b = loader.get_tensor("decoder.post_filter.out_conv.bias");
    if (!valid_conv(out_w, out_b, channels, 1, config.post_filter_kernel)) {
        return nullptr;
    }
    VocoderConvEpilogue finish;
    finish.scale = config.post_filter_scale;
    finish.residual = audio;
    finish.activation = VocoderActivation::Tanh;
    return packed_conv::conv1d(
        ctx, out_w, out_b, value, config.post_filter_kernel, 1,
        config.post_filter_kernel / 2, 1, conv_ops, "sano.post_filter.out", finish);
}

} // namespace

SanoGraphOutput SanoPiperDecoder::run_pre(
    GraphState& state,
    ModelLoader& loader,
    const float* input,
    int full_frames,
    int offset,
    int frames,
    ggml_backend_t backend
) {
    SanoGraphOutput empty;
    const int in_channels = config_.acoustic_out_channels;
    const int out_channels = config_.decoder_channels[0];
    if (frames <= 0 || !input)
        return empty;
    if (state.ctx && state.input->ne[0] == frames) {
        return execute_stage(state.allocator, state.ctx, state.graph, state.input,
            input, full_frames, offset, state.output, backend, "sano.pre");
    }
    state.clear();

    ggml_tensor* weight = loader.get_tensor("decoder.pre.weight");
    ggml_tensor* bias = loader.get_tensor("decoder.pre.bias");
    if (!valid_conv(weight, bias, in_channels, out_channels,
                    config_.decoder_pre_kernel)) {
        std::fprintf(stderr, "[SanoDecoder] invalid decoder.pre tensors\n");
        return empty;
    }

    ggml_context* ctx = new_stage_context();
    if (!ctx) return empty;
    std::vector<VocoderQuantConv1dOpData> conv_ops;
    conv_ops.reserve(1);
    ggml_tensor* source =
        ggml_new_tensor_3d(ctx, GGML_TYPE_F32, frames, in_channels, 1);
    ggml_set_input(source);
    ggml_tensor* value = packed_conv::conv1d(
        ctx, weight, bias, source, config_.decoder_pre_kernel, 1,
        config_.decoder_pre_kernel / 2, 1, conv_ops, "sano.decoder.pre");
    ggml_set_output(value);
    ggml_cgraph* graph = ggml_new_graph_custom(ctx, 128, false);
    ggml_build_forward_expand(graph, value);
    state.ctx = ctx;
    state.graph = graph;
    state.input = source;
    state.output = value;
    state.conv_ops = std::move(conv_ops);
    return execute_stage(state.allocator, ctx, graph, source, input,
                         full_frames, offset, value, backend, "sano.pre");
}

SanoGraphOutput SanoPiperDecoder::run_stage(
    GraphState& state,
    ModelLoader& loader,
    const float* input,
    int full_frames,
    int offset,
    int input_frames,
    int stage,
    ggml_backend_t backend,
    SanoChunkReuse* reuse,
    int next_offset
) {
    SanoGraphOutput empty;
    if (stage < 0 || stage >= 3 || input_frames <= 0) return empty;
    const int in_channels = config_.decoder_channels[stage];
    const int out_channels = config_.decoder_channels[stage + 1];
    if (!input)
        return empty;
    const std::string label = "sano.stage" + std::to_string(stage);
    auto execute = [&]() -> SanoGraphOutput {
        if (reuse) reuse->prepare(state.conv_ops, full_frames, offset, input_frames, next_offset);
        auto result = execute_stage(state.allocator, state.ctx, state.graph, state.input,
            input, full_frames, offset, state.output, backend, label.c_str());
        if (reuse && (!result.tensor || reuse->failed()) && !runtime_cancelled()) {
            // Cache allocation must not prevent a graph that previously fit.
            // A packed-kernel fallback also invalidates cached arithmetic;
            // rerun the graph through the original path before returning it.
            reuse->disable(state.conv_ops);
            std::fprintf(stderr, "[SanoReuse] retrying %s without cache\n", label.c_str());
            result = execute_stage(state.allocator, state.ctx, state.graph, state.input,
                input, full_frames, offset, state.output, backend, label.c_str());
        }
        if (reuse && result.tensor) reuse->commit();
        return result;
    };
    if (state.ctx && state.input->ne[0] == input_frames) {
        return execute();
    }
    state.clear();

    const std::string up = "decoder.up" + std::to_string(stage) + ".";
    ggml_tensor* up_w = loader.get_tensor(up + "weight");
    ggml_tensor* up_b = loader.get_tensor(up + "bias");
    const int kernel = config_.decoder_up_kernels[stage];
    const int stride = config_.decoder_up_strides[stage];
    const int padding = config_.decoder_up_paddings[stage];
    if (!valid_conv_transpose(up_w, up_b, in_channels, out_channels, kernel)) {
        std::fprintf(stderr, "[SanoDecoder] invalid %s tensors\n", up.c_str());
        return empty;
    }

    ggml_context* ctx = new_stage_context(256 * 1024);
    if (!ctx) return empty;
    std::vector<VocoderQuantConv1dOpData> conv_ops;
    conv_ops.reserve(static_cast<size_t>(config_.branch_count(stage)) * 2);
    std::vector<QuantConvTranspose1dOpData> transpose_ops;
    transpose_ops.reserve(1);

    ggml_tensor* source = ggml_new_tensor_3d(
        ctx, GGML_TYPE_F32, input_frames, in_channels, 1);
    ggml_set_input(source);
    ggml_tensor* value = ggml_leaky_relu(ctx, source, 0.1f, false);
    VocoderConvEpilogue up_finish;
    up_finish.bias = up_b;
    value = packed_conv::conv_transpose1d(
        ctx, up_w, value, kernel, stride, padding,
        transpose_ops, "sano.decoder.upsample", up_finish);
    value = build_residual_bank(ctx, loader, config_, stage, value, conv_ops);
    if (!value) {
        ggml_free(ctx);
        return empty;
    }
    ggml_set_output(value);
    ggml_cgraph* graph = ggml_new_graph_custom(ctx, 512, false);
    ggml_build_forward_expand(graph, value);
    state.ctx = ctx;
    state.graph = graph;
    state.input = source;
    state.output = value;
    state.conv_ops = std::move(conv_ops);
    state.transpose_ops = std::move(transpose_ops);
    return execute();
}

SanoGraphOutput SanoPiperDecoder::run_post(
    GraphState& state,
    ModelLoader& loader,
    const float* input,
    int full_frames,
    int offset,
    int frames,
    ggml_backend_t backend
) {
    SanoGraphOutput empty;
    const int channels = config_.decoder_channels[3];
    if (frames <= 0 || !input)
        return empty;
    if (state.ctx && state.input->ne[0] == frames) {
        return execute_stage(state.allocator, state.ctx, state.graph, state.input,
            input, full_frames, offset, state.output, backend, "sano.post");
    }
    state.clear();

    ggml_tensor* post_w = loader.get_tensor("decoder.post.weight");
    ggml_tensor* post_b = loader.get_tensor("decoder.post.bias");
    if (!valid_conv(post_w, post_b, channels, 1, config_.decoder_post_kernel)) {
        std::fprintf(stderr, "[SanoDecoder] invalid decoder.post tensors\n");
        return empty;
    }

    ggml_context* ctx = new_stage_context(256 * 1024);
    if (!ctx) return empty;
    std::vector<VocoderQuantConv1dOpData> conv_ops;
    conv_ops.reserve(1 + static_cast<size_t>(config_.post_filter_layers) * 2 + 2);
    ggml_tensor* source =
        ggml_new_tensor_3d(ctx, GGML_TYPE_F32, frames, channels, 1);
    ggml_set_input(source);
    ggml_tensor* value = source;
    VocoderConvEpilogue finish;
    finish.activation = VocoderActivation::Tanh;
    value = packed_conv::conv1d(
        ctx, post_w, post_b, value, config_.decoder_post_kernel, 1,
        config_.decoder_post_kernel / 2, 1, conv_ops, "sano.decoder.post", finish, 0.01f);
    value = build_post_filter(ctx, loader, config_, value, conv_ops);
    if (!value) {
        ggml_free(ctx);
        return empty;
    }
    ggml_set_output(value);
    ggml_cgraph* graph = ggml_new_graph_custom(ctx, 512, false);
    ggml_build_forward_expand(graph, value);
    state.ctx = ctx;
    state.graph = graph;
    state.input = source;
    state.output = value;
    state.conv_ops = std::move(conv_ops);
    return execute_stage(state.allocator, ctx, graph, source, input,
                         full_frames, offset, value, backend, "sano.post");
}

std::vector<float> SanoPiperDecoder::decode(
    ModelLoader& loader,
    std::vector<float> latent,
    int frames,
    ggml_backend_t backend,
    bool tiled
) {
    if (frames <= 0 || frames > std::numeric_limits<int>::max() /
                                   SanoPiperConfig::kHopLength ||
        latent.size() != static_cast<size_t>(frames) *
                             config_.acoustic_out_channels) {
        return {};
    }

    SanoBuffer audio;
#if defined(INFLECT_LOW_MEMORY)
    const DecoderGeometry geometry(config_);
    const size_t activation_budget = decoder_activation_budget(frames);
    if (tiled && activation_budget == 0) {
        std::fprintf(stderr, "[SanoMemory] insufficient PSRAM after decoder workspace reserve\n");
        return {};
    }
    int core = geometry.core_frames(frames, activation_budget);
    if (tiled && frames > core) {
        const uint32_t started = runtime_now_ms();
        std::fprintf(stderr,
            "[SanoMemory] decoder windows frames=%d core=%d input_halo=%d "
            "stage_pair_bytes=%llu progressive_crop=1\n",
            frames, core, geometry.halo[0] + config_.decoder_pre_kernel / 2,
            static_cast<unsigned long long>(geometry.stage_pair_bytes(core)));
        if (!audio.allocate(static_cast<size_t>(frames) * SanoPiperConfig::kHopLength))
            return {};
        for (int start = 0; start < frames;) {
            runtime_cooperate();
            if (runtime_cancelled()) return {};
            const int end = start + std::min(core, frames - start);
            SanoBuffer window = decode_window(loader, latent.data(), frames, start,
                end - start, backend, true, nullptr);
            if (window.empty()) {
                if (runtime_cancelled() || core == 1) return {};
                // All window graphs and scratch have unwound. Retain the
                // original latent and retry this same uncommitted interval.
                loader.release_selected();
                core = std::max(1, core / 2);
                std::fprintf(stderr,
                    "[SanoMemory] decoder window failed; retry frames=%d core=%d\n",
                    start, core);
                continue;
            }
            window.copy_to(
                audio.data() + static_cast<size_t>(start) * SanoPiperConfig::kHopLength,
                0,
                static_cast<size_t>(end - start) * SanoPiperConfig::kHopLength);
            start = end;
            std::fprintf(stderr, "[SanoProgress] decoder.window frames=%d/%d elapsed_ms=%u\n",
                start, frames, static_cast<unsigned>(runtime_now_ms() - started));
        }
    } else
#endif
    {
        audio = decode_window(loader, latent.data(), frames, 0, frames, backend,
                              tiled, &latent);
    }
    std::vector<float>().swap(latent);
    if (audio.empty() || runtime_cancelled()) return {};
    // All graphs, stage buffers and latent storage are gone before the public
    // vector is allocated. Window outputs use fallible PSRAM scratch buffers.
#if defined(__cpp_exceptions)
    try {
#endif
        return std::vector<float>(audio.data(), audio.data() + audio.size());
#if defined(__cpp_exceptions)
    } catch (const std::bad_alloc&) {
        std::fprintf(stderr, "[SanoMemory] public audio allocation failed samples=%zu\n", audio.size());
        runtime_trace_heap("sano audio allocation failed");
        return {};
    }
#endif
}

SanoBuffer SanoPiperDecoder::decode_window(
    ModelLoader& loader,
    const float* latent,
    int full_frames,
    int first_frame,
    int frames,
    ggml_backend_t backend,
    bool tiled,
    std::vector<float>* consumed_latent
) {
    const DecoderGeometry geometry(config_);
    DecoderSpan current = geometry.span(0, full_frames, first_frame, frames);
    // The converter writes tensors in this exact runtime order so each select
    // becomes one bulk file range on host/ESP backends when alignment permits.
    packed_conv::Q4WeightCache weight_cache;
    GraphState graph_state;
    if (!loader.select({"decoder.pre."})) return {};
    SanoBuffer value = sano_run_tiled(
        latent, full_frames, config_.acoustic_out_channels,
        config_.decoder_channels[0], 1, tiled ? 64 : full_frames, config_.decoder_pre_kernel / 2,
        "decoder.pre", [&](const float* data, int full, int tile_offset, int count) {
            // Copy graph inputs directly from the original channel planes.
            return run_pre(graph_state, loader, data, full, tile_offset,
                           count, backend);
        }, current.begin, current.end);
    graph_state.clear();
    if (consumed_latent) std::vector<float>().swap(*consumed_latent);
    loader.release_selected();
    if (value.empty()) return {};

    int current_frames = current.size();
    for (int stage = 0; stage < 3; ++stage) {
        weight_cache.clear();
        if (!loader.select({
                "decoder.up" + std::to_string(stage) + ".",
                "decoder.res" + std::to_string(stage) + "."})) {
            return {};
        }
        const int radius = stage_radius(config_, stage);
        const int rate = config_.decoder_up_strides[stage];
        const int halo = (radius + config_.decoder_up_kernels[stage] + rate - 1) / rate;
        // The last stage works at audio rate. Keep its graph in a small PSRAM
        // working set instead of retaining many utterance-sized residuals.
        // Spend ~1 MiB of graph memory on Amy's narrow final stage to reduce
        // halo work. Scale the window down for models with wider channels.
        const int cores[] = {32, 64,
            std::max(32, std::min<int>(384, 9216 / config_.decoder_channels[3]))};
        // Each cached output must have the same full receptive field in both
        // windows. Conv2 also contains the sum of earlier residual branches.
        std::array<int, 6> cache_radii{};
        int cache_slots = 0, accumulated_radius = 0;
        const int up_radius = config_.decoder_up_paddings[stage];
        for (int branch = 0; branch < 3; ++branch) {
            if (!config_.branch_enabled(stage, branch)) continue;
            const int first_radius = up_radius + (kBankKernels[branch] / 2) * kBankDilations1[branch];
            cache_radii[cache_slots++] = first_radius;
            accumulated_radius = std::max(accumulated_radius,
                first_radius + (kBankKernels[branch] / 2) * kBankDilations2[branch]);
            cache_radii[cache_slots++] = accumulated_radius;
        }
        bool reuse_enabled = false;
#if defined(INFLECT_LOW_MEMORY) && INFLECT_SANO_CHUNK_REUSE
        reuse_enabled = tiled && current_frames > cores[stage] + halo &&
            runtime_has_s8_dot_blocks_32();
#endif
        SanoChunkReuse reuse(reuse_enabled, config_.decoder_channels[stage + 1],
                            rate, halo, cache_radii, cache_slots);
        const DecoderSpan wanted = geometry.span(stage + 1, full_frames, first_frame, frames);
        // Convert global output coordinates to this compact input's origin.
        // Origins remain in stage frame units, preserving upsample alignment.
        const int output_begin = wanted.begin - current.begin * rate;
        const int output_end = wanted.end - current.begin * rate;
        value = sano_run_tiled(
            value.data(), current_frames, config_.decoder_channels[stage],
            config_.decoder_channels[stage + 1], rate, tiled ? cores[stage] : current_frames, halo,
            ("decoder.stage" + std::to_string(stage)).c_str(),
            [&](const float* data, int full, int offset, int count, int next_offset) {
                return run_stage(graph_state, loader, data, full, offset, count, stage, backend,
                                 reuse_enabled ? &reuse : nullptr, next_offset);
            }, output_begin, output_end);
        graph_state.clear();
        loader.release_selected();
        if (value.empty()) return {};
        current = wanted;
        current_frames = current.size();
    }

    std::vector<std::string> post_prefixes{"decoder.post."};
    weight_cache.clear();
    if (config_.post_filter_channels > 0) {
        post_prefixes.push_back("decoder.post_filter.");
    }
    if (!loader.select(post_prefixes)) return {};
    const int post_halo = post_radius(config_);
    const DecoderSpan wanted = geometry.span(4, full_frames, first_frame, frames);
    value = sano_run_tiled(
        value.data(), current_frames, config_.decoder_channels[3], 1, 1,
        tiled ? (config_.post_filter_channels > 0 ? 512 :
            std::max(64, std::min<int>(4096, 98304 / config_.decoder_channels[3]))) : current_frames,
        post_halo, "decoder.post",
        [&](const float* data, int full, int offset, int count) {
            return run_post(graph_state, loader, data, full, offset, count, backend);
        }, wanted.begin - current.begin, wanted.end - current.begin);
    graph_state.clear();
    loader.release_selected();
    if (value.size() != static_cast<size_t>(frames) *
                            SanoPiperConfig::kHopLength) {
        std::fprintf(stderr,
                     "[SanoDecoder] output length mismatch: got=%zu expected=%zu\n",
                     value.size(),
                     static_cast<size_t>(frames) * SanoPiperConfig::kHopLength);
        return {};
    }
    return value;
}

} // namespace inflect
