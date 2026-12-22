#pragma once

#include "inflect-nano.h"
#include "model_config.h"
#include "model_loader.h"
#include "../ggml/include/ggml.h"
#include "../ggml/include/ggml-backend.h"
#include <memory>
#include <string>
#include <vector>

namespace inflect {


struct ResBlockWeights {
    std::vector<ggml_tensor*> convs1_w;
    std::vector<ggml_tensor*> convs1_b;
    std::vector<ggml_tensor*> convs2_w;
    std::vector<ggml_tensor*> convs2_b;
    std::vector<ggml_tensor*> acts1_alpha;
    std::vector<ggml_tensor*> acts2_alpha;
};

struct VocoderWeights {
    ggml_tensor* conv_pre_w = nullptr;
    ggml_tensor* conv_pre_b = nullptr;
    std::vector<ggml_tensor*> ups_w;
    std::vector<ggml_tensor*> ups_b;
    std::vector<ggml_tensor*> up_acts_alpha;
    std::vector<ResBlockWeights> resblocks;
    ggml_tensor* post_act_alpha = nullptr;
    ggml_tensor* conv_post_w = nullptr;
    ggml_tensor* conv_post_b = nullptr;
};

enum class VocoderActivation { None, LeakyRelu, Tanh };

// Applied in this order: bias, scale, residual, accumulation, output scale,
// activation. Tensor operands also become graph dependencies, so stage-loaded
// weights and residuals remain alive until the fused convolution completes.
struct VocoderConvEpilogue {
    ggml_tensor* bias = nullptr;
    ggml_tensor* tensor_scale = nullptr;
    ggml_tensor* residual = nullptr;
    ggml_tensor* accumulation = nullptr;
    float scale = 1.0f;
    float output_scale = 1.0f;
    VocoderActivation activation = VocoderActivation::None;
    float negative_slope = 0.1f;
    // Sano's residual banks have a fixed add/add/scale epilogue.
    bool simple_residual = false;
};

struct QuantConvTranspose1dOpData {
    const char* profile_label;
    int kernel_size;
    int stride;
    int crop_left;
    const int8_t* cached_values = nullptr;
    const float* cached_scales = nullptr;
    VocoderConvEpilogue epilogue{};
};

struct VocoderQuantConv1dOpData {
    const char* profile_label;
    int kernel_size;
    int stride;
    int padding;
    int dilation;
    const int8_t* cached_values = nullptr;
    const float* cached_scales = nullptr;
    VocoderConvEpilogue epilogue{};
    // Negative disables input activation; nonnegative is the LeakyReLU slope.
    float input_negative_slope = -1.0f;
};

// Shared convolution entry points used by both the original HiFi-GAN
// vocoder and the Sano Piperlite decoder.  Keeping these declarations here
// makes Sano use the same quantized/ESP32 paths as the existing vocoder.
namespace packed_conv {

void profile_reset();
void profile_log(uint32_t elapsed_ms);

// Calibration (tools/quant_calibrate.cpp): conv1d reports its input as one
// [in * kernel] row per output frame under "x:<weight name>". Floating weights
// only; null disables it.
using Probe = void (*)(const char* name, const float* x, size_t count, void* user);
void set_probe(Probe probe, void* user);
bool probing();
// Rows of a convolution computed elsewhere (sano_conv.cpp).
void report_probe(const std::string& weight_name, const float* rows, size_t count);

// Scoped to graph construction and execution on one synthesis thread. Workers
// receive immutable cache pointers in their op data; weights stay stage-local.
class Q4WeightCache {
public:
    explicit Q4WeightCache(size_t budget = runtime_config().q4_weight_cache_bytes);
    ~Q4WeightCache();
    Q4WeightCache(const Q4WeightCache&) = delete;
    Q4WeightCache& operator=(const Q4WeightCache&) = delete;
    void clear();
    void get(const ggml_tensor* weight, const int8_t*& values, const float*& scales);
private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
    Q4WeightCache* previous_ = nullptr;
};

ggml_tensor* conv1d(
    ggml_context* ctx,
    ggml_tensor* weight,
    ggml_tensor* bias,
    ggml_tensor* input,
    int kernel_size,
    int stride,
    int padding,
    int dilation,
    std::vector<VocoderQuantConv1dOpData>& op_data,
    const char* profile_label,
    const VocoderConvEpilogue& epilogue = {},
    float input_negative_slope = -1.0f);

ggml_tensor* conv_transpose1d(
    ggml_context* ctx,
    ggml_tensor* weight,
    ggml_tensor* input,
    int kernel_size,
    int stride,
    int padding,
    std::vector<QuantConvTranspose1dOpData>& op_data,
    const char* profile_label,
    const VocoderConvEpilogue& epilogue = {});

ggml_tensor* add_channel_bias(
    ggml_context* ctx,
    ggml_tensor* input,
    ggml_tensor* bias);

} // namespace packed_conv

class VocoderModel {
public:
    explicit VocoderModel(const VocoderConfig& config);
    ~VocoderModel();

    bool load(ModelLoader& loader);

    std::vector<float> vocode(
        const std::vector<float>& mel,
        int n_mels,
        int n_frames,
        ggml_backend_t backend
    );

    void vocode_streaming(
        const std::vector<float>& mel,
        int n_mels,
        int n_frames,
        int chunk_frames,
        ggml_backend_t backend,
        AudioCallback callback
    );

#if defined(LOW_MEMORY_DEVICE)
    bool vocode_staged(
        const std::string& model_path,
        const std::vector<float>& mel,
        int n_mels,
        int n_frames,
        ggml_backend_t backend,
        AudioCallback callback
    );
#endif

    int total_upsample() const;
    const VocoderConfig& config() const { return config_; }

private:
    VocoderConfig config_;
    VocoderWeights weights_;
    ggml_context* wctx_ = nullptr; // Non-owning; ModelLoader owns the context.
    std::vector<VocoderQuantConv1dOpData> quant_conv1d_ops_;
    std::vector<QuantConvTranspose1dOpData> quant_conv_transpose_ops_;

    void fold_weight_norm(
        ggml_tensor* dst,
        ggml_tensor* weight_v,
        ggml_tensor* weight_g,
        int dim0,
        int dim1,
        int dim2,
        bool is_transpose
    );

    ggml_tensor* snake(
        ggml_context* gctx,
        ggml_tensor* x,
        ggml_tensor* log_alpha
    );

    ggml_tensor* build_resblock(
        ggml_context* gctx,
        ggml_tensor* x,
        const ResBlockWeights& w,
        int kernel_size,
        int max_depth,
        const VocoderConvEpilogue& epilogue = {}
    );

    ggml_cgraph* build_vocoder_graph(
        ggml_context* gctx,
        ggml_tensor* mel
    );

#if defined(LOW_MEMORY_DEVICE)
    bool load_pre_stage(ModelLoader& loader);
    bool load_upsample_stage(ModelLoader& loader, int stage);
    bool load_post_stage(ModelLoader& loader);

    ggml_cgraph* build_upsample_stage_graph(
        ggml_context* ctx,
        ggml_tensor* input,
        int stage,
        ggml_tensor*& output
    );

    bool decode_segment(
        ModelLoader& loader,
        const std::vector<float>& latent,
        int n_frames,
        int keep_start,
        int keep_end,
        int late_halo,
        ggml_backend_t backend,
        const AudioCallback& callback
    );
    int upsample_halo(int stage, int output_halo) const;
    std::vector<float> run_pre_stage(
        const std::vector<float>& mel,
        int n_mels,
        int n_frames,
        ggml_backend_t backend
    );
    std::vector<float> run_upsample_stage(
        std::vector<float>& input,
        int input_frames,
        int stage,
        ggml_backend_t backend
    );
    std::vector<float> run_upsample_stage_once(
        std::vector<float>& input,
        int input_frames,
        int stage,
        ggml_backend_t backend,
        bool log_completion
    );
    std::vector<float> run_post_stage(
        std::vector<float>& input,
        int n_frames,
        ggml_backend_t backend
    );
#endif
};

} // namespace inflect
