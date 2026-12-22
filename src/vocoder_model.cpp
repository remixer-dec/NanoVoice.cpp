#include "vocoder_model.h"
#include "inflect-nano.h"
#include "memory_trace.h"
#include "vocoder_quant_math.h"
#include "../ggml/include/ggml-cpu.h"
#include <cmath>
#include <cctype>
#include <cstdint>
#include <cstring>
#include <algorithm>
#include <atomic>
#include <cstdlib>
#include <deque>
#include <fstream>
#include <memory>
#include <new>
#include <string>
#include <sys/stat.h>
#include <sys/types.h>
#include <utility>

#if __has_include(<esp_dsp.h>)
#include <esp_dsp.h>
#define HAS_ESP_DSP 1
#else
#define HAS_ESP_DSP 0
#endif

#ifndef INFLECT_USE_ESP_DSP_CONTIG
#define INFLECT_USE_ESP_DSP_CONTIG 0
#endif

#ifndef INFLECT_USE_ESP_DSP_STRIDED
#define INFLECT_USE_ESP_DSP_STRIDED 1
#endif

#ifndef INFLECT_PROFILE_VOCODER_OPS
#define INFLECT_PROFILE_VOCODER_OPS 0
#endif

#ifndef INFLECT_PROFILE_VOCODER_DETAIL
#define INFLECT_PROFILE_VOCODER_DETAIL 0
#endif

namespace inflect {

struct VocoderFloatScratch {
    float* ptr = nullptr;
    size_t cap = 0;

    ~VocoderFloatScratch() {
        runtime_free_scratch(ptr);
    }

#if defined(LOW_MEMORY_DEVICE)
    bool try_resize(size_t n) {
        if (n <= cap) {
            return true;
        }
        runtime_free_scratch(ptr);
        ptr = nullptr;
        cap = 0;
        float* next = static_cast<float*>(
            runtime_alloc_scratch(n * sizeof(float), ScratchMemoryKind::Psram));
        if (next == nullptr) {
            return false;
        }
        ptr = next;
        cap = n;
        return true;
    }
#endif

    void resize(size_t n) {
#if defined(LOW_MEMORY_DEVICE)
        if (!try_resize(n)) {
            fprintf(stderr, "[VocoderModel] scratch allocation failed floats=%zu\n", n);
            std::abort();
        }
#else
        if (n <= cap) {
            return;
        }
        float* next = static_cast<float*>(
            runtime_alloc_scratch(n * sizeof(float), ScratchMemoryKind::Psram));
        if (next == nullptr) {
            fprintf(stderr, "[VocoderModel] scratch allocation failed floats=%zu\n", n);
            std::abort();
        }
        runtime_free_scratch(ptr);
        ptr = next;
        cap = n;
#endif
    }

    float* data() { return ptr; }
    const float* data() const { return ptr; }
};

struct VocoderInternalFloatScratch {
    float* ptr = nullptr;
    size_t cap = 0;

    ~VocoderInternalFloatScratch() {
        runtime_free_scratch(ptr);
    }

    void resize(size_t n) {
        if (n <= cap) {
            return;
        }
        float* next = static_cast<float*>(
            runtime_alloc_scratch(n * sizeof(float), ScratchMemoryKind::InternalPreferred));
        if (next == nullptr) {
            fprintf(stderr, "[VocoderModel] internal scratch allocation failed floats=%zu\n", n);
            std::abort();
        }
        runtime_free_scratch(ptr);
        ptr = next;
        cap = n;
    }

    float* data() { return ptr; }
};

#if defined(LOW_MEMORY_DEVICE)
constexpr int kQ4BlockElements = 32;

struct PackedQ4Block {
    ggml_fp16_t scale;
    uint8_t quants[kQ4BlockElements / 2];
};

static_assert(
    sizeof(PackedQ4Block) ==
        sizeof(ggml_fp16_t) + kQ4BlockElements / 2,
    "unexpected Q4_0 block layout");

using Q4Q8Scale = float;

static Q4Q8Scale cache_weight_scale(ggml_fp16_t scale) {
    return ggml_fp16_to_fp32(scale);
}

static float read_cached_scale(Q4Q8Scale scale) {
    return scale;
}

struct VocoderInternalByteScratch {
    void* allocation = nullptr;
    void* ptr = nullptr;
    size_t cap = 0;

    ~VocoderInternalByteScratch() {
        runtime_free_scratch(allocation);
    }

    void clear() {
        runtime_free_scratch(allocation);
        allocation = ptr = nullptr;
        cap = 0;
    }

    bool try_resize(size_t n, ScratchMemoryKind kind = ScratchMemoryKind::InternalPreferred) {
        if (n <= cap) {
            return true;
        }
        runtime_free_scratch(allocation);
        allocation = runtime_alloc_scratch(
            n + 15, kind);
        if (allocation == nullptr) {
            ptr = nullptr;
            cap = 0;
            return false;
        }
        const uintptr_t address =
            reinterpret_cast<uintptr_t>(allocation);
        ptr = reinterpret_cast<void*>(
            (address + 15) & ~uintptr_t(15));
        cap = n;
        return true;
    }

    void* data() { return ptr; }
    const void* data() const { return ptr; }
};
#endif

static uint32_t now_ms() { return runtime_now_ms(); }

#if INFLECT_PROFILE_VOCODER_OPS
struct VocodeOpProfile {
    std::atomic<uint32_t> conv1d_calls{0};
    std::atomic<uint32_t> conv_transpose_calls{0};
    std::atomic<uint64_t> conv1d_ms{0};
    std::atomic<uint64_t> conv_transpose_ms{0};
    std::atomic<uint64_t> conv1d_outputs{0};
    std::atomic<uint64_t> conv_transpose_outputs{0};
    std::atomic<uint64_t> conv1d_macs{0};
    std::atomic<uint64_t> conv_transpose_macs{0};
};

static VocodeOpProfile g_vocode_profile;

struct VocodePackedProfile {
    std::atomic<uint64_t> input_gather_cycles{0};
    std::atomic<uint64_t> reused_input_blocks{0};
    std::atomic<uint64_t> input_quant_cycles{0};
    std::atomic<uint64_t> input_max_cycles{0};
    std::atomic<uint64_t> input_scale_cycles{0};
    std::atomic<uint64_t> input_convert_cycles{0};
    std::atomic<uint64_t> q4_unpack_cycles{0};
    std::atomic<uint64_t> s8_dot_cycles{0};
    std::atomic<uint64_t> scale_reduce_cycles{0};
    std::atomic<uint64_t> output_write_cycles{0};
};

static VocodePackedProfile g_vocode_packed_profile;

// Allocate only for a profiled Sano run; larger Inflect models do not acquire
// another scratch/cache allocation. Updates happen once per worker/operator.
struct SanoPackedShape {
    const char* label = nullptr;
    int kernel = 0, dilation = 0, in_channels = 0, out_channels = 0, tile = 0;
    bool panel = false, cached_weight = false;
    uint64_t calls = 0, gather = 0, quant = 0, unpack = 0, dot = 0, epilogue = 0, store = 0;
};
static constexpr int kSanoProfileShapes = 64;
static SanoPackedShape* g_sano_shapes = nullptr;
static int g_sano_shape_count = 0;
static std::atomic_flag g_sano_shape_lock = ATOMIC_FLAG_INIT;

static void sano_profile_clear_shapes() {
    if (g_sano_shapes) {
        for (int i = 0; i < kSanoProfileShapes; ++i) g_sano_shapes[i].~SanoPackedShape();
        runtime_free_scratch(g_sano_shapes);
    }
    g_sano_shapes = nullptr;
    g_sano_shape_count = 0;
}

static void sano_profile_add_shape(const SanoPackedShape& value) {
    if (!value.label || std::strncmp(value.label, "sano.", 5) != 0) return;
    while (g_sano_shape_lock.test_and_set(std::memory_order_acquire)) {}
    if (!g_sano_shapes) {
        g_sano_shapes = static_cast<SanoPackedShape*>(runtime_alloc_scratch(
            kSanoProfileShapes * sizeof(SanoPackedShape), ScratchMemoryKind::Psram));
        if (g_sano_shapes) {
            for (int i = 0; i < kSanoProfileShapes; ++i) new (g_sano_shapes + i) SanoPackedShape();
        }
    }
    if (g_sano_shapes) {
        int index = 0;
        for (; index < g_sano_shape_count; ++index) {
            const auto& entry = g_sano_shapes[index];
            if (std::strcmp(entry.label, value.label) == 0 &&
                entry.kernel == value.kernel && entry.dilation == value.dilation &&
                entry.in_channels == value.in_channels && entry.out_channels == value.out_channels &&
                entry.tile == value.tile && entry.panel == value.panel &&
                entry.cached_weight == value.cached_weight) break;
        }
        if (index == g_sano_shape_count && index < kSanoProfileShapes) {
            g_sano_shapes[index] = value;
            ++g_sano_shape_count;
        } else if (index < g_sano_shape_count) {
            auto& entry = g_sano_shapes[index];
            entry.calls += value.calls;
            entry.gather += value.gather;
            entry.quant += value.quant;
            entry.unpack += value.unpack;
            entry.dot += value.dot;
            entry.epilogue += value.epilogue;
            entry.store += value.store;
        }
    }
    g_sano_shape_lock.clear(std::memory_order_release);
}

struct VocodeOpProfileBucket {
    const char* label;
    std::atomic<uint32_t> calls;
    std::atomic<uint64_t> elapsed_ms;
    std::atomic<uint64_t> outputs;
    std::atomic<uint64_t> macs;
    std::atomic<uint64_t> input_blocks;
    std::atomic<uint64_t> zero_input_blocks;
    std::atomic<uint64_t> input_values;
    std::atomic<uint64_t> zero_input_values;
};

static VocodeOpProfileBucket g_vocode_profile_buckets[] = {
    {"conv_pre", {}, {}, {}, {}, {}, {}, {}, {}},
    {"upsample", {}, {}, {}, {}, {}, {}, {}, {}},
    {"resblock.convs1", {}, {}, {}, {}, {}, {}, {}, {}},
    {"resblock.convs2", {}, {}, {}, {}, {}, {}, {}, {}},
    {"conv_post", {}, {}, {}, {}, {}, {}, {}, {}},
    {"sano.duration", {}, {}, {}, {}, {}, {}, {}, {}},
    {"sano.acoustic.token", {}, {}, {}, {}, {}, {}, {}, {}},
    {"sano.acoustic.frame", {}, {}, {}, {}, {}, {}, {}, {}},
    {"sano.decoder.pre", {}, {}, {}, {}, {}, {}, {}, {}},
    {"sano.decoder.upsample", {}, {}, {}, {}, {}, {}, {}, {}},
    {"sano.res.conv1", {}, {}, {}, {}, {}, {}, {}, {}},
    {"sano.res.conv2", {}, {}, {}, {}, {}, {}, {}, {}},
    {"sano.decoder.post", {}, {}, {}, {}, {}, {}, {}, {}},
    {"sano.post_filter.in", {}, {}, {}, {}, {}, {}, {}, {}},
    {"sano.post_filter.conv1", {}, {}, {}, {}, {}, {}, {}, {}},
    {"sano.post_filter.conv2", {}, {}, {}, {}, {}, {}, {}, {}},
    {"sano.post_filter.out", {}, {}, {}, {}, {}, {}, {}, {}},
};

static void vocode_profile_reset() {
    sano_profile_clear_shapes();
    g_vocode_profile.conv1d_calls.store(0);
    g_vocode_profile.conv_transpose_calls.store(0);
    g_vocode_profile.conv1d_ms.store(0);
    g_vocode_profile.conv_transpose_ms.store(0);
    g_vocode_profile.conv1d_outputs.store(0);
    g_vocode_profile.conv_transpose_outputs.store(0);
    g_vocode_profile.conv1d_macs.store(0);
    g_vocode_profile.conv_transpose_macs.store(0);
    g_vocode_packed_profile.input_quant_cycles.store(0);
    g_vocode_packed_profile.input_gather_cycles.store(0);
    g_vocode_packed_profile.reused_input_blocks.store(0);
    g_vocode_packed_profile.input_max_cycles.store(0);
    g_vocode_packed_profile.input_scale_cycles.store(0);
    g_vocode_packed_profile.input_convert_cycles.store(0);
    g_vocode_packed_profile.q4_unpack_cycles.store(0);
    g_vocode_packed_profile.s8_dot_cycles.store(0);
    g_vocode_packed_profile.scale_reduce_cycles.store(0);
    g_vocode_packed_profile.output_write_cycles.store(0);
    for (auto& bucket : g_vocode_profile_buckets) {
        bucket.calls.store(0);
        bucket.elapsed_ms.store(0);
        bucket.outputs.store(0);
        bucket.macs.store(0);
        bucket.input_blocks.store(0);
        bucket.zero_input_blocks.store(0);
        bucket.input_values.store(0);
        bucket.zero_input_values.store(0);
    }
}

static void vocode_profile_add_packed(
    uint64_t input_gather_cycles,
    uint64_t reused_input_blocks,
    uint64_t input_quant_cycles,
    uint64_t input_max_cycles,
    uint64_t input_scale_cycles,
    uint64_t input_convert_cycles,
    uint64_t q4_unpack_cycles,
    uint64_t s8_dot_cycles,
    uint64_t scale_reduce_cycles,
    uint64_t output_write_cycles
) {
    g_vocode_packed_profile.input_gather_cycles.fetch_add(
        input_gather_cycles);
    g_vocode_packed_profile.reused_input_blocks.fetch_add(
        reused_input_blocks);
    g_vocode_packed_profile.input_quant_cycles.fetch_add(
        input_quant_cycles);
    g_vocode_packed_profile.input_max_cycles.fetch_add(
        input_max_cycles);
    g_vocode_packed_profile.input_scale_cycles.fetch_add(
        input_scale_cycles);
    g_vocode_packed_profile.input_convert_cycles.fetch_add(
        input_convert_cycles);
    g_vocode_packed_profile.q4_unpack_cycles.fetch_add(
        q4_unpack_cycles);
    g_vocode_packed_profile.s8_dot_cycles.fetch_add(
        s8_dot_cycles);
    g_vocode_packed_profile.scale_reduce_cycles.fetch_add(
        scale_reduce_cycles);
    g_vocode_packed_profile.output_write_cycles.fetch_add(
        output_write_cycles);
}

static void vocode_profile_add_input_sparsity(
    const char* label,
    uint64_t input_blocks,
    uint64_t zero_input_blocks,
    uint64_t input_values,
    uint64_t zero_input_values
) {
    if (label == nullptr) {
        return;
    }
    for (auto& bucket : g_vocode_profile_buckets) {
        if (std::strcmp(bucket.label, label) == 0) {
            bucket.input_blocks.fetch_add(input_blocks);
            bucket.zero_input_blocks.fetch_add(
                zero_input_blocks);
            bucket.input_values.fetch_add(input_values);
            bucket.zero_input_values.fetch_add(
                zero_input_values);
            return;
        }
    }
}

static void vocode_profile_add_bucket(const char* label, uint32_t elapsed_ms, uint64_t outputs, uint64_t macs) {
    if (label == nullptr) {
        return;
    }
    for (auto& bucket : g_vocode_profile_buckets) {
        if (std::strcmp(bucket.label, label) == 0) {
            bucket.calls.fetch_add(1);
            bucket.elapsed_ms.fetch_add(elapsed_ms);
            bucket.outputs.fetch_add(outputs);
            bucket.macs.fetch_add(macs);
            return;
        }
    }
}

static void vocode_profile_add_conv1d(const char* label, uint32_t elapsed_ms, uint64_t outputs, uint64_t macs) {
    g_vocode_profile.conv1d_calls.fetch_add(1);
    g_vocode_profile.conv1d_ms.fetch_add(elapsed_ms);
    g_vocode_profile.conv1d_outputs.fetch_add(outputs);
    g_vocode_profile.conv1d_macs.fetch_add(macs);
    vocode_profile_add_bucket(label, elapsed_ms, outputs, macs);
}

static void vocode_profile_add_conv_transpose(const char* label, uint32_t elapsed_ms, uint64_t outputs, uint64_t macs) {
    g_vocode_profile.conv_transpose_calls.fetch_add(1);
    g_vocode_profile.conv_transpose_ms.fetch_add(elapsed_ms);
    g_vocode_profile.conv_transpose_outputs.fetch_add(outputs);
    g_vocode_profile.conv_transpose_macs.fetch_add(macs);
    vocode_profile_add_bucket(label, elapsed_ms, outputs, macs);
}

static void vocode_profile_log(uint32_t graph_compute_ms) {
    const uint64_t conv1d_ms = g_vocode_profile.conv1d_ms.load();
    const uint64_t conv_transpose_ms = g_vocode_profile.conv_transpose_ms.load();
    const uint64_t custom_worker_ms =
        conv1d_ms + conv_transpose_ms;
    const uint64_t active_workers_x100 =
        graph_compute_ms > 0
            ? custom_worker_ms * 100ULL / graph_compute_ms
            : 0;
    fprintf(stderr,
            "[VocoderProfile] graph_ms=%u custom_worker_ms=%llu "
            "active_workers_x100=%llu "
            "conv1d_calls=%u conv1d_ms=%llu conv1d_outputs=%llu conv1d_macs=%llu "
            "convT_calls=%u convT_ms=%llu convT_outputs=%llu convT_macs=%llu\n",
            (unsigned)graph_compute_ms,
            (unsigned long long)custom_worker_ms,
            (unsigned long long)active_workers_x100,
            (unsigned)g_vocode_profile.conv1d_calls.load(),
            (unsigned long long)conv1d_ms,
            (unsigned long long)g_vocode_profile.conv1d_outputs.load(),
            (unsigned long long)g_vocode_profile.conv1d_macs.load(),
            (unsigned)g_vocode_profile.conv_transpose_calls.load(),
            (unsigned long long)conv_transpose_ms,
            (unsigned long long)g_vocode_profile.conv_transpose_outputs.load(),
            (unsigned long long)g_vocode_profile.conv_transpose_macs.load());
    for (const auto& bucket : g_vocode_profile_buckets) {
        const uint32_t calls = bucket.calls.load();
        if (calls == 0) {
            continue;
        }
        const uint64_t elapsed_ms = bucket.elapsed_ms.load();
        const uint64_t outputs = bucket.outputs.load();
        const uint64_t macs = bucket.macs.load();
        fprintf(stderr,
                "[VocoderProfile] op=%s calls=%u ms=%llu outputs=%llu macs=%llu us_per_output=%llu ns_per_mac=%llu\n",
                bucket.label,
                (unsigned)calls,
                (unsigned long long)elapsed_ms,
                (unsigned long long)outputs,
                (unsigned long long)macs,
                outputs > 0 ? (unsigned long long)((elapsed_ms * 1000ULL) / outputs) : 0ULL,
                macs > 0 ? (unsigned long long)((elapsed_ms * 1000000ULL) / macs) : 0ULL);
        const uint64_t input_blocks =
            bucket.input_blocks.load();
        const uint64_t zero_input_blocks =
            bucket.zero_input_blocks.load();
        const uint64_t input_values =
            bucket.input_values.load();
        const uint64_t zero_input_values =
            bucket.zero_input_values.load();
        if (INFLECT_PROFILE_VOCODER_DETAIL && input_blocks > 0) {
            fprintf(
                stderr,
                "[VocoderInputSparsity] op=%s "
                "blocks=%llu zero_blocks=%llu "
                "zero_blocks_pct_x100=%llu "
                "values=%llu zero_values=%llu "
                "zero_values_pct_x100=%llu\n",
                bucket.label,
                (unsigned long long)input_blocks,
                (unsigned long long)zero_input_blocks,
                (unsigned long long)(
                    zero_input_blocks * 10000ULL /
                    input_blocks),
                (unsigned long long)input_values,
                (unsigned long long)zero_input_values,
                (unsigned long long)(
                    input_values > 0
                        ? zero_input_values * 10000ULL /
                              input_values
                        : 0));
        }
    }
#if defined(LOW_MEMORY_DEVICE)
    fprintf(stderr,
            "[VocoderPackedProfile] tile=%d detail=%d input_gather_cycles=%llu "
            "reused_input_blocks=%llu "
            "input_quant_cycles=%llu "
            "input_max_cycles=%llu input_scale_cycles=%llu "
            "input_convert_cycles=%llu "
            "q4_unpack_cycles=%llu dot_reduce_cycles=%llu s8_dot_cycles=%llu "
            "scale_reduce_cycles=%llu output_write_cycles=%llu\n",
            runtime_packed_quant_time_tile(),
            INFLECT_PROFILE_VOCODER_DETAIL,
            (unsigned long long)
                g_vocode_packed_profile.input_gather_cycles.load(),
            (unsigned long long)
                g_vocode_packed_profile.reused_input_blocks.load(),
            (unsigned long long)
                g_vocode_packed_profile.input_quant_cycles.load(),
            (unsigned long long)
                g_vocode_packed_profile.input_max_cycles.load(),
            (unsigned long long)
                g_vocode_packed_profile.input_scale_cycles.load(),
            (unsigned long long)
                g_vocode_packed_profile.input_convert_cycles.load(),
            (unsigned long long)
                g_vocode_packed_profile.q4_unpack_cycles.load(),
            (unsigned long long)(g_vocode_packed_profile.s8_dot_cycles.load() +
                g_vocode_packed_profile.scale_reduce_cycles.load()),
            (unsigned long long)
                g_vocode_packed_profile.s8_dot_cycles.load(),
            (unsigned long long)
                g_vocode_packed_profile.scale_reduce_cycles.load(),
            (unsigned long long)
                g_vocode_packed_profile.output_write_cycles.load());
#endif
    for (int i = 0; i < g_sano_shape_count; ++i) {
        const auto& s = g_sano_shapes[i];
        std::fprintf(stderr,
            "[SanoPackedShape] op=%s kernel=%d dilation=%d channels=%d->%d tile=%d "
            "pack=%s cached_weight=%d calls=%llu gather_cycles=%llu quant_cycles=%llu "
            "unpack_cycles=%llu dot_reduce_cycles=%llu epilogue_cycles=%llu store_cycles=%llu\n",
            s.label, s.kernel, s.dilation, s.in_channels, s.out_channels, s.tile,
            s.panel ? "panel" : "writer", s.cached_weight ? 1 : 0,
            static_cast<unsigned long long>(s.calls), static_cast<unsigned long long>(s.gather),
            static_cast<unsigned long long>(s.quant), static_cast<unsigned long long>(s.unpack),
            static_cast<unsigned long long>(s.dot), static_cast<unsigned long long>(s.epilogue),
            static_cast<unsigned long long>(s.store));
    }
    sano_profile_clear_shapes();
}
#else
static void vocode_profile_reset() {}
static void vocode_profile_add_conv1d(const char*, uint32_t, uint64_t, uint64_t) {}
static void vocode_profile_add_conv_transpose(const char*, uint32_t, uint64_t, uint64_t) {}
static void vocode_profile_log(uint32_t) {}
#endif

static ggml_tensor* channel_param_3d(ggml_context* gctx, ggml_tensor* t) {
    return ggml_reshape_3d(gctx, t, 1, t->ne[0], 1);
}

static float dot_f32_strided(const float* a, int step_a, const float* b, int step_b, int n) {
    float out = 0.0f;
    if (n <= 0) {
        return 0.0f;
    }
#if HAS_ESP_DSP && INFLECT_USE_ESP_DSP_CONTIG
    if (step_a == 1 && step_b == 1) {
        if (dsps_dotprod_f32(a, b, &out, n) == ESP_OK) {
            return out;
        }
    }
#endif
#if HAS_ESP_DSP && INFLECT_USE_ESP_DSP_STRIDED
    if (step_a > 0 && step_b > 0) {
        out = 0.0f;
        if (dsps_dotprode_f32(a, b, &out, n, step_a, step_b) == ESP_OK) {
            return out;
        }
    }
    out = 0.0f;
#endif
    int i = 0;
    for (; i + 3 < n; i += 4) {
        out += a[i * step_a] * b[i * step_b] +
               a[(i + 1) * step_a] * b[(i + 1) * step_b] +
               a[(i + 2) * step_a] * b[(i + 2) * step_b] +
               a[(i + 3) * step_a] * b[(i + 3) * step_b];
    }
    for (; i < n; i++) {
        out += a[i * step_a] * b[i * step_b];
    }
    return out;
}

static float tensor_get_f32(const ggml_tensor* t, int64_t i0, int64_t i1 = 0, int64_t i2 = 0) {
    const char* ptr = (const char*)t->data + i0 * t->nb[0] + i1 * t->nb[1] + i2 * t->nb[2];
    switch (t->type) {
        case GGML_TYPE_F32:
            return *(const float*)ptr;
        case GGML_TYPE_F16:
            return ggml_fp16_to_fp32(*(const ggml_fp16_t*)ptr);
        default:
            break;
    }
    if (ggml_is_quantized(t->type)) {
        const auto* traits = ggml_get_type_traits(t->type);
        if (!traits || !traits->to_float) {
            fprintf(stderr, "[VocoderModel] unsupported quantized tensor read type %s for %s\n",
                    ggml_type_name(t->type), t->name);
            std::abort();
        }

        const char* row_ptr = (const char*)t->data + i1 * t->nb[1] + i2 * t->nb[2];
        struct QuantRowCache {
            const ggml_tensor* tensor = nullptr;
            const char* row = nullptr;
            std::vector<float> values;
        };
        thread_local QuantRowCache cache;
        if (cache.tensor != t || cache.row != row_ptr || (int64_t)cache.values.size() != t->ne[0]) {
            cache.tensor = t;
            cache.row = row_ptr;
            cache.values.resize(t->ne[0]);
            traits->to_float(row_ptr, cache.values.data(), t->ne[0]);
        }
        return cache.values[i0];
    }
    fprintf(stderr, "[VocoderModel] unsupported direct tensor read type %s for %s\n",
            ggml_type_name(t->type), t->name);
    std::abort();
}

static void tensor_set_f32(ggml_tensor* t, float v, int64_t i0, int64_t i1, int64_t i2) {
    if (t->type != GGML_TYPE_F32) {
        fprintf(stderr, "[VocoderModel] unsupported direct tensor write type %s for %s\n",
                ggml_type_name(t->type), t->name);
        std::abort();
    }
    *(float*)((char*)t->data + i0 * t->nb[0] + i1 * t->nb[1] + i2 * t->nb[2]) = v;
}

static bool is_resblock_conv_label(const char* label) {
    return label != nullptr &&
           (std::strcmp(label, "resblock.convs1") == 0 ||
            std::strcmp(label, "resblock.convs2") == 0);
}

static inline float conv_input_value(float value, float negative_slope) {
    if (negative_slope < 0.0f) return value;
    return (value > 0.0f ? value : 0.0f) +
        negative_slope * (value < 0.0f ? value : 0.0f);
}

static inline void conv_input_strip(float* values, int count, float negative_slope) {
    if (negative_slope < 0.0f) return;
    for (int i = 0; i < count; ++i)
        values[i] = conv_input_value(values[i], negative_slope);
}

static bool has_conv_epilogue(const VocoderConvEpilogue& p) {
    return p.bias || p.tensor_scale || p.residual || p.accumulation ||
        p.scale != 1.0f || p.output_scale != 1.0f ||
        p.activation != VocoderActivation::None;
}

// Process a contiguous strip while its convolution output is still hot. No
// extra activation buffer or graph barrier is needed for a custom convolution.
static void conv_epilogue_strip(float* values, int count, int64_t time,
                                int64_t channel, int64_t batch,
                                const VocoderConvEpilogue& p,
                                int time_step = 1) {
    if (!has_conv_epilogue(p)) return;
    const float bias = p.bias ? tensor_get_f32(p.bias, channel) : 0.0f;
    const float scale = p.tensor_scale ? tensor_get_f32(p.tensor_scale, 0) : p.scale;
    const bool scaled = p.tensor_scale || p.scale != 1.0f;
    const char* residual = p.residual
        ? static_cast<const char*>(p.residual->data) + time * p.residual->nb[0] +
              channel * p.residual->nb[1] + batch * p.residual->nb[2]
        : nullptr;
    const char* accumulation = p.accumulation
        ? static_cast<const char*>(p.accumulation->data) + time * p.accumulation->nb[0] +
              channel * p.accumulation->nb[1] + batch * p.accumulation->nb[2]
        : nullptr;
    if (p.simple_residual && residual && !p.bias && !scaled &&
        p.activation == VocoderActivation::None && time_step == 1 &&
        p.residual->nb[0] == sizeof(float) &&
        (!p.accumulation || p.accumulation->nb[0] == sizeof(float))) {
        const auto* r = reinterpret_cast<const float*>(residual);
        const auto* a = reinterpret_cast<const float*>(accumulation);
        // Hoist optional operations out of Sano's per-sample loop. Preserve
        // the original add, accumulation, then output-scale rounding order.
        if (a) {
            if (p.output_scale == 1.0f) {
                for (int i = 0; i < count; ++i) values[i] = a[i] + (values[i] + r[i]);
            } else {
                for (int i = 0; i < count; ++i)
                    values[i] = (a[i] + (values[i] + r[i])) * p.output_scale;
            }
        } else if (p.output_scale == 1.0f) {
            for (int i = 0; i < count; ++i) values[i] += r[i];
        } else {
            for (int i = 0; i < count; ++i) values[i] = (values[i] + r[i]) * p.output_scale;
        }
        return;
    }
    for (int i = 0; i < count; ++i) {
        float value = values[i];
        if (p.bias) value += bias;
        if (scaled) {
            // Preserve the separate F32 multiply/add rounding of the old graph.
            // Contracting this into an FMA could alter duration rounding later.
            volatile float product = value * scale;
            value = product;
        }
        if (residual) {
            value += *reinterpret_cast<const float*>(residual);
            residual += time_step * p.residual->nb[0];
        }
        if (accumulation) {
            value = *reinterpret_cast<const float*>(accumulation) + value;
            accumulation += time_step * p.accumulation->nb[0];
        }
        if (p.output_scale != 1.0f) value *= p.output_scale;
        if (p.activation == VocoderActivation::LeakyRelu) {
            value = (value > 0.0f ? value : 0.0f) +
                p.negative_slope * (value < 0.0f ? value : 0.0f);
        } else if (p.activation == VocoderActivation::Tanh) {
            value = std::tanh(value);
        }
        values[i] = value;
    }
}

static void conv_epilogue_range(ggml_tensor* dst, const VocoderConvEpilogue& p,
                                int ith, int nth, bool split_time) {
    if (!has_conv_epilogue(p)) return;
    const int64_t first_t = split_time ? dst->ne[0] * ith / nth : 0;
    const int64_t last_t = split_time ? dst->ne[0] * (ith + 1) / nth : dst->ne[0];
    const int64_t first_c = split_time ? 0 : dst->ne[1] * ith / nth;
    const int64_t last_c = split_time ? dst->ne[1] : dst->ne[1] * (ith + 1) / nth;
    for (int64_t b = 0; b < dst->ne[2]; ++b) {
        for (int64_t c = first_c; c < last_c; ++c) {
            for (int64_t t = first_t; t < last_t; t += 256) {
                const int count = static_cast<int>(std::min<int64_t>(256, last_t - t));
                auto* values = reinterpret_cast<float*>(static_cast<char*>(dst->data) +
                    b * dst->nb[2] + c * dst->nb[1] + t * dst->nb[0]);
                conv_epilogue_strip(values, count, t, c, b, p);
#if defined(LOW_MEMORY_DEVICE)
                runtime_cooperate();
#endif
            }
        }
    }
}

static void conv_epilogue_dependencies(ggml_tensor* value,
                                       const VocoderConvEpilogue& p) {
    // Slots 0..2 belong to the convolution, including its original bias.
    static_assert(GGML_MAX_SRC >= 7, "convolution epilogue source capacity");
    value->src[3] = p.bias;
    value->src[4] = p.tensor_scale;
    value->src[5] = p.residual;
    value->src[6] = p.accumulation;
}

static void conv_epilogue_op(ggml_tensor* dst, int ith, int nth, void* userdata) {
    const auto& p = *static_cast<const VocoderConvEpilogue*>(userdata);
    const auto* input = dst->src[0];
    const int64_t strips = (dst->ne[0] + 255) / 256;
    const int64_t jobs = strips * dst->ne[1] * dst->ne[2];
    for (int64_t job = jobs * ith / nth; job < jobs * (ith + 1) / nth; ++job) {
        const int64_t t = job % strips * 256;
        const int64_t c = job / strips % dst->ne[1];
        const int64_t b = job / strips / dst->ne[1];
        const int count = static_cast<int>(std::min<int64_t>(256, dst->ne[0] - t));
        const char* source = static_cast<const char*>(input->data) +
            b * input->nb[2] + c * input->nb[1] + t * input->nb[0];
        auto* values = reinterpret_cast<float*>(static_cast<char*>(dst->data) +
            b * dst->nb[2] + c * dst->nb[1] + t * dst->nb[0]);
        if (input->nb[0] == sizeof(float)) {
            std::memcpy(values, source, count * sizeof(float));
        } else {
            for (int i = 0; i < count; ++i, source += input->nb[0])
                values[i] = *reinterpret_cast<const float*>(source);
        }
        conv_epilogue_strip(values, count, t, c, b, p);
#if defined(LOW_MEMORY_DEVICE)
        runtime_cooperate();
#endif
    }
}

template<class OpData>
static ggml_tensor* conv_epilogue_graph(ggml_context* ctx, ggml_tensor* input,
                                        std::vector<OpData>& ops,
                                        const VocoderConvEpilogue& p) {
    if (!has_conv_epilogue(p)) return input;
    ops.push_back({});
    ops.back().epilogue = p;
    ggml_tensor* args[] = {input};
    auto* result = ggml_custom_4d(ctx, GGML_TYPE_F32,
        input->ne[0], input->ne[1], input->ne[2], input->ne[3], args, 1,
        conv_epilogue_op, GGML_N_TASKS_MAX, &ops.back().epilogue);
    conv_epilogue_dependencies(result, p);
    return result;
}

#if !defined(LOW_MEMORY_DEVICE)
// The CPU matmul accepts its native dot-input type directly. Build the same
// channel-major convolution rows as im2col, preserving every 32-value block
// and padded element, without retaining an intermediate F32 matrix. Scratch
// is one block per worker, independent of the window length and channel count.
template<int Kernel>
static void quantized_conv_columns(ggml_tensor* dst, int ith, int nth,
                                   const VocoderQuantConv1dOpData& p) {
    const ggml_tensor* x = dst->src[0];
    const int kernel = Kernel ? Kernel : p.kernel_size;
    const int64_t frames = (x->ne[0] + 2 * p.padding -
        p.dilation * (kernel - 1) - 1) / p.stride + 1;
    const int64_t flat = x->ne[1] * kernel;
    const int64_t rows = frames * x->ne[2];
    const auto quantize = ggml_get_type_traits_cpu(GGML_TYPE_Q8_0)->from_float;
    const size_t block_bytes = ggml_type_size(GGML_TYPE_Q8_0);
    alignas(32) float block[32];
    for (int64_t row = rows * ith / nth; row < rows * (ith + 1) / nth; ++row) {
        const int64_t batch = row / frames;
        const int64_t origin = (row % frames) * p.stride - p.padding;
        const bool interior = origin >= 0 &&
            origin + (kernel - 1) * p.dilation < x->ne[0];
        const char* source_batch = static_cast<const char*>(x->data) + batch * x->nb[2];
        char* output = static_cast<char*>(dst->data) + row * dst->nb[1];
        for (int64_t base = 0; base < dst->ne[0]; base += 32) {
            int filled = 0;
            int64_t position = base;
            while (filled < 32 && position < flat) {
                const int64_t channel = position / kernel;
                const int tap = static_cast<int>(position % kernel);
                const int take = std::min(32 - filled, kernel - tap);
                const int64_t source_t = origin + tap * p.dilation;
                const char* source_channel = source_batch + channel * x->nb[1];
                if (interior) {
                    const char* source = source_channel + source_t * x->nb[0];
                    if (p.dilation == 1 && x->nb[0] == sizeof(float)) {
                        std::memcpy(block + filled, source, take * sizeof(float));
                    } else {
                        for (int i = 0; i < take; ++i, source += p.dilation * x->nb[0])
                            block[filled + i] = *reinterpret_cast<const float*>(source);
                    }
                } else {
                    for (int i = 0; i < take; ++i) {
                        const int64_t t = source_t + i * p.dilation;
                        block[filled + i] = t >= 0 && t < x->ne[0]
                            ? *reinterpret_cast<const float*>(source_channel + t * x->nb[0])
                            : 0.0f;
                    }
                }
                filled += take;
                position += take;
            }
            std::fill(block + filled, block + 32, 0.0f);
            if (p.input_negative_slope >= 0.0f) {
                for (float& value : block) {
                    value = (value > 0.0f ? value : 0.0f) +
                        p.input_negative_slope * (value < 0.0f ? value : 0.0f);
                }
            }
            quantize(block, output, 32);
            output += block_bytes;
        }
    }
}

static void quantized_conv_columns_op(ggml_tensor* dst, int ith, int nth, void* userdata) {
    const auto& p = *static_cast<const VocoderQuantConv1dOpData*>(userdata);
    // Constant kernels remove division by the kernel size from row packing.
    switch (p.kernel_size) {
        case 1: quantized_conv_columns<1>(dst, ith, nth, p); break;
        case 3: quantized_conv_columns<3>(dst, ith, nth, p); break;
        case 5: quantized_conv_columns<5>(dst, ith, nth, p); break;
        case 7: quantized_conv_columns<7>(dst, ith, nth, p); break;
        case 11: quantized_conv_columns<11>(dst, ith, nth, p); break;
        default: quantized_conv_columns<0>(dst, ith, nth, p); break;
    }
}

static ggml_tensor* quantized_matrix_conv1d(
    ggml_context* ctx, ggml_tensor* weight, ggml_tensor* bias, ggml_tensor* input,
    int kernel, int stride, int padding, int dilation,
    std::vector<VocoderQuantConv1dOpData>& ops, const char* label,
    const VocoderConvEpilogue& epilogue, float input_negative_slope) {
    const int64_t frames = (input->ne[0] + 2 * padding -
        dilation * (kernel - 1) - 1) / stride + 1;
    // Both custom nodes share one record, preserving callers' one-record-per-
    // convolution reservations and the lifetime of their userdata pointers.
    ops.push_back({label, kernel, stride, padding, dilation});
    auto& op = ops.back();
    op.epilogue = epilogue;
    op.epilogue.bias = bias;
    op.input_negative_slope = input_negative_slope;
    ggml_tensor* inputs[] = {input};
    ggml_tensor* columns = ggml_custom_4d(
        ctx, GGML_TYPE_Q8_0, weight->ne[0], frames * input->ne[2], 1, 1,
        inputs, 1, quantized_conv_columns_op, GGML_N_TASKS_MAX, &op);
    ggml_tensor* matrix = ggml_mul_mat(ctx, weight, columns);
    ggml_tensor* shaped = ggml_reshape_3d(ctx, matrix, weight->ne[1], frames, input->ne[2]);
    ggml_tensor* view = ggml_permute(ctx, shaped, 1, 0, 2, 3);
    ggml_tensor* outputs[] = {view};
    // Read the strided matmul view directly in the existing epilogue. This
    // combines the output transpose/copy with bias, residual and activation.
    ggml_tensor* result = ggml_custom_4d(
        ctx, GGML_TYPE_F32, frames, weight->ne[1], input->ne[2], 1,
        outputs, 1, conv_epilogue_op, GGML_N_TASKS_MAX, &op.epilogue);
    conv_epilogue_dependencies(result, op.epilogue);
    return result;
}
#endif

#if defined(LOW_MEMORY_DEVICE)
struct Q4Q8TileDot {
    int32_t elements = 0;
    int32_t blocks = 0;
    int result_stride = 0;
    int weight_rows = 1;
    DotS8ScaledPairBlocks32Fn paired_dot = nullptr;
    bool sparse_input_blocks = false;
    bool elide_zero_input_values = false;
    VocoderInternalByteScratch input_values;
    VocoderInternalByteScratch input_scales;
    VocoderInternalByteScratch weight_values;
    VocoderInternalByteScratch weight_scale_bits;
    VocoderInternalByteScratch weight_scales;
    VocoderInternalByteScratch sums;
    VocoderInternalByteScratch results;
    QuantizeF32ToQ8Blocks32Fn quantize_blocks_32 = nullptr;
#if INFLECT_PROFILE_VOCODER_OPS
    uint64_t input_gather_cycles = 0;
    uint64_t reused_input_blocks = 0;
    uint64_t input_quant_cycles = 0;
    uint64_t input_max_cycles = 0;
    uint64_t input_scale_cycles = 0;
    uint64_t input_convert_cycles = 0;
    uint64_t q4_unpack_cycles = 0;
    uint64_t s8_dot_cycles = 0;
    uint64_t scale_reduce_cycles = 0;
    uint64_t profiled_input_blocks = 0;
    uint64_t profiled_zero_input_blocks = 0;
    uint64_t profiled_input_values = 0;
    uint64_t profiled_zero_input_values = 0;
#endif

    bool init(
        int64_t count,
        int tile_capacity,
        bool sparse_inputs = false,
        bool allow_pair = false
    ) {
        if (count <= 0 || count % kQ4BlockElements != 0 ||
            count > INT32_MAX || tile_capacity <= 0) {
            return false;
        }
        elements = static_cast<int32_t>(count);
        blocks = elements / kQ4BlockElements;
        result_stride = tile_capacity;
        paired_dot = allow_pair && runtime_has_s8_scaled_dot_blocks_32()
            ? runtime_config().dot_s8_scaled_pair_blocks_32 : nullptr;
        weight_rows = paired_dot ? 2 : 1;
        sparse_input_blocks = sparse_inputs;
        elide_zero_input_values =
            sparse_inputs &&
            runtime_has_s8_scaled_dot_blocks_32();
        quantize_blocks_32 =
            runtime_config().quantize_f32_to_q8_blocks_32;
        const size_t input_value_bytes =
            static_cast<size_t>(elements) *
            static_cast<size_t>(tile_capacity);
        const bool allocated =
               input_values.try_resize(input_value_bytes) &&
               input_scales.try_resize(
                   static_cast<size_t>(blocks) *
                   static_cast<size_t>(tile_capacity) *
                   sizeof(Q4Q8Scale)) &&
               weight_values.try_resize(
                   static_cast<size_t>(elements) * weight_rows) &&
               weight_scale_bits.try_resize(
                   static_cast<size_t>(blocks) * weight_rows *
                   sizeof(uint16_t)) &&
               weight_scales.try_resize(
                   static_cast<size_t>(blocks) * weight_rows *
                   sizeof(Q4Q8Scale)) &&
               results.try_resize(
                   static_cast<size_t>(tile_capacity) * weight_rows *
                   sizeof(float)) &&
               (runtime_has_s8_scaled_dot_blocks_32() ||
                sums.try_resize(
                    static_cast<size_t>(blocks) *
                    static_cast<size_t>(tile_capacity) *
                    sizeof(int32_t)));
        return allocated;
    }

    __attribute__((always_inline)) inline void quantize_blocks(
        int tile,
        int32_t first_block,
        const float* values,
        int32_t block_count,
        bool skip_zero_blocks
    ) {
#if INFLECT_PROFILE_VOCODER_OPS
        uint64_t window_zero_values = 0;
        uint64_t window_zero_blocks = 0;
#if INFLECT_PROFILE_VOCODER_DETAIL
        for (int32_t block = 0; block < block_count; ++block) {
            uint64_t block_zero_values = 0;
            for (int index = 0; index < kQ4BlockElements; ++index) {
                block_zero_values += static_cast<uint64_t>(
                    values[block * kQ4BlockElements + index] ==
                    0.0f);
            }
            window_zero_values += block_zero_values;
            window_zero_blocks += static_cast<uint64_t>(
                block_zero_values == kQ4BlockElements);
        }
#endif
        profiled_input_values +=
            static_cast<uint64_t>(
                block_count * kQ4BlockElements);
        profiled_zero_input_values += window_zero_values;
        profiled_input_blocks +=
            static_cast<uint64_t>(block_count);
        profiled_zero_input_blocks += window_zero_blocks;
        const uint32_t started = runtime_now_cycles();
#endif
        auto* quantized =
            static_cast<int8_t*>(input_values.data()) +
            static_cast<size_t>(tile) *
                static_cast<size_t>(elements) +
            static_cast<size_t>(first_block) *
                kQ4BlockElements;
        auto* scales =
            static_cast<Q4Q8Scale*>(input_scales.data()) +
            static_cast<size_t>(tile) *
                static_cast<size_t>(blocks) +
            static_cast<size_t>(first_block);
#if INFLECT_PROFILE_VOCODER_OPS
        uint64_t max_cycles = 0;
        uint64_t scale_cycles = 0;
        uint64_t convert_cycles = 0;
        uint64_t* max_cycles_ptr = INFLECT_PROFILE_VOCODER_DETAIL ? &max_cycles : nullptr;
        uint64_t* scale_cycles_ptr = INFLECT_PROFILE_VOCODER_DETAIL ? &scale_cycles : nullptr;
        uint64_t* convert_cycles_ptr = INFLECT_PROFILE_VOCODER_DETAIL ? &convert_cycles : nullptr;
#else
        uint64_t* max_cycles_ptr = nullptr;
        uint64_t* scale_cycles_ptr = nullptr;
        uint64_t* convert_cycles_ptr = nullptr;
#endif
        if (quantize_blocks_32 != nullptr) {
            quantize_blocks_32(
                values,
                quantized,
                scales,
                static_cast<size_t>(block_count),
                skip_zero_blocks,
                max_cycles_ptr,
                scale_cycles_ptr,
                convert_cycles_ptr);
        } else {
            runtime_quantize_f32_to_q8_blocks_32(
                values,
                quantized,
                scales,
                static_cast<size_t>(block_count),
                skip_zero_blocks,
                max_cycles_ptr,
                scale_cycles_ptr,
                convert_cycles_ptr);
        }
#if INFLECT_PROFILE_VOCODER_OPS
        input_max_cycles += max_cycles;
        input_scale_cycles += scale_cycles;
        input_convert_cycles += convert_cycles;
        input_quant_cycles += static_cast<uint32_t>(
            runtime_now_cycles() - started);
#endif
    }

    __attribute__((always_inline)) inline void store_zero_blocks(
        int tile,
        int32_t first_block,
        int32_t block_count
    ) {
        auto* quantized =
            static_cast<int8_t*>(input_values.data()) +
            static_cast<size_t>(tile) *
                static_cast<size_t>(elements) +
            static_cast<size_t>(first_block) *
                kQ4BlockElements;
        auto* scales =
            static_cast<Q4Q8Scale*>(input_scales.data()) +
            static_cast<size_t>(tile) *
                static_cast<size_t>(blocks) +
            static_cast<size_t>(first_block);
#if INFLECT_PROFILE_VOCODER_OPS
        const uint32_t started = runtime_now_cycles();
        profiled_input_blocks +=
            static_cast<uint64_t>(block_count);
        profiled_zero_input_blocks +=
            static_cast<uint64_t>(block_count);
        profiled_input_values += static_cast<uint64_t>(
            block_count * kQ4BlockElements);
        profiled_zero_input_values += static_cast<uint64_t>(
            block_count * kQ4BlockElements);
#endif
        // The sparse scaled-dot kernel checks the scale before touching Q8
        // values, so a zero block needs only one zero scale store. Keep the
        // byte write for the portable non-sparse fallback.
        if (!elide_zero_input_values) {
            runtime_store_zero_s8_blocks_32(
                quantized,
                static_cast<size_t>(block_count));
        }
        std::fill(
            scales,
            scales + block_count,
            0.0f);
#if INFLECT_PROFILE_VOCODER_OPS
        input_quant_cycles += static_cast<uint32_t>(
            runtime_now_cycles() - started);
#endif
    }

    __attribute__((always_inline)) inline void copy_blocks(
        int destination_tile,
        int32_t destination_first_block,
        int source_tile,
        int32_t source_first_block,
        int32_t block_count
#if INFLECT_PROFILE_VOCODER_OPS
        ,
        uint64_t source_zero_blocks,
        uint64_t source_zero_values
#endif
        , const Q4Q8TileDot* source_dot = nullptr
    ) {
        if (source_dot == nullptr) source_dot = this;
        auto* destination_values =
            static_cast<int8_t*>(input_values.data()) +
            static_cast<size_t>(destination_tile) *
                static_cast<size_t>(elements) +
            static_cast<size_t>(destination_first_block) *
                kQ4BlockElements;
        const auto* source_values =
            static_cast<const int8_t*>(source_dot->input_values.data()) +
            static_cast<size_t>(source_tile) *
                static_cast<size_t>(source_dot->elements) +
            static_cast<size_t>(source_first_block) *
                kQ4BlockElements;
        auto* destination_scales =
            static_cast<Q4Q8Scale*>(input_scales.data()) +
            static_cast<size_t>(destination_tile) *
                static_cast<size_t>(blocks) +
            static_cast<size_t>(destination_first_block);
        const auto* source_scales =
            static_cast<const Q4Q8Scale*>(source_dot->input_scales.data()) +
            static_cast<size_t>(source_tile) *
                static_cast<size_t>(source_dot->blocks) +
            static_cast<size_t>(source_first_block);
        std::memcpy(
            destination_values,
            source_values,
            static_cast<size_t>(block_count) *
                kQ4BlockElements);
        std::memcpy(
            destination_scales,
            source_scales,
            static_cast<size_t>(block_count) *
                sizeof(Q4Q8Scale));
#if INFLECT_PROFILE_VOCODER_OPS
        reused_input_blocks +=
            static_cast<uint64_t>(block_count);
        profiled_input_blocks +=
            static_cast<uint64_t>(block_count);
        profiled_zero_input_blocks += source_zero_blocks;
        profiled_input_values += static_cast<uint64_t>(
            block_count * kQ4BlockElements);
        profiled_zero_input_values += source_zero_values;
#endif
    }

    // A slice retains the original Q4 block boundaries and scales. Upsampling
    // uses this to pack only blocks belonging to the current stride phase.
    void unpack_weight(const void* row, const int8_t* cached_values = nullptr,
                       const float* cached_scales = nullptr, int first_block = 0,
                       int count = -1, int destination_block = 0) {
        if (count < 0) count = blocks;
#if INFLECT_PROFILE_VOCODER_OPS
        const uint32_t started = runtime_now_cycles();
#endif
        auto* values =
            static_cast<int8_t*>(weight_values.data()) + destination_block * 32;
        auto* scales =
            static_cast<Q4Q8Scale*>(
                weight_scales.data()) + destination_block;
        auto* scale_bits =
            static_cast<uint16_t*>(
                weight_scale_bits.data()) + destination_block;
        if (cached_values && cached_scales) {
            std::memcpy(values, cached_values + first_block * 32, static_cast<size_t>(count) * 32);
            std::memcpy(scales, cached_scales + first_block, static_cast<size_t>(count) * sizeof(float));
        } else {
            runtime_unpack_q4_0_blocks_32(
                static_cast<const uint8_t*>(row) + static_cast<size_t>(first_block) * sizeof(PackedQ4Block),
                sizeof(PackedQ4Block),
                values,
                scale_bits,
                static_cast<size_t>(count));
            for (int32_t block = 0; block < count; ++block) {
                scales[block] = cache_weight_scale(scale_bits[block]);
            }
        }
#if INFLECT_PROFILE_VOCODER_OPS
        q4_unpack_cycles += static_cast<uint32_t>(
            runtime_now_cycles() - started);
#endif
    }

    void calculate(int rows, int output_rows = 1) {
        GGML_ASSERT(output_rows >= 1 && output_rows <= weight_rows);
        if (runtime_has_s8_scaled_dot_blocks_32()) {
#if INFLECT_PROFILE_VOCODER_OPS
            const uint32_t started = runtime_now_cycles();
            uint64_t dot_cycles = 0;
            uint64_t reduce_cycles = 0;
            uint64_t* dot_cycles_ptr = INFLECT_PROFILE_VOCODER_DETAIL ? &dot_cycles : nullptr;
            uint64_t* reduce_cycles_ptr = INFLECT_PROFILE_VOCODER_DETAIL ? &reduce_cycles : nullptr;
#else
            uint64_t* dot_cycles_ptr = nullptr;
            uint64_t* reduce_cycles_ptr = nullptr;
#endif
            if (output_rows == 2) {
                paired_dot(
                    static_cast<const int8_t*>(weight_values.data()),
                    static_cast<const float*>(weight_scales.data()),
                    static_cast<const int8_t*>(input_values.data()),
                    static_cast<const float*>(input_scales.data()),
                    static_cast<float*>(results.data()),
                    static_cast<size_t>(blocks), static_cast<size_t>(rows),
                    static_cast<size_t>(result_stride), sparse_input_blocks,
                    dot_cycles_ptr, reduce_cycles_ptr);
            } else runtime_dot_s8_scaled_blocks_32(
                static_cast<const int8_t*>(
                    weight_values.data()),
                static_cast<const Q4Q8Scale*>(
                    weight_scales.data()),
                static_cast<const int8_t*>(
                    input_values.data()),
                static_cast<const Q4Q8Scale*>(
                    input_scales.data()),
                static_cast<float*>(results.data()),
                static_cast<size_t>(blocks),
                static_cast<size_t>(rows),
                sparse_input_blocks,
                dot_cycles_ptr,
                reduce_cycles_ptr);
#if INFLECT_PROFILE_VOCODER_OPS
            s8_dot_cycles += INFLECT_PROFILE_VOCODER_DETAIL ? dot_cycles :
                static_cast<uint32_t>(runtime_now_cycles() - started);
            scale_reduce_cycles += reduce_cycles;
#endif
            return;
        }
#if INFLECT_PROFILE_VOCODER_OPS
        const uint32_t dot_started = runtime_now_cycles();
#endif
        runtime_dot_s8_blocks_32(
            static_cast<const int8_t*>(
                weight_values.data()),
            static_cast<const int8_t*>(
                input_values.data()),
            static_cast<int32_t*>(sums.data()),
            static_cast<size_t>(blocks),
            static_cast<size_t>(rows));
#if INFLECT_PROFILE_VOCODER_OPS
        s8_dot_cycles += static_cast<uint32_t>(
            runtime_now_cycles() - dot_started);
        const uint32_t reduce_started = runtime_now_cycles();
#endif
        auto* output = static_cast<float*>(results.data());
        const auto* products =
            static_cast<const int32_t*>(sums.data());
        const auto* input_scale =
            static_cast<const Q4Q8Scale*>(
                input_scales.data());
        const auto* weight_scale =
            static_cast<const Q4Q8Scale*>(
                weight_scales.data());
        for (int row = 0; row < rows; ++row) {
            float result = 0.0f;
            for (int32_t block = 0; block < blocks; ++block) {
                const size_t index =
                    static_cast<size_t>(row) *
                        static_cast<size_t>(blocks) +
                    static_cast<size_t>(block);
                result +=
                    static_cast<float>(products[index]) *
                    read_cached_scale(weight_scale[block]) *
                    read_cached_scale(input_scale[index]);
            }
            output[row] = result;
        }
#if INFLECT_PROFILE_VOCODER_OPS
        scale_reduce_cycles += static_cast<uint32_t>(
            runtime_now_cycles() - reduce_started);
#endif
    }

    // Finish while the dot results still reside in internal scratch. Avoid
    // writing them to PSRAM and then revisiting the whole output tensor.
    void finish_results(int rows, int64_t time, int64_t channel, int64_t batch,
                        const VocoderConvEpilogue& epilogue,
                        const float* bias = nullptr, int time_step = 1,
                        int output_row = 0) {
        auto* values = static_cast<float*>(results.data()) + output_row * result_stride;
        if (bias) {
            const float offset = *bias;
            for (int row = 0; row < rows; ++row) values[row] += offset;
        }
        conv_epilogue_strip(values, rows, time, channel, batch, epilogue, time_step);
    }

    // Resolve tensor offsets once per tile, not with 64-bit arithmetic for
    // every sample on the 32-bit MCU. Bias addition retains its original order.
    void write_results(char* destination, size_t stride, int rows,
                       const float* bias = nullptr, int output_row = 0) const {
        const auto* values = static_cast<const float*>(results.data()) + output_row * result_stride;
        if (stride == sizeof(float)) {
            if (bias == nullptr) {
                std::memcpy(destination, values, rows * sizeof(float));
            } else {
                auto* output = reinterpret_cast<float*>(destination);
                const float offset = *bias;
                for (int row = 0; row < rows; ++row) output[row] = values[row] + offset;
            }
        } else if (bias == nullptr) {
            for (int row = 0; row < rows; ++row, destination += stride)
                *reinterpret_cast<float*>(destination) = values[row];
        } else {
            const float offset = *bias;
            for (int row = 0; row < rows; ++row, destination += stride)
                *reinterpret_cast<float*>(destination) = values[row] + offset;
        }
    }
};

struct Q8HotBlockWriter {
    Q4Q8TileDot* dot = nullptr;
    int tile = 0;
    float* values = nullptr;
    bool skip_zero_blocks = false;
    float input_negative_slope = -1.0f;
    int32_t next_block = 0;
    int32_t fill = 0;

    Q8HotBlockWriter() = default;

    Q8HotBlockWriter(
        Q4Q8TileDot& destination,
        int destination_tile,
        float* hot_values,
        bool skip_zero,
        float negative_slope = -1.0f
    ) {
        reset(
            destination,
            destination_tile,
            hot_values,
            skip_zero,
            negative_slope);
    }

    __attribute__((always_inline)) inline void reset(
        Q4Q8TileDot& destination,
        int destination_tile,
        float* hot_values,
        bool skip_zero,
        float negative_slope = -1.0f
    ) {
        dot = &destination;
        tile = destination_tile;
        values = hot_values;
        skip_zero_blocks = skip_zero;
        input_negative_slope = negative_slope;
        next_block = 0;
        fill = 0;
    }

    __attribute__((always_inline)) inline void flush() {
        conv_input_strip(values, kQ4BlockElements, input_negative_slope);
        dot->quantize_blocks(
            tile,
            next_block,
            values,
            1,
            skip_zero_blocks);
        ++next_block;
        fill = 0;
    }

    __attribute__((always_inline)) inline void append_zeros(
        int32_t count
    ) {
        if (fill != 0) {
            const int32_t take = std::min<int32_t>(
                static_cast<int32_t>(kQ4BlockElements) - fill,
                count);
            std::fill(
                values + fill,
                values + fill + take,
                0.0f);
            fill += take;
            count -= take;
            if (fill == kQ4BlockElements) {
                flush();
            }
        }
        if (count >= kQ4BlockElements) {
            const int32_t complete_blocks =
                count / kQ4BlockElements;
            dot->store_zero_blocks(
                tile, next_block, complete_blocks);
            next_block += complete_blocks;
            count -= complete_blocks * kQ4BlockElements;
        }
        if (count > 0) {
            std::fill(
                values,
                values + count,
                0.0f);
            fill = count;
        }
    }

    __attribute__((always_inline)) inline void append_strided(
        const char* source,
        size_t stride,
        int32_t count
    ) {
        while (count > 0) {
            const int32_t take = std::min<int32_t>(
                static_cast<int32_t>(kQ4BlockElements) - fill,
                count);
            int32_t index = 0;
            for (; index + 4 <= take; index += 4) {
                values[fill + index] =
                    *reinterpret_cast<const float*>(
                        source +
                        static_cast<size_t>(index) * stride);
                values[fill + index + 1] =
                    *reinterpret_cast<const float*>(
                        source +
                        static_cast<size_t>(index + 1) * stride);
                values[fill + index + 2] =
                    *reinterpret_cast<const float*>(
                        source +
                        static_cast<size_t>(index + 2) * stride);
                values[fill + index + 3] =
                    *reinterpret_cast<const float*>(
                        source +
                        static_cast<size_t>(index + 3) * stride);
            }
            for (; index < take; ++index) {
                values[fill + index] =
                    *reinterpret_cast<const float*>(
                        source +
                        static_cast<size_t>(index) *
                            stride);
            }
            source += static_cast<size_t>(take) * stride;
            fill += take;
            count -= take;
            if (fill == kQ4BlockElements) {
                flush();
            }
        }
    }

    __attribute__((always_inline)) inline void append_contiguous(
        const float* source,
        int32_t count
    ) {
        while (count > 0) {
            const int32_t take = std::min<int32_t>(
                static_cast<int32_t>(kQ4BlockElements) - fill,
                count);
            int32_t index = 0;
            for (; index + 4 <= take; index += 4) {
                values[fill + index] = source[index];
                values[fill + index + 1] = source[index + 1];
                values[fill + index + 2] = source[index + 2];
                values[fill + index + 3] = source[index + 3];
            }
            for (; index < take; ++index) {
                values[fill + index] = source[index];
            }
            source += take;
            fill += take;
            count -= take;
            if (fill == kQ4BlockElements) {
                flush();
            }
        }
    }

    __attribute__((always_inline)) inline int32_t block_position()
        const {
        return fill == 0 ? next_block : -1;
    }

    __attribute__((always_inline)) inline bool append_cached_blocks(
        int source_tile,
        int32_t source_first_block,
        int32_t block_count
#if INFLECT_PROFILE_VOCODER_OPS
        ,
        uint64_t source_zero_blocks,
        uint64_t source_zero_values
#endif
    ) {
        if (fill != 0 || block_count < 0) {
            return false;
        }
        dot->copy_blocks(
            tile,
            next_block,
            source_tile,
            source_first_block,
            block_count
#if INFLECT_PROFILE_VOCODER_OPS
            ,
            source_zero_blocks,
            source_zero_values
#endif
        );
        next_block += block_count;
        return true;
    }

    __attribute__((always_inline)) inline bool complete() const {
        return dot != nullptr &&
               fill == 0 &&
               next_block == dot->blocks;
    }
};

struct QuantizedSourceRef {
#if INFLECT_PROFILE_VOCODER_OPS
    uint64_t zero_blocks = 0;
    uint64_t zero_values = 0;
#endif
    int32_t first_block = 0;
    int16_t tile = -1;
    uint16_t reserved = 0;
};

// Stage a bounded channel panel, then quantize whole rows of existing Q8
// blocks. Thirty-two channels keep every panel boundary block-aligned even
// for odd kernels; no activation scale or flattening order is changed.
struct ConvInputPanel {
    static constexpr int kChannels = 32;
    // Quantization already consumes one row at a time. Four staging rows keep
    // channel locality without retaining sixteen float windows per worker.
    static constexpr int kRows = 4;
    VocoderInternalByteScratch source;
    VocoderInternalByteScratch windows;
    bool enabled = false;

    static bool supports(int kernel, int64_t span) {
        return span > 0 && span <= 128 &&
            (kernel == 3 || kernel == 5 || kernel == 7 || kernel == 11);
    }

    bool init(int channels, int kernel, int64_t span) {
        if (channels <= 0 || !supports(kernel, span)) return false;
        const int panel_channels = std::min(channels, kChannels);
        const int row_elements = (panel_channels * kernel + 31) / 32 * 32;
        enabled = source.try_resize(panel_channels * static_cast<size_t>(span) * sizeof(float),
                                    ScratchMemoryKind::InternalRequired) &&
            windows.try_resize(kRows * row_elements * sizeof(float),
                               ScratchMemoryKind::InternalRequired);
        // An optional speed cache must not spill into PSRAM or retain SRAM
        // after a partial allocation failure. The original writer still works.
        if (!enabled) { source.clear(); windows.clear(); }
        return enabled;
    }

    template<int Kernel>
    void pack(Q4Q8TileDot& dot, const ggml_tensor* x,
              const VocoderQuantConv1dOpData& p, int64_t batch,
              int64_t tile_start, int tile_count) {
        const int span = (tile_count - 1) * p.stride + (Kernel - 1) * p.dilation + 1;
        const int64_t first = tile_start * p.stride - p.padding;
        const int begin = static_cast<int>(std::clamp<int64_t>(-first, 0, span));
        const int end = static_cast<int>(std::clamp<int64_t>(x->ne[0] - first, begin, span));
        auto* staged = static_cast<float*>(source.data());
        auto* rows = static_cast<float*>(windows.data());
        for (int channel = 0; channel < x->ne[1]; channel += kChannels) {
            const int channels = std::min<int64_t>(kChannels, x->ne[1] - channel);
            const int elements = (channels * Kernel + 31) / 32 * 32;
            for (int c = 0; c < channels; ++c) {
                float* target = staged + c * span;
                std::fill(target, target + begin, 0.0f);
                std::fill(target + end, target + span, 0.0f);
                if (end == begin) continue;
                const char* input = static_cast<const char*>(x->data) +
                    batch * x->nb[2] + (channel + c) * x->nb[1] + (first + begin) * x->nb[0];
                if (x->nb[0] == sizeof(float)) {
                    std::memcpy(target + begin, input, (end - begin) * sizeof(float));
                } else {
                    for (int t = begin; t < end; ++t, input += x->nb[0])
                        target[t] = *reinterpret_cast<const float*>(input);
                }
                // Activate the union of source positions once per channel,
                // before building overlapping windows and quantizing blocks.
                conv_input_strip(target + begin, end - begin, p.input_negative_slope);
            }
            // Packing overwrites only real elements; quantization is read-only.
            // Clear the fixed tail once, instead of for every temporal window.
            for (int row = 0; row < kRows; ++row)
                std::fill(rows + row * elements + channels * Kernel,
                          rows + (row + 1) * elements, 0.0f);
            for (int start = 0; start < tile_count; start += kRows) {
                const int count = std::min(kRows, tile_count - start);
                for (int c = 0; c < channels; ++c) {
                    const float* input = staged + c * span + start * p.stride;
                    float* output = rows + c * Kernel;
                    for (int row = 0; row < count; ++row) {
                        for (int k = 0; k < Kernel; ++k)
                            output[k] = input[k * p.dilation];
                        input += p.stride;
                        output += elements;
                    }
                }
                for (int row = 0; row < count; ++row) {
                    float* values = rows + row * elements;
                    dot.quantize_blocks(start + row, channel * Kernel / 32,
                                        values, elements / 32, false);
                }
            }
        }
    }

    void pack(Q4Q8TileDot& dot, const ggml_tensor* x,
              const VocoderQuantConv1dOpData& p, int64_t batch,
              int64_t tile_start, int tile_count) {
        switch (p.kernel_size) {
            case 3: pack<3>(dot, x, p, batch, tile_start, tile_count); break;
            case 5: pack<5>(dot, x, p, batch, tile_start, tile_count); break;
            case 7: pack<7>(dot, x, p, batch, tile_start, tile_count); break;
            case 11: pack<11>(dot, x, p, batch, tile_start, tile_count); break;
        }
    }
};

struct PackedQuantDot {
    const ggml_type_traits_cpu* weight_traits = nullptr;
    const ggml_type_traits_cpu* input_traits = nullptr;
    int64_t elements = 0;
    size_t input_bytes = 0;
};

static bool prepare_packed_quant_dot(
    const ggml_tensor* weight,
    int64_t required_elements,
    PackedQuantDot& packed
) {
    if (weight == nullptr || required_elements <= 0 ||
        weight->ne[0] < required_elements) {
        return false;
    }
    packed.weight_traits =
        ggml_get_type_traits_cpu(weight->type);
    if (packed.weight_traits == nullptr ||
        packed.weight_traits->vec_dot == nullptr ||
        packed.weight_traits->vec_dot_type != GGML_TYPE_Q8_0) {
        return false;
    }
    packed.input_traits = ggml_get_type_traits_cpu(
        packed.weight_traits->vec_dot_type);
    if (packed.input_traits == nullptr ||
        packed.input_traits->from_float == nullptr) {
        return false;
    }
    const int64_t block_size = ggml_blck_size(
        packed.weight_traits->vec_dot_type);
    if (block_size <= 0 || weight->ne[0] % block_size != 0) {
        return false;
    }
    packed.elements = weight->ne[0];
    packed.input_bytes = ggml_row_size(
        packed.weight_traits->vec_dot_type,
        packed.elements);
    return packed.input_bytes > 0;
}

static bool quant_conv1d_packed_op(
    ggml_tensor* dst,
    int ith,
    int nth,
    const VocoderQuantConv1dOpData* p,
    const ggml_tensor* x,
    const ggml_tensor* weight,
    const ggml_tensor* bias
) {
    const int64_t T = dst->ne[0];
    const int64_t out_ch = dst->ne[1];
    const int64_t batch = dst->ne[2];
    const int64_t in_ch = x->ne[1];
    const int64_t flat =
        static_cast<int64_t>(p->kernel_size) * in_ch;
    PackedQuantDot packed;
    if (!prepare_packed_quant_dot(weight, flat, packed)) {
        return false;
    }

    VocoderInternalFloatScratch input_window;
    VocoderInternalFloatScratch bias_values;
    VocoderInternalByteScratch hot_input_block;
    VocoderInternalByteScratch channel_span_scratch;
    ConvInputPanel input_panel;
    VocoderInternalByteScratch quantized_windows;
    VocoderInternalByteScratch weight_row;
    std::unique_ptr<Q4Q8TileDot> q4_dot;
    std::unique_ptr<Q8HotBlockWriter[]> tile_writers;
    const bool use_q4_dot =
        weight->type == GGML_TYPE_Q4_0 &&
        runtime_has_s8_dot_blocks_32();
    const int64_t time_start = (T * ith) / nth;
    const int64_t time_end = (T * (ith + 1)) / nth;
    if (time_start == time_end) return true;
    // A short worker slice never uses the rest of a configured tile. In the
    // 34-frame pre-convolution this halves the largest internal allocation.
    int time_tile = static_cast<int>(std::min<int64_t>(
        runtime_packed_quant_time_tile(), time_end - time_start));
    const int weight_rows = use_q4_dot && runtime_has_s8_scaled_dot_blocks_32() &&
        runtime_config().dot_s8_scaled_pair_blocks_32 ? 2 : 1;
    if (use_q4_dot) {
        const size_t budget = runtime_config().packed_conv1d_scratch_budget;
        const bool scaled_dot = runtime_has_s8_scaled_dot_blocks_32();
        auto scratch_bytes = [&](int rows) -> uint64_t {
            const uint64_t elements = static_cast<uint64_t>(packed.elements);
            const uint64_t blocks = elements / 32;
            const int64_t span = static_cast<int64_t>(rows - 1) * p->stride +
                static_cast<int64_t>(p->kernel_size - 1) * p->dilation + 1;
            // Include dot inputs/results, decoded weight row, bias cache,
            // object storage and alignment slack. Panel allocation may fail,
            // so allow for the larger of the panel and writer alternatives.
            uint64_t bytes = sizeof(Q4Q8TileDot) + 512 +
                rows * (elements + blocks * sizeof(float) + weight_rows * sizeof(float)) +
                weight_rows * (elements + blocks * (sizeof(uint16_t) + sizeof(float)));
            if (!scaled_dot) bytes += rows * blocks * sizeof(int32_t);
            if (bias) bytes += static_cast<uint64_t>(out_ch) * sizeof(float);
            const uint64_t writer_bytes = rows * (32 * sizeof(float) + sizeof(Q8HotBlockWriter)) +
                static_cast<uint64_t>(span) * sizeof(float);
            uint64_t panel_bytes = 0;
            if (packed.elements == (flat + 31) / 32 * 32 &&
                span < static_cast<int64_t>(rows) * p->kernel_size &&
                ConvInputPanel::supports(p->kernel_size, span)) {
                const uint64_t channels = std::min<int64_t>(in_ch, ConvInputPanel::kChannels);
                const uint64_t panel_elements = (channels * p->kernel_size + 31) / 32 * 32;
                panel_bytes = (channels * span + ConvInputPanel::kRows * panel_elements) * sizeof(float);
            }
            return bytes + std::max(writer_bytes, panel_bytes);
        };
        while (budget && time_tile > 1 && scratch_bytes(time_tile) > budget)
            time_tile = (time_tile + 1) / 2;
        if (budget && scratch_bytes(time_tile) > budget) return false;
    }
    const size_t weight_row_bytes =
        ggml_row_size(weight->type, packed.elements);
    if (use_q4_dot) {
        q4_dot.reset(new (std::nothrow) Q4Q8TileDot());
    } else {
        input_window.resize(static_cast<size_t>(packed.elements));
    }
    const int64_t maximum_channel_span =
        static_cast<int64_t>(time_tile - 1) * p->stride +
        static_cast<int64_t>(p->kernel_size - 1) *
            p->dilation +
        1;
    if (use_q4_dot
            ? (q4_dot == nullptr ||
               !q4_dot->init(
                   packed.elements, time_tile, false, weight_rows == 2))
            : (!quantized_windows.try_resize(
                   packed.input_bytes *
                       static_cast<size_t>(time_tile)) ||
               !weight_row.try_resize(
                   weight_row_bytes))) {
        return false;
    }

    if (use_q4_dot && packed.elements == (flat + 31) / 32 * 32 &&
        maximum_channel_span < static_cast<int64_t>(time_tile) * p->kernel_size)
        input_panel.init(static_cast<int>(in_ch), p->kernel_size, maximum_channel_span);

    // Panel and writer packing are mutually exclusive for this operation.
    // Allocate the fallback only after the optional internal panel failed.
    if (use_q4_dot && !input_panel.enabled) {
        tile_writers.reset(new (std::nothrow) Q8HotBlockWriter[time_tile]);
        if (!tile_writers ||
            !hot_input_block.try_resize(static_cast<size_t>(time_tile) * 32 * sizeof(float)) ||
            !channel_span_scratch.try_resize(static_cast<size_t>(maximum_channel_span) * sizeof(float)))
            return false;
    }

    // The Q4 path spends substantially more time gathering and quantizing
    // input windows than it does in the packed dot product. Every packed
    // format splits time: gathering and quantization happen once globally,
    // including when no platform-specific integer-dot callback is installed.
    const int64_t out_start = 0;
    const int64_t out_end = out_ch;
    if (bias != nullptr) {
        bias_values.resize(
            static_cast<size_t>(out_end - out_start));
        for (int64_t o = out_start; o < out_end; ++o) {
            bias_values.data()[o - out_start] =
                tensor_get_f32(bias, o, 0, 0);
        }
    }

    const char* x_data = static_cast<const char*>(x->data);
    char* dst_data = static_cast<char*>(dst->data);
    float* window = use_q4_dot
        ? static_cast<float*>(hot_input_block.data())
        : input_window.data();
#if INFLECT_PROFILE_VOCODER_OPS
    uint64_t output_write_cycles = 0;
    uint64_t epilogue_cycles = 0, store_cycles = 0;
    const bool profile_sano = p->profile_label && std::strncmp(p->profile_label, "sano.", 5) == 0;
#endif
    for (int64_t b = 0; b < batch; ++b) {
        for (int64_t tile_start = time_start;
             tile_start < time_end;
             tile_start += time_tile) {
            const int tile_count = static_cast<int>(
                std::min<int64_t>(
                    time_tile, time_end - tile_start));
            if (use_q4_dot) {
#if INFLECT_PROFILE_VOCODER_OPS
                const uint64_t quant_cycles_before =
                    q4_dot->input_quant_cycles;
                const uint32_t gather_started =
                    runtime_now_cycles();
#endif
                // Neighboring Conv1D windows overlap heavily. Stage each
                // channel's full temporal span once, then assemble every
                // window in the tile from internal memory. This changes the
                // expensive source reads from tile_count * kernel_size to
                // only the union of their source positions.
                const int64_t first_source_t =
                    tile_start * p->stride - p->padding;
                const int64_t channel_span_count =
                    static_cast<int64_t>(tile_count - 1) *
                        p->stride +
                    static_cast<int64_t>(p->kernel_size - 1) *
                        p->dilation +
                    1;
                const bool stage_channel_span =
                    channel_span_count <
                    static_cast<int64_t>(tile_count) *
                        p->kernel_size;
                if (input_panel.enabled) {
                    input_panel.pack(*q4_dot, x, *p, b, tile_start, tile_count);
                } else if (stage_channel_span) {
                    for (int tile = 0;
                         tile < tile_count;
                         ++tile) {
                        tile_writers[tile].reset(
                            *q4_dot,
                            tile,
                            window +
                                static_cast<size_t>(tile) *
                                    kQ4BlockElements,
                            false);
                    }
                    auto* channel_span =
                        static_cast<float*>(
                            channel_span_scratch.data());
                    const int64_t valid_span_begin =
                        std::min<int64_t>(
                            channel_span_count,
                            std::max<int64_t>(
                                0, -first_source_t));
                    const int64_t valid_span_end =
                        std::max(
                            valid_span_begin,
                            std::min<int64_t>(
                                channel_span_count,
                                x->ne[0] - first_source_t));
                    std::fill(
                        channel_span,
                        channel_span + valid_span_begin,
                        0.0f);
                    std::fill(
                        channel_span + valid_span_end,
                        channel_span + channel_span_count,
                        0.0f);
                    const int64_t valid_count =
                        valid_span_end - valid_span_begin;
                    const char* channel_source =
                        valid_count > 0
                            ? x_data +
                                  (first_source_t +
                                   valid_span_begin) *
                                      x->nb[0] +
                                  b * x->nb[2]
                            : nullptr;
                    for (int32_t channel = 0;
                         channel < in_ch;
                         ++channel) {
                        if (valid_count > 0) {
                            if (x->nb[0] == sizeof(float)) {
                                std::memcpy(
                                    channel_span +
                                        valid_span_begin,
                                    channel_source,
                                    static_cast<size_t>(
                                        valid_count) *
                                        sizeof(float));
                            } else {
                                for (int64_t index = 0;
                                     index < valid_count;
                                     ++index) {
                                    channel_span[
                                        valid_span_begin +
                                        index] =
                                        *reinterpret_cast<
                                            const float*>(
                                                channel_source +
                                                static_cast<size_t>(
                                                    index) *
                                                    x->nb[0]);
                                }
                            }
                            conv_input_strip(channel_span + valid_span_begin,
                                static_cast<int>(valid_count), p->input_negative_slope);
                            channel_source += x->nb[1];
                        }
                        for (int tile = 0;
                             tile < tile_count;
                             ++tile) {
                            const float* tile_source =
                                channel_span +
                                static_cast<int64_t>(tile) *
                                    p->stride;
                            if (p->dilation == 1) {
                                tile_writers[tile].
                                    append_contiguous(
                                        tile_source,
                                        p->kernel_size);
                            } else {
                                tile_writers[tile].
                                    append_strided(
                                        reinterpret_cast<
                                            const char*>(
                                                tile_source),
                                        static_cast<size_t>(
                                            p->dilation) *
                                            sizeof(float),
                                        p->kernel_size);
                            }
                        }
                    }
                    for (int tile = 0;
                         tile < tile_count;
                         ++tile) {
                        tile_writers[tile].append_zeros(
                            static_cast<int32_t>(
                                packed.elements - flat));
                        if (!tile_writers[tile].complete()) {
                            return false;
                        }
                    }
                } else {
                    for (int tile = 0;
                         tile < tile_count;
                         ++tile) {
                        const int64_t tile_first_source_t =
                            (tile_start + tile) * p->stride -
                            p->padding;
                        const int valid_begin =
                            tile_first_source_t >= 0
                                ? 0
                                : static_cast<int>(
                                      (-tile_first_source_t +
                                       p->dilation - 1) /
                                      p->dilation);
                        const int valid_end =
                            tile_first_source_t >= x->ne[0]
                                ? 0
                                : static_cast<int>(
                                      (x->ne[0] - 1 -
                                       tile_first_source_t) /
                                          p->dilation +
                                      1);
                        const int begin = std::max(
                            0,
                            std::min(
                                p->kernel_size,
                                valid_begin));
                        const int end = std::max(
                            begin,
                            std::min(
                                p->kernel_size,
                                valid_end));
                        Q8HotBlockWriter writer{
                            *q4_dot, tile, window, false, p->input_negative_slope};
                        const int64_t source_t =
                            tile_first_source_t +
                            static_cast<int64_t>(begin) *
                                p->dilation;
                        const char* channel_source =
                            end > begin
                                ? x_data +
                                      source_t * x->nb[0] +
                                      b * x->nb[2]
                                : nullptr;
                        for (int32_t channel = 0;
                             channel < in_ch;
                             ++channel) {
                            writer.append_zeros(begin);
                            if (end > begin) {
                                if (p->dilation == 1 &&
                                    x->nb[0] ==
                                        sizeof(float)) {
                                    writer.append_contiguous(
                                        reinterpret_cast<
                                            const float*>(
                                                channel_source),
                                        end - begin);
                                } else {
                                    writer.append_strided(
                                        channel_source,
                                        static_cast<size_t>(
                                            p->dilation) *
                                            x->nb[0],
                                        end - begin);
                                }
                                channel_source += x->nb[1];
                            }
                            writer.append_zeros(
                                p->kernel_size - end);
                        }
                        writer.append_zeros(
                            static_cast<int32_t>(
                                packed.elements - flat));
                        if (!writer.complete()) {
                            return false;
                        }
                    }
                }
#if INFLECT_PROFILE_VOCODER_OPS
                const uint32_t gather_finished =
                    runtime_now_cycles();
                const uint64_t quant_cycles =
                    q4_dot->input_quant_cycles -
                    quant_cycles_before;
                const uint64_t window_cycles =
                    static_cast<uint32_t>(
                        gather_finished - gather_started);
                q4_dot->input_gather_cycles +=
                    window_cycles > quant_cycles
                        ? window_cycles - quant_cycles
                        : 0;
#endif
            } else {
                for (int tile = 0; tile < tile_count; ++tile) {
                    const int64_t t = tile_start + tile;
                    for (int64_t c = 0; c < in_ch; ++c) {
                        float* dst_c =
                            window + c * p->kernel_size;
                        for (int64_t k = 0;
                             k < p->kernel_size;
                             ++k) {
                            const int64_t src_t =
                                t * p->stride +
                                k * p->dilation -
                                p->padding;
                            if (src_t < 0 ||
                                src_t >= x->ne[0]) {
                                dst_c[k] = 0.0f;
                            } else {
                                const char* src =
                                    x_data +
                                    src_t * x->nb[0] +
                                    c * x->nb[1] +
                                    b * x->nb[2];
                                dst_c[k] = conv_input_value(
                                    *reinterpret_cast<const float*>(src),
                                    p->input_negative_slope);
                            }
                        }
                    }
                    std::fill(
                        window + flat,
                        window + packed.elements,
                        0.0f);
                    void* quantized =
                        static_cast<char*>(
                            quantized_windows.data()) +
                        static_cast<size_t>(tile) *
                            packed.input_bytes;
                    packed.input_traits->from_float(
                        window,
                        quantized,
                        packed.elements);
                }
            }

            for (int64_t o = out_start; o < out_end;
                 o += use_q4_dot ? q4_dot->weight_rows : 1) {
                const int output_rows = use_q4_dot
                    ? static_cast<int>(std::min<int64_t>(q4_dot->weight_rows, out_end - o)) : 1;
                const char* source_weight =
                    static_cast<const char*>(weight->data) +
                    o * weight->nb[1];
                if (use_q4_dot) {
                    q4_dot->unpack_weight(source_weight,
                        p->cached_values ? p->cached_values + o * packed.elements : nullptr,
                        p->cached_scales ? p->cached_scales + o * (packed.elements / 32) : nullptr);
                    if (output_rows == 2) {
                        q4_dot->unpack_weight(source_weight + weight->nb[1],
                            p->cached_values ? p->cached_values + (o + 1) * packed.elements : nullptr,
                            p->cached_scales ? p->cached_scales + (o + 1) * (packed.elements / 32) : nullptr,
                            0, q4_dot->blocks, q4_dot->blocks);
                    }
                    q4_dot->calculate(tile_count, output_rows);
                } else {
                    std::memcpy(
                        weight_row.data(),
                        source_weight,
                        weight_row_bytes);
                }
#if INFLECT_PROFILE_VOCODER_OPS
                const uint32_t write_started = use_q4_dot ? runtime_now_cycles() : 0;
#endif
                if (use_q4_dot) {
                    for (int column = 0; column < output_rows; ++column) {
#if INFLECT_PROFILE_VOCODER_OPS
                        const uint32_t finish_started = profile_sano ? runtime_now_cycles() : 0;
#endif
                        q4_dot->finish_results(tile_count, tile_start, o + column, b, p->epilogue,
                            bias != nullptr ? bias_values.data() + o + column - out_start : nullptr,
                            1, column);
#if INFLECT_PROFILE_VOCODER_OPS
                        const uint32_t store_started = profile_sano ? runtime_now_cycles() : 0;
                        if (profile_sano) epilogue_cycles += static_cast<uint32_t>(store_started - finish_started);
#endif
                        q4_dot->write_results(
                            dst_data + tile_start * dst->nb[0] + (o + column) * dst->nb[1] + b * dst->nb[2],
                            dst->nb[0], tile_count, nullptr, column);
#if INFLECT_PROFILE_VOCODER_OPS
                        if (profile_sano) store_cycles += static_cast<uint32_t>(runtime_now_cycles() - store_started);
#endif
                    }
                } else for (int tile = 0;
                     tile < tile_count;
                     ++tile) {
                    const int64_t t = tile_start + tile;
                    float value;
                    {
                        const void* quantized =
                            static_cast<const char*>(
                                quantized_windows.data()) +
                            static_cast<size_t>(tile) *
                                packed.input_bytes;
                        value = 0.0f;
                        packed.weight_traits->vec_dot(
                            static_cast<int>(
                                packed.elements),
                            &value,
                            0,
                            weight_row.data(),
                            0,
                            quantized,
                            0,
                            1);
                    }
                    if (bias != nullptr) {
                        value +=
                            bias_values.data()[
                                o - out_start];
                    }
                    float* output = reinterpret_cast<float*>(
                        dst_data +
                        t * dst->nb[0] +
                        o * dst->nb[1] +
                        b * dst->nb[2]);
                    *output = value;
                }
#if INFLECT_PROFILE_VOCODER_OPS
                if (use_q4_dot) output_write_cycles +=
                    static_cast<uint32_t>(runtime_now_cycles() - write_started);
#endif
            }
            runtime_cooperate();
        }
    }
#if INFLECT_PROFILE_VOCODER_OPS
    if (use_q4_dot) {
        if (profile_sano) {
            SanoPackedShape shape;
            shape.label = p->profile_label;
            shape.kernel = p->kernel_size;
            shape.dilation = p->dilation;
            shape.in_channels = static_cast<int>(in_ch);
            shape.out_channels = static_cast<int>(out_ch);
            shape.tile = time_tile;
            shape.panel = input_panel.enabled;
            shape.cached_weight = p->cached_values != nullptr;
            shape.calls = 1;
            shape.gather = q4_dot->input_gather_cycles;
            shape.quant = q4_dot->input_quant_cycles;
            shape.unpack = q4_dot->q4_unpack_cycles;
            shape.dot = q4_dot->s8_dot_cycles + q4_dot->scale_reduce_cycles;
            shape.epilogue = epilogue_cycles;
            shape.store = store_cycles;
            sano_profile_add_shape(shape);
        }
        vocode_profile_add_packed(
            q4_dot->input_gather_cycles,
            q4_dot->reused_input_blocks,
            q4_dot->input_quant_cycles,
            q4_dot->input_max_cycles,
            q4_dot->input_scale_cycles,
            q4_dot->input_convert_cycles,
            q4_dot->q4_unpack_cycles,
            q4_dot->s8_dot_cycles,
            q4_dot->scale_reduce_cycles,
            output_write_cycles);
        vocode_profile_add_input_sparsity(
            p->profile_label,
            q4_dot->profiled_input_blocks,
            q4_dot->profiled_zero_input_blocks,
            q4_dot->profiled_input_values,
            q4_dot->profiled_zero_input_values);
    }
#endif
    return true;
}
#endif

static bool quant_conv1d_resblock_im2col_op(
    ggml_tensor* dst,
    int ith,
    int nth,
    const VocoderQuantConv1dOpData* p,
    const ggml_tensor* x,
    const ggml_tensor* weight,
    const ggml_tensor* bias,
    const ggml_type_traits* traits
) {
    const int64_t T = dst->ne[0];
    const int64_t out_ch = dst->ne[1];
    const int64_t batch = dst->ne[2];
    const int64_t in_ch = x->ne[1];
    const int64_t flat = (int64_t)p->kernel_size * in_ch;
#if defined(LOW_MEMORY_DEVICE)
    const int64_t out_start = (out_ch * ith) / nth;
    const int64_t out_end = (out_ch * (ith + 1)) / nth;
#else
    const int64_t out_start = 0;
    const int64_t out_end = out_ch;
#endif

    VocoderFloatScratch weight_rows;
    VocoderInternalFloatScratch input_window;
    VocoderFloatScratch bias_values;
    const size_t weight_count =
        static_cast<size_t>(weight->ne[0]) *
        static_cast<size_t>(out_end - out_start);
#if defined(LOW_MEMORY_DEVICE)
    if (!weight_rows.try_resize(weight_count)) {
        return false;
    }
#else
    weight_rows.resize(weight_count);
#endif
    input_window.resize((size_t)flat);
    if (bias != nullptr) {
        bias_values.resize((size_t)(out_end - out_start));
    }

    float* weights_f = weight_rows.data();
    for (int64_t o = out_start; o < out_end; o++) {
        const int64_t local_o = o - out_start;
        const char* row_ptr = static_cast<const char*>(weight->data) + o * weight->nb[1];
        traits->to_float(
            row_ptr,
            weights_f + local_o * weight->ne[0],
            weight->ne[0]);
        if (bias != nullptr) {
            bias_values.data()[local_o] =
                tensor_get_f32(bias, o, 0, 0);
        }
    }

    const char* x_data = static_cast<const char*>(x->data);
    char* dst_data = static_cast<char*>(dst->data);
#if defined(LOW_MEMORY_DEVICE)
    const int64_t t_start = 0;
    const int64_t t_end = T;
#else
    const int64_t t_start = (T * ith) / nth;
    const int64_t t_end = (T * (ith + 1)) / nth;
#endif

    for (int64_t b = 0; b < batch; b++) {
        for (int64_t t = t_start; t < t_end; t++) {
            float* window = input_window.data();
            for (int64_t c = 0; c < in_ch; c++) {
                float* dst_c = window + c * p->kernel_size;
                for (int64_t k = 0; k < p->kernel_size; k++) {
                    const int64_t src_t = t * p->stride + k * p->dilation - p->padding;
                    if (src_t < 0 || src_t >= x->ne[0]) {
                        dst_c[k] = 0.0f;
                    } else {
                        const char* src = x_data + src_t * x->nb[0] + c * x->nb[1] + b * x->nb[2];
                        dst_c[k] = *reinterpret_cast<const float*>(src);
                    }
                }
            }

            for (int64_t o = out_start; o < out_end; o++) {
                const int64_t local_o = o - out_start;
                const float* w_row =
                    weights_f + local_o * weight->ne[0];
                const float v =
                    (bias != nullptr
                         ? bias_values.data()[local_o]
                         : 0.0f) +
                    dot_f32_strided(
                        window, 1, w_row, 1, (int)flat);
                *reinterpret_cast<float*>(dst_data + t * dst->nb[0] + o * dst->nb[1] + b * dst->nb[2]) = v;
            }
#if defined(LOW_MEMORY_DEVICE)
            runtime_cooperate();
#endif
        }
    }
    return true;
}

static void quant_conv1d_op(
    ggml_tensor* dst,
    int ith,
    int nth,
    void* userdata
) {
    const uint32_t op_start_ms = now_ms();
    const auto* p = static_cast<const VocoderQuantConv1dOpData*>(userdata);
    const ggml_tensor* x = dst->src[0];      // [T, in_ch, B]
    const ggml_tensor* weight = dst->src[1]; // [K*in_ch padded, out_ch]
    const ggml_tensor* bias = dst->src[2];
    if (x->type != GGML_TYPE_F32 || dst->type != GGML_TYPE_F32 || !ggml_is_quantized(weight->type)) {
        fprintf(stderr, "[VocoderModel] unsupported low-memory conv1d tensor types\n");
        std::abort();
    }

    const int64_t T = dst->ne[0];
    const int64_t out_ch = dst->ne[1];
    const int64_t batch = dst->ne[2];
    const int64_t in_ch = x->ne[1];

    const auto* traits = ggml_get_type_traits(weight->type);
    if (!traits || !traits->to_float) {
        fprintf(stderr, "[VocoderModel] unsupported quantized conv1d weight type %s\n",
                ggml_type_name(weight->type));
        std::abort();
    }

#if defined(LOW_MEMORY_DEVICE)
    if (quant_conv1d_packed_op(
            dst, ith, nth, p, x, weight, bias)) {
        if (weight->type != GGML_TYPE_Q4_0 || !runtime_has_s8_dot_blocks_32())
            conv_epilogue_range(dst, p->epilogue, ith, nth, true);
        const int64_t first = T * ith / nth;
        const int64_t last = T * (ith + 1) / nth;
        const uint64_t outputs =
            static_cast<uint64_t>(last - first) * out_ch *
            static_cast<uint64_t>(batch);
        const uint64_t macs =
            outputs *
            static_cast<uint64_t>(p->kernel_size) *
            static_cast<uint64_t>(in_ch);
        vocode_profile_add_conv1d(
            p->profile_label,
            now_ms() - op_start_ms,
            outputs,
            macs);
        return;
    }
#endif

    if (p->input_negative_slope < 0.0f && p->stride == 1 &&
        is_resblock_conv_label(p->profile_label)
#if defined(LOW_MEMORY_DEVICE)
        // Allocation failures must retain the packed kernel's time ownership.
        // The legacy im2col fallback partitions output channels instead.
        && false
#endif
    ) {
        if (quant_conv1d_resblock_im2col_op(
                dst, ith, nth, p, x, weight, bias, traits)) {
            conv_epilogue_range(dst, p->epilogue, ith, nth,
#if defined(LOW_MEMORY_DEVICE)
                                false
#else
                                true
#endif
            );
#if defined(LOW_MEMORY_DEVICE)
            const uint64_t out_start =
                (static_cast<uint64_t>(out_ch) * ith) / nth;
            const uint64_t out_end =
                (static_cast<uint64_t>(out_ch) * (ith + 1)) / nth;
            const uint64_t outputs =
                static_cast<uint64_t>(T) *
                (out_end - out_start) *
                static_cast<uint64_t>(batch);
#else
            const uint64_t t_start = (uint64_t)((T * ith) / nth);
            const uint64_t t_end = (uint64_t)((T * (ith + 1)) / nth);
            const uint64_t outputs =
                (t_end - t_start) * (uint64_t)out_ch * (uint64_t)batch;
#endif
            const uint64_t macs =
                outputs * (uint64_t)p->kernel_size * (uint64_t)in_ch;
            vocode_profile_add_conv1d(
                p->profile_label, now_ms() - op_start_ms, outputs, macs);
            return;
        }
    }

    thread_local VocoderFloatScratch weight_row;
    weight_row.resize(weight->ne[0]);

    const char* x_data = static_cast<const char*>(x->data);
    char* dst_data = static_cast<char*>(dst->data);

    const int64_t o_start = 0;
    const int64_t o_end = out_ch;
    const int64_t t_start = T * ith / nth;
    const int64_t t_end = T * (ith + 1) / nth;
    for (int64_t o = o_start; o < o_end; o++) {
        const char* row_ptr = static_cast<const char*>(weight->data) + o * weight->nb[1];
        traits->to_float(row_ptr, weight_row.data(), weight->ne[0]);
        const float bias_v = bias != nullptr ? tensor_get_f32(bias, o, 0, 0) : 0.0f;

        for (int64_t b = 0; b < batch; b++) {
            for (int64_t t = t_start; t < t_end; t++) {
                float v = bias_v;
                for (int64_t k = 0; k < p->kernel_size; k++) {
                    const int64_t src_t = t * p->stride + k * p->dilation - p->padding;
                    if (src_t < 0 || src_t >= x->ne[0]) {
                        continue;
                    }
                    const char* x_row = x_data + src_t * x->nb[0] + b * x->nb[2];
                    const auto* x_f = reinterpret_cast<const float*>(x_row);
                    if (p->input_negative_slope < 0.0f) {
                        v += dot_f32_strided(x_f, (int)(x->nb[1] / sizeof(float)),
                                             weight_row.data() + k, p->kernel_size,
                                             (int)in_ch);
                    } else {
                        // Allocation/format fallback must consume the same
                        // activated input without allocating a full tensor.
                        const int step = static_cast<int>(x->nb[1] / sizeof(float));
                        const float* w = weight_row.data() + k;
                        const float slope = p->input_negative_slope;
                        float partial = 0.0f;
                        int64_t c = 0;
                        for (; c + 3 < in_ch; c += 4) {
                            partial +=
                                conv_input_value(x_f[c * step], slope) * w[c * p->kernel_size] +
                                conv_input_value(x_f[(c + 1) * step], slope) * w[(c + 1) * p->kernel_size] +
                                conv_input_value(x_f[(c + 2) * step], slope) * w[(c + 2) * p->kernel_size] +
                                conv_input_value(x_f[(c + 3) * step], slope) * w[(c + 3) * p->kernel_size];
                        }
                        for (; c < in_ch; ++c)
                            partial += conv_input_value(x_f[c * step], slope) * w[c * p->kernel_size];
                        v += partial;
                    }
                }
                *reinterpret_cast<float*>(dst_data + t * dst->nb[0] + o * dst->nb[1] + b * dst->nb[2]) = v;
#if defined(LOW_MEMORY_DEVICE)
                runtime_cooperate();
#endif
            }
        }
    }
    conv_epilogue_range(dst, p->epilogue, ith, nth, true);
    const uint64_t outputs = (uint64_t)(o_end - o_start) * (uint64_t)(t_end - t_start) * (uint64_t)batch;
    const uint64_t macs = outputs * (uint64_t)p->kernel_size * (uint64_t)in_ch;
    vocode_profile_add_conv1d(p->profile_label, now_ms() - op_start_ms, outputs, macs);
}

static ggml_tensor* add_channel_bias(ggml_context* gctx, ggml_tensor* x, ggml_tensor* bias) {
    ggml_tensor* b = channel_param_3d(gctx, bias);
    if (b->type != x->type && !ggml_is_quantized(b->type)) {
        b = ggml_cast(gctx, b, x->type);
    }
    return ggml_add(gctx, x, b);
}

static ggml_tensor* crop_time_3d(ggml_context* gctx, ggml_tensor* x, int left, int right) {
    if (left == 0 && right == 0) {
        return x;
    }
    const int64_t out_t = x->ne[0] - left - right;
    if (out_t <= 0) {
        fprintf(stderr, "[VocoderModel] invalid temporal crop\n");
        std::abort();
    }
    x = ggml_view_3d(gctx, x, out_t, x->ne[1], x->ne[2],
                     x->nb[1], x->nb[2], left * x->nb[0]);
    return ggml_cont(gctx, x);
}

static std::string debug_dump_dir() {
    const char* dir = std::getenv("TTS_DUMP_DIR");
    return (dir && dir[0]) ? std::string(dir) : std::string();
}

static void ensure_debug_dir(const std::string& dir) {
    if (dir.empty()) return;
    std::string cur;
    for (char c : dir) {
        cur.push_back(c);
        if (c == '/' && cur.size() > 1) {
            mkdir(cur.c_str(), 0755);
        }
    }
    mkdir(dir.c_str(), 0755);
}

static std::string debug_path(const std::string& dir, const std::string& name) {
    return dir + "/" + name;
}

static void mem_trace_top_graph_tensors(const char* label, ggml_cgraph* graph, int limit = 16) {
    if (!mem_trace_enabled()) return;
    const char* detail = std::getenv("MEM_TRACE_DETAIL");
    if (!detail || detail[0] != '1') return;

    struct Entry {
        size_t bytes;
        ggml_tensor* tensor;
    };
    std::vector<Entry> entries;
    const int n_nodes = ggml_graph_n_nodes(graph);
    entries.reserve(n_nodes);
    for (int i = 0; i < n_nodes; i++) {
        ggml_tensor* node = ggml_graph_node(graph, i);
        entries.push_back({ggml_nbytes(node), node});
    }
    std::sort(entries.begin(), entries.end(), [](const Entry& a, const Entry& b) {
        return a.bytes > b.bytes;
    });

    const int n = std::min(limit, (int)entries.size());
    fprintf(stderr, "[mem] %s largest graph tensors:\n", label);
    for (int i = 0; i < n; i++) {
        const ggml_tensor* t = entries[i].tensor;
        const char* name = t->name[0] ? t->name : "(unnamed)";
        fprintf(stderr,
                "[mem]   %2d %8zu bytes %-12s %-24s shape=[%lld,%lld,%lld,%lld]\n",
                i + 1,
                entries[i].bytes,
                ggml_op_name(t->op),
                name,
                (long long)t->ne[0],
                (long long)t->ne[1],
                (long long)t->ne[2],
                (long long)t->ne[3]);
    }
}

static bool reserve_and_alloc_graph(ggml_gallocr_t allocr, ggml_cgraph* graph) {
    if (!ggml_gallocr_reserve(allocr, graph) || !ggml_gallocr_alloc_graph(allocr, graph)) {
        fprintf(stderr, "[VocoderModel] Failed to allocate vocoder graph\n");
        return false;
    }
    return true;
}

static void debug_manifest(const std::string& dir, const std::string& line) {
    if (dir.empty()) return;
    std::ofstream f(debug_path(dir, "manifest.txt"), std::ios::app);
    f << line << "\n";
}

static void debug_save_f32(const std::string& dir, const std::string& name,
                           const std::vector<float>& data, const std::string& shape) {
    if (dir.empty()) return;
    std::ofstream f(debug_path(dir, name + ".f32"), std::ios::binary);
    f.write(reinterpret_cast<const char*>(data.data()), data.size() * sizeof(float));
    debug_manifest(dir, name + " f32 " + shape + " count=" + std::to_string(data.size()));
}

static std::vector<float> debug_transpose_time_channel(const std::vector<float>& data, int T, int C) {
    std::vector<float> out(C * T);
    for (int c = 0; c < C; c++) {
        for (int t = 0; t < T; t++) {
            out[c * T + t] = data[t + c * T];
        }
    }
    return out;
}

static ggml_tensor* conv1d_vocoder(
    ggml_context* gctx,
    ggml_tensor* weight,
    ggml_tensor* bias,
    ggml_tensor* x,
    int kernel_size,
    int stride,
    int padding,
    int dilation,
    bool apply_optional_biases,
    std::vector<VocoderQuantConv1dOpData>& op_data,
    const char* profile_label
) {
    if (!ggml_is_quantized(weight->type)) {
        ggml_tensor* kernel = weight;
        if (kernel->type != GGML_TYPE_F16) {
            kernel = ggml_cast(gctx, kernel, GGML_TYPE_F16);
        }
        ggml_tensor* y = ggml_conv_1d(gctx, kernel, x, stride, padding, dilation);
        if (bias != nullptr) {
            y = add_channel_bias(gctx, y, bias);
        }
        return y;
    }

    const int64_t in_ch = x->ne[1];
    const int64_t out_ch = weight->ne[1];
    const int64_t flat = kernel_size * in_ch;
    if (weight->ne[0] < flat) {
        fprintf(stderr, "[VocoderModel] quantized conv weight too small: weight=[%lld,%lld] flat=%lld\n",
                (long long)weight->ne[0], (long long)weight->ne[1], (long long)flat);
        std::abort();
    }

#if defined(LOW_MEMORY_DEVICE)
    (void)apply_optional_biases;
    const int64_t out_t = (x->ne[0] + 2 * padding - dilation * (kernel_size - 1) - 1) / stride + 1;
    op_data.push_back({profile_label, kernel_size, stride, padding, dilation});
    ggml_tensor* args[] = {x, weight, bias};
    return ggml_custom_4d(gctx, GGML_TYPE_F32, out_t, out_ch, x->ne[2], 1,
                          args, bias != nullptr ? 3 : 2,
                          quant_conv1d_op, GGML_N_TASKS_MAX, &op_data.back());
#else
    // ggml_im2col only needs this tensor for shape/type; weights are consumed
    // by the padded quantized matrix multiply below. Use F32 columns because
    // this GGML CPU PAD op only supports F32.
    ggml_tensor* cols;
    int64_t frames;
    if (kernel_size == 1 && stride == 1 && padding == 0) {
        // Pointwise convolution needs only a layout conversion, without
        // im2col's kernel traversal. Quantization consumes contiguous rows.
        cols = ggml_cont(gctx, ggml_permute(gctx, x, 1, 0, 2, 3));
        if (x->ne[2] != 1) cols = ggml_reshape_2d(gctx, cols, in_ch, x->ne[0] * x->ne[2]);
        frames = x->ne[0];
    } else {
        ggml_tensor* shape_kernel = ggml_new_tensor_3d(gctx, GGML_TYPE_F32, kernel_size, in_ch, out_ch);
        ggml_tensor* im2col = ggml_im2col(gctx, shape_kernel, x, stride, 0, padding, 0, dilation, 0, false, GGML_TYPE_F32);
        cols = ggml_reshape_2d(gctx, im2col, im2col->ne[0], im2col->ne[2] * im2col->ne[1]);
        frames = im2col->ne[1];
    }
    if (weight->ne[0] > cols->ne[0]) {
        cols = ggml_pad(gctx, cols, weight->ne[0] - cols->ne[0], 0, 0, 0);
    }
    ggml_tensor* y = ggml_mul_mat(gctx, weight, cols);
    y = ggml_cont(gctx, ggml_transpose(gctx, y));
    y = ggml_reshape_3d(gctx, y, frames, out_ch, x->ne[2]);
    if (apply_optional_biases && bias != nullptr) {
        y = add_channel_bias(gctx, y, bias);
    }
    return y;
#endif
}

#if defined(LOW_MEMORY_DEVICE)
// Outputs in one stride phase share the same nonzero weight blocks. Keep
// those blocks compact instead of allocating a tile of mostly-zero im2col.
// The channel/stride alignment guarantees distinct original blocks per tap,
// including the leading/trailing padding of 48-channel Q4 rows.
static bool quant_conv_transpose_phase_op(
    ggml_tensor* dst, int ith, int nth, const QuantConvTranspose1dOpData* p,
    const ggml_tensor* x, const ggml_tensor* weight, int64_t full_elements
) {
    const int channels = static_cast<int>(x->ne[1]);
    const int taps = p->kernel_size / p->stride;
    const int64_t time_begin = dst->ne[0] * ith / nth;
    const int64_t time_end = dst->ne[0] * (ith + 1) / nth;
    if (time_begin == time_end) return true;
    const int tile_capacity = static_cast<int>(std::min<int64_t>(
        runtime_packed_quant_time_tile(),
        (time_end - time_begin + p->stride - 1) / p->stride));
    auto dot = std::unique_ptr<Q4Q8TileDot>(new (std::nothrow) Q4Q8TileDot());
    auto sources = std::unique_ptr<Q4Q8TileDot>(new (std::nothrow) Q4Q8TileDot());
    VocoderInternalByteScratch hot;
    VocoderInternalByteScratch references;
    // Only distinct positions within an original 32-value block need their
    // own quantized source. E.g. 48 channels have two alignments, not four
    // separate stride phases. Bound the cache to one group of output tiles.
    int alignment_step = 32;
    while (channels % alignment_step != 0) alignment_step /= 2;
    const int alignments = 32 / alignment_step;
    const int source_capacity = tile_capacity + taps + 1;
    const int source_blocks = (channels + 63 - alignment_step) / 32;
    if (!dot || !sources ||
        !sources->init(source_blocks * 32, source_capacity * alignments, true) ||
        !references.try_resize(source_capacity * alignments * sizeof(QuantizedSourceRef)) ||
        !hot.try_resize(static_cast<size_t>(channels + 63) * sizeof(float))) return false;
    float* values = static_cast<float*>(hot.data());
    auto* refs = static_cast<QuantizedSourceRef*>(references.data());
#if INFLECT_PROFILE_VOCODER_OPS
    uint64_t output_write_cycles = 0;
#endif
    for (int64_t batch = 0; batch < dst->ne[2]; ++batch) {
    for (int64_t group = time_begin; group < time_end;
         group += static_cast<int64_t>(tile_capacity) * p->stride) {
        const int64_t group_end = std::min(time_end, group + static_cast<int64_t>(tile_capacity) * p->stride);
        const int64_t cache_first = (group + p->crop_left) / p->stride - (taps - 1);
        for (int i = 0; i < source_capacity * alignments; ++i) refs[i].tile = -1;
    for (int phase = 0; phase < p->stride; ++phase) {
        const int leading = phase * channels % 32;
        const int tap_blocks = (leading + channels + 31) / 32;
        if (!dot->init(taps * tap_blocks * 32, tile_capacity, true, true)) return false;
        std::fill(values, values + tap_blocks * 32, 0.0f);
        const int64_t first = group +
            (phase - (group + p->crop_left) % p->stride + p->stride) % p->stride;
        if (first >= group_end) continue;
        const int64_t phase_rows = (group_end - 1 - first) / p->stride + 1;
        const int64_t first_source = (first + p->crop_left - phase) / p->stride;
            for (int64_t start = 0; start < phase_rows; start += tile_capacity) {
                const int count = static_cast<int>(std::min<int64_t>(tile_capacity, phase_rows - start));
#if INFLECT_PROFILE_VOCODER_OPS
                const uint64_t quant_before = dot->input_quant_cycles + sources->input_quant_cycles;
                const uint32_t gather_started = runtime_now_cycles();
#endif
                for (int row = 0; row < count; ++row) {
                    for (int tap = 0; tap < taps; ++tap) {
                        const int64_t source_t = first_source + start + row - tap;
                        if (source_t < 0 || source_t >= x->ne[0]) {
                            dot->store_zero_blocks(row, tap * tap_blocks, tap_blocks);
                        } else {
                            const int64_t source_index = source_t - cache_first;
                            if (source_index < 0 || source_index >= source_capacity) return false;
                            const int cache_index = leading / alignment_step * source_capacity + static_cast<int>(source_index);
                            auto& ref = refs[cache_index];
                            if (ref.tile < 0) {
                            const char* input = static_cast<const char*>(x->data) +
                                source_t * x->nb[0] + batch * x->nb[2];
                            for (int c = 0; c < channels; ++c, input += x->nb[1])
                                values[leading + c] = *reinterpret_cast<const float*>(input);
#if INFLECT_PROFILE_VOCODER_OPS
                            const uint64_t blocks_before = sources->profiled_zero_input_blocks;
                            const uint64_t values_before = sources->profiled_zero_input_values;
#endif
                            sources->quantize_blocks(cache_index, 0, values, tap_blocks, true);
#if INFLECT_PROFILE_VOCODER_OPS
                            ref.zero_blocks = sources->profiled_zero_input_blocks - blocks_before;
                            ref.zero_values = sources->profiled_zero_input_values - values_before;
#endif
                            ref.tile = 0;
                            }
                            dot->copy_blocks(row, tap * tap_blocks, cache_index, 0, tap_blocks
#if INFLECT_PROFILE_VOCODER_OPS
                                             , ref.zero_blocks, ref.zero_values
#endif
                                             , sources.get());
                        }
                    }
                }
#if INFLECT_PROFILE_VOCODER_OPS
                const uint64_t elapsed = static_cast<uint32_t>(runtime_now_cycles() - gather_started);
                const uint64_t quant = dot->input_quant_cycles + sources->input_quant_cycles - quant_before;
                dot->input_gather_cycles += elapsed > quant ? elapsed - quant : 0;
#endif
                for (int64_t out = 0; out < dst->ne[1]; out += dot->weight_rows) {
                    const int output_rows = static_cast<int>(
                        std::min<int64_t>(dot->weight_rows, dst->ne[1] - out));
                    const char* weight_row = static_cast<const char*>(weight->data) + out * weight->nb[1];
                    const int8_t* cached_values = p->cached_values ? p->cached_values + out * full_elements : nullptr;
                    const float* cached_scales = p->cached_scales ? p->cached_scales + out * (full_elements / 32) : nullptr;
                    for (int column = 0; column < output_rows; ++column) {
                        for (int tap = 0; tap < taps; ++tap) {
                            const int original_block = (phase + tap * p->stride) * channels / 32;
                            dot->unpack_weight(weight_row + column * weight->nb[1],
                                cached_values ? cached_values + column * full_elements : nullptr,
                                cached_scales ? cached_scales + column * (full_elements / 32) : nullptr,
                                original_block, tap_blocks, column * dot->blocks + tap * tap_blocks);
                        }
                    }
                    dot->calculate(count, output_rows);
#if INFLECT_PROFILE_VOCODER_OPS
                    const uint32_t write_started = runtime_now_cycles();
#endif
                    for (int column = 0; column < output_rows; ++column) {
                        char* output = static_cast<char*>(dst->data) + batch * dst->nb[2] +
                            (out + column) * dst->nb[1] + (first + start * p->stride) * dst->nb[0];
                        dot->finish_results(count, first + start * p->stride, out + column, batch,
                            p->epilogue, nullptr, p->stride, column);
                        dot->write_results(output, p->stride * dst->nb[0], count, nullptr, column);
                    }
#if INFLECT_PROFILE_VOCODER_OPS
                    output_write_cycles += static_cast<uint32_t>(runtime_now_cycles() - write_started);
#endif
                }
                runtime_cooperate();
            }
        }
    }
    }
#if INFLECT_PROFILE_VOCODER_OPS
    vocode_profile_add_packed(dot->input_gather_cycles, dot->reused_input_blocks,
        dot->input_quant_cycles + sources->input_quant_cycles,
        sources->input_max_cycles, sources->input_scale_cycles,
        sources->input_convert_cycles, dot->q4_unpack_cycles, dot->s8_dot_cycles,
        dot->scale_reduce_cycles, output_write_cycles);
    vocode_profile_add_input_sparsity(p->profile_label, dot->profiled_input_blocks,
        dot->profiled_zero_input_blocks, dot->profiled_input_values, dot->profiled_zero_input_values);
#endif
    return true;
}

static bool quant_conv_transpose1d_packed_op(
    ggml_tensor* dst,
    int ith,
    int nth,
    const QuantConvTranspose1dOpData* p,
    const ggml_tensor* x,
    const ggml_tensor* weight
) {
    const int64_t out_t = dst->ne[0];
    const int64_t out_ch = dst->ne[1];
    const int64_t batch = dst->ne[2];
    const int64_t in_t = x->ne[0];
    const int64_t in_ch = x->ne[1];
    const int64_t flat =
        static_cast<int64_t>(p->kernel_size) * in_ch;
    PackedQuantDot packed;
    if (!prepare_packed_quant_dot(weight, flat, packed)) {
        return false;
    }

    if (weight->type == GGML_TYPE_Q4_0 && runtime_has_s8_dot_blocks_32() &&
        p->stride > 1 && p->stride <= 16 && p->kernel_size % p->stride == 0 &&
        p->kernel_size / p->stride <= 4 && in_ch >= 24 && in_ch <= 256 &&
        (in_ch * p->stride) % 32 == 0 &&
        quant_conv_transpose_phase_op(dst, ith, nth, p, x, weight, packed.elements)) return true;

    VocoderInternalFloatScratch input_window;
    VocoderInternalByteScratch hot_input_block;
    VocoderInternalByteScratch source_cache_scratch;
    VocoderInternalByteScratch quantized_windows;
    VocoderInternalByteScratch weight_row;
    std::unique_ptr<Q4Q8TileDot> q4_dot;
    const bool use_q4_dot =
        weight->type == GGML_TYPE_Q4_0 &&
        runtime_has_s8_dot_blocks_32();
    const int64_t time_start = (out_t * ith) / nth;
    const int64_t time_end = (out_t * (ith + 1)) / nth;
    if (time_start == time_end) return true;
    const int time_tile = static_cast<int>(std::min<int64_t>(
        runtime_packed_quant_time_tile(), time_end - time_start));
    const bool reuse_aligned_sources =
        use_q4_dot &&
        in_ch % kQ4BlockElements == 0;
    const int source_cache_capacity =
        time_tile + p->kernel_size + 1;
    const size_t weight_row_bytes =
        ggml_row_size(weight->type, packed.elements);
    if (use_q4_dot) {
        q4_dot.reset(new (std::nothrow) Q4Q8TileDot());
    } else {
        input_window.resize(static_cast<size_t>(packed.elements));
    }
    if (use_q4_dot
            ? (q4_dot == nullptr ||
               !q4_dot->init(
                   packed.elements, time_tile, true) ||
               !hot_input_block.try_resize(
                   kQ4BlockElements * sizeof(float)) ||
               (reuse_aligned_sources &&
                !source_cache_scratch.try_resize(
                    static_cast<size_t>(
                        source_cache_capacity) *
                    sizeof(QuantizedSourceRef))))
            : (!quantized_windows.try_resize(
                   packed.input_bytes *
                       static_cast<size_t>(time_tile)) ||
               !weight_row.try_resize(
                   weight_row_bytes))) {
        return false;
    }

    // Match the Conv1d Q4 scheduling: each temporal window is gathered and
    // quantized by only one worker, while every output remains independent.
    const int64_t out_start = 0;
    const int64_t out_end = out_ch;
    const char* x_data = static_cast<const char*>(x->data);
    char* dst_data = static_cast<char*>(dst->data);
    float* window = use_q4_dot
        ? static_cast<float*>(hot_input_block.data())
        : input_window.data();
#if INFLECT_PROFILE_VOCODER_OPS
    uint64_t output_write_cycles = 0;
#endif

    for (int64_t b = 0; b < batch; ++b) {
        for (int64_t tile_start = time_start;
             tile_start < time_end;
             tile_start += time_tile) {
            const int tile_count = static_cast<int>(
                std::min<int64_t>(
                    time_tile, time_end - tile_start));
            QuantizedSourceRef* source_cache = nullptr;
            int64_t source_cache_first = 0;
            int64_t source_cache_count = 0;
            if (reuse_aligned_sources) {
                const int64_t first_full_t =
                    tile_start + p->crop_left;
                const int64_t last_full_t =
                    tile_start + tile_count - 1 +
                    p->crop_left;
                source_cache_first =
                    first_full_t >= p->kernel_size - 1
                        ? (first_full_t -
                           (p->kernel_size - 1)) /
                              p->stride
                        : 0;
                const int64_t source_cache_last =
                    std::min<int64_t>(
                        in_t - 1,
                        last_full_t / p->stride);
                source_cache_count =
                    std::max<int64_t>(
                        0,
                        source_cache_last -
                            source_cache_first +
                            1);
                if (source_cache_count >
                    source_cache_capacity) {
                    return false;
                }
                source_cache =
                    static_cast<QuantizedSourceRef*>(
                        source_cache_scratch.data());
                std::fill(
                    source_cache,
                    source_cache + source_cache_count,
                    QuantizedSourceRef{});
            }
            for (int tile = 0; tile < tile_count; ++tile) {
                const int64_t t = tile_start + tile;
                const int64_t full_t =
                    t + p->crop_left;
                if (use_q4_dot) {
#if INFLECT_PROFILE_VOCODER_OPS
                    const uint64_t quant_cycles_before =
                        q4_dot->input_quant_cycles;
                    const uint32_t gather_started =
                        runtime_now_cycles();
#endif
                    Q8HotBlockWriter writer{
                        *q4_dot, tile, window, true};
                    // Only one kernel phase can map to an input sample.
                    // Enumerate those taps directly and emit each run of
                    // structurally zero taps in a single writer call.
                    const int first_kernel =
                        static_cast<int>(
                            full_t % p->stride);
                    int next_kernel = 0;
                    int64_t source_t =
                        (full_t - first_kernel) / p->stride;
                    for (int kernel = first_kernel;
                         kernel < p->kernel_size;
                         kernel += p->stride, --source_t) {
                        writer.append_zeros(
                            static_cast<int32_t>(
                                kernel - next_kernel) *
                            static_cast<int32_t>(in_ch));
                        if (source_t >= 0 &&
                            source_t < in_t) {
                            QuantizedSourceRef* cached = nullptr;
                            if (reuse_aligned_sources) {
                                const int64_t cache_index =
                                    source_t -
                                    source_cache_first;
                                if (cache_index < 0 ||
                                    cache_index >=
                                        source_cache_count) {
                                    return false;
                                }
                                cached =
                                    source_cache + cache_index;
                            }
                            if (cached != nullptr &&
                                cached->tile >= 0) {
                                if (!writer.append_cached_blocks(
                                        cached->tile,
                                        cached->first_block,
                                        in_ch /
                                            kQ4BlockElements
#if INFLECT_PROFILE_VOCODER_OPS
                                        ,
                                        cached->zero_blocks,
                                        cached->zero_values
#endif
                                    )) {
                                    return false;
                                }
                            } else {
                                const int64_t first_block =
                                    writer.block_position();
                                // Partial blocks are valid unless this source
                                // will be reused through the whole-block cache.
                                if (cached != nullptr && first_block < 0) {
                                    return false;
                                }
#if INFLECT_PROFILE_VOCODER_OPS
                                const uint64_t zero_blocks_before =
                                    q4_dot->
                                        profiled_zero_input_blocks;
                                const uint64_t zero_values_before =
                                    q4_dot->
                                        profiled_zero_input_values;
#endif
                                writer.append_strided(
                                    x_data +
                                        source_t * x->nb[0] +
                                        b * x->nb[2],
                                    x->nb[1],
                                    in_ch);
                                if (cached != nullptr) {
                                    cached->tile = tile;
                                    cached->first_block =
                                        first_block;
#if INFLECT_PROFILE_VOCODER_OPS
                                    cached->zero_blocks =
                                        q4_dot->
                                            profiled_zero_input_blocks -
                                        zero_blocks_before;
                                    cached->zero_values =
                                        q4_dot->
                                            profiled_zero_input_values -
                                        zero_values_before;
#endif
                                }
                            }
                        } else {
                            writer.append_zeros(in_ch);
                        }
                        next_kernel = kernel + 1;
                    }
                    writer.append_zeros(
                        static_cast<int32_t>(
                            p->kernel_size - next_kernel) *
                        static_cast<int32_t>(in_ch));
                    writer.append_zeros(
                        packed.elements - flat);
                    if (!writer.complete()) {
                        return false;
                    }
#if INFLECT_PROFILE_VOCODER_OPS
                    const uint32_t gather_finished =
                        runtime_now_cycles();
                    const uint64_t quant_cycles =
                        q4_dot->input_quant_cycles -
                        quant_cycles_before;
                    const uint64_t window_cycles =
                        static_cast<uint32_t>(
                            gather_finished - gather_started);
                    q4_dot->input_gather_cycles +=
                        window_cycles > quant_cycles
                            ? window_cycles - quant_cycles
                            : 0;
#endif
                } else {
                    std::fill(
                        window,
                        window + packed.elements,
                        0.0f);
                    for (int64_t k = full_t % p->stride;
                         k < p->kernel_size;
                         k += p->stride) {
                        if (k > full_t) {
                            break;
                        }
                        const int64_t src_t_full =
                            (full_t - k) / p->stride;
                        if (src_t_full < 0 ||
                            src_t_full >= in_t) {
                            continue;
                        }
                        for (int64_t c = 0;
                             c < in_ch;
                             ++c) {
                            const char* src =
                                x_data +
                                src_t_full * x->nb[0] +
                                c * x->nb[1] +
                                b * x->nb[2];
                            window[k * in_ch + c] =
                                *reinterpret_cast<
                                    const float*>(src);
                        }
                    }
                    void* quantized =
                        static_cast<char*>(
                            quantized_windows.data()) +
                        static_cast<size_t>(tile) *
                            packed.input_bytes;
                    packed.input_traits->from_float(
                        window,
                        quantized,
                        packed.elements);
                }
            }

            for (int64_t o = out_start; o < out_end; ++o) {
                const char* source_weight =
                    static_cast<const char*>(weight->data) +
                    o * weight->nb[1];
                if (use_q4_dot) {
                    q4_dot->unpack_weight(source_weight,
                        p->cached_values ? p->cached_values + o * packed.elements : nullptr,
                        p->cached_scales ? p->cached_scales + o * (packed.elements / 32) : nullptr);
                    q4_dot->calculate(tile_count);
                } else {
                    std::memcpy(
                        weight_row.data(),
                        source_weight,
                        weight_row_bytes);
                }
#if INFLECT_PROFILE_VOCODER_OPS
                const uint32_t write_started = use_q4_dot ? runtime_now_cycles() : 0;
#endif
                if (use_q4_dot) {
                    q4_dot->write_results(
                        dst_data + tile_start * dst->nb[0] + o * dst->nb[1] + b * dst->nb[2],
                        dst->nb[0], tile_count);
                } else for (int tile = 0;
                     tile < tile_count;
                     ++tile) {
                    const int64_t t = tile_start + tile;
                    float value;
                    {
                        const void* quantized =
                            static_cast<const char*>(
                                quantized_windows.data()) +
                            static_cast<size_t>(tile) *
                                packed.input_bytes;
                        value = 0.0f;
                        packed.weight_traits->vec_dot(
                            static_cast<int>(
                                packed.elements),
                            &value,
                            0,
                            weight_row.data(),
                            0,
                            quantized,
                            0,
                            1);
                    }
                    float* output = reinterpret_cast<float*>(
                        dst_data +
                        t * dst->nb[0] +
                        o * dst->nb[1] +
                        b * dst->nb[2]);
                    *output = value;
                }
#if INFLECT_PROFILE_VOCODER_OPS
                if (use_q4_dot) output_write_cycles +=
                    static_cast<uint32_t>(runtime_now_cycles() - write_started);
#endif
            }
            runtime_cooperate();
        }
    }
#if INFLECT_PROFILE_VOCODER_OPS
    if (use_q4_dot) {
        vocode_profile_add_packed(
            q4_dot->input_gather_cycles,
            q4_dot->reused_input_blocks,
            q4_dot->input_quant_cycles,
            q4_dot->input_max_cycles,
            q4_dot->input_scale_cycles,
            q4_dot->input_convert_cycles,
            q4_dot->q4_unpack_cycles,
            q4_dot->s8_dot_cycles,
            q4_dot->scale_reduce_cycles,
            output_write_cycles);
        vocode_profile_add_input_sparsity(
            p->profile_label,
            q4_dot->profiled_input_blocks,
            q4_dot->profiled_zero_input_blocks,
            q4_dot->profiled_input_values,
            q4_dot->profiled_zero_input_values);
    }
#endif
    // The compact phase path finishes its internal result strips itself.
    // Other packed formats retain the existing bounded output pass.
    conv_epilogue_range(dst, p->epilogue, ith, nth, true);
    return true;
}
#endif

static void quant_conv_transpose1d_op(
    ggml_tensor* dst,
    int ith,
    int nth,
    void* userdata
) {
    const uint32_t op_start_ms = now_ms();
    const auto* p = static_cast<const QuantConvTranspose1dOpData*>(userdata);
    const ggml_tensor* x = dst->src[0];      // [T_in, in_ch, B]
    const ggml_tensor* weight = dst->src[1]; // [K*in_ch padded, out_ch]
    if (x->type != GGML_TYPE_F32 || dst->type != GGML_TYPE_F32 || !ggml_is_quantized(weight->type)) {
        fprintf(stderr, "[VocoderModel] unsupported low-memory conv_transpose1d tensor types\n");
        std::abort();
    }

    const int64_t out_t = dst->ne[0];
    const int64_t out_ch = dst->ne[1];
    const int64_t batch = dst->ne[2];
    const int64_t in_t = x->ne[0];
    const int64_t in_ch = x->ne[1];

#if defined(LOW_MEMORY_DEVICE)
    if (quant_conv_transpose1d_packed_op(
            dst, ith, nth, p, x, weight)) {
        const uint64_t out_start =
            (static_cast<uint64_t>(out_ch) * ith) / nth;
        const uint64_t out_end =
            (static_cast<uint64_t>(out_ch) * (ith + 1)) / nth;
        const uint64_t outputs =
            (out_end - out_start) *
            static_cast<uint64_t>(out_t) *
            static_cast<uint64_t>(batch);
        const uint64_t taps_per_output =
            static_cast<uint64_t>(
                (p->kernel_size + p->stride - 1) /
                p->stride);
        const uint64_t macs =
            outputs *
            taps_per_output *
            static_cast<uint64_t>(in_ch);
        vocode_profile_add_conv_transpose(
            p->profile_label,
            now_ms() - op_start_ms,
            outputs,
            macs);
        return;
    }
#endif

    const auto* traits = ggml_get_type_traits(weight->type);
    if (!traits || !traits->to_float) {
        fprintf(stderr, "[VocoderModel] unsupported quantized conv_transpose1d weight type %s\n",
                ggml_type_name(weight->type));
        std::abort();
    }

    thread_local VocoderFloatScratch weight_row;
    weight_row.resize(weight->ne[0]);

    const char* x_data = static_cast<const char*>(x->data);
    char* dst_data = static_cast<char*>(dst->data);

    // A strip contains consecutive input times from one output stride phase.
    // Clip its source range once per kernel tap, leaving no division, modulus
    // or boundary checks in the channel/time MAC loop. Scratch is unchanged:
    // two 32-float strips and one decoded weight row per worker.
    constexpr int tile = 32;
    const int64_t first_t = out_t * ith / nth;
    const int64_t last_t = out_t * (ith + 1) / nth;
    if (first_t == last_t) return;
    // Match packed-path ownership even if only this worker fails to allocate.
    int64_t cached_channel = -1;
    uint64_t outputs = 0;
    for (int64_t b = 0; b < batch; ++b) {
        for (int64_t o = 0; o < out_ch; ++o) {
            if (cached_channel != o) {
                traits->to_float(static_cast<const char*>(weight->data) + o * weight->nb[1],
                                 weight_row.data(), weight->ne[0]);
                cached_channel = o;
            }
            for (int phase = 0; phase < p->stride; ++phase) {
                const int64_t phase_start = first_t +
                    (phase - (first_t + p->crop_left) % p->stride + p->stride) % p->stride;
                for (int64_t start = phase_start; start < last_t;
                     start += static_cast<int64_t>(tile) * p->stride) {
                    const int count = static_cast<int>(std::min<int64_t>(
                        tile, 1 + (last_t - 1 - start) / p->stride));
                    float values[tile] = {};
                    for (int k = phase; k < p->kernel_size; k += p->stride) {
                        const int64_t origin = (start + p->crop_left - k) / p->stride;
                        const int begin = static_cast<int>(std::clamp<int64_t>(-origin, 0, count));
                        const int end = static_cast<int>(std::clamp<int64_t>(in_t - origin, begin, count));
                        if (begin == end) continue;
                        float partial[tile] = {};
                        int64_t c = 0;
                        for (; c + 3 < in_ch; c += 4) {
                            const float* w = weight_row.data() + k * in_ch + c;
                            const char* source = x_data + b * x->nb[2] + c * x->nb[1] +
                                (origin + begin) * x->nb[0];
                            for (int t = begin; t < end; ++t, source += x->nb[0]) {
                                partial[t] +=
                                    *reinterpret_cast<const float*>(source) * w[0] +
                                    *reinterpret_cast<const float*>(source + x->nb[1]) * w[1] +
                                    *reinterpret_cast<const float*>(source + 2 * x->nb[1]) * w[2] +
                                    *reinterpret_cast<const float*>(source + 3 * x->nb[1]) * w[3];
                            }
                        }
                        for (; c < in_ch; ++c) {
                            const float w = weight_row.data()[k * in_ch + c];
                            const char* source = x_data + b * x->nb[2] + c * x->nb[1] +
                                (origin + begin) * x->nb[0];
                            for (int t = begin; t < end; ++t, source += x->nb[0])
                                partial[t] += *reinterpret_cast<const float*>(source) * w;
                        }
                        for (int t = begin; t < end; ++t) values[t] += partial[t];
                    }
                    conv_epilogue_strip(values, count, start, o, b, p->epilogue, p->stride);
                    char* output = dst_data + b * dst->nb[2] + o * dst->nb[1] + start * dst->nb[0];
                    for (int t = 0; t < count; ++t, output += p->stride * dst->nb[0]) {
                        *reinterpret_cast<float*>(output) = values[t];
                    }
                    outputs += count;
#if defined(LOW_MEMORY_DEVICE)
                    runtime_cooperate();
#endif
                }
            }
        }
    }
    const uint64_t taps_per_output = (uint64_t)((p->kernel_size + p->stride - 1) / p->stride);
    const uint64_t macs = outputs * taps_per_output * (uint64_t)in_ch;
    vocode_profile_add_conv_transpose(p->profile_label, now_ms() - op_start_ms, outputs, macs);
}

static ggml_tensor* quant_or_f16_conv_transpose_1d(
    ggml_context* ctx,
    ggml_tensor* weight,
    ggml_tensor* x,
    int kernel_size,
    int stride,
    int crop,
    std::vector<QuantConvTranspose1dOpData>& op_data,
    const char* profile_label
) {
    if (!ggml_is_quantized(weight->type)) {
        ggml_tensor* kernel = weight;
        if (kernel->type != GGML_TYPE_F16) {
            kernel = ggml_cast(ctx, kernel, GGML_TYPE_F16);
        }
        ggml_tensor* y = ggml_conv_transpose_1d(ctx, kernel, x, stride, 0, 1);
        return crop_time_3d(ctx, y, crop, crop);
    }

    const int64_t in_ch = x->ne[1];
    const int64_t out_ch = weight->ne[1];
    const int64_t flat = kernel_size * in_ch;
    if (weight->ne[0] < flat) {
        fprintf(stderr, "[VocoderModel] quantized upsample weight too small: weight=[%lld,%lld] flat=%lld\n",
                (long long)weight->ne[0], (long long)weight->ne[1], (long long)flat);
        std::abort();
    }

    const int64_t out_t = (x->ne[0] - 1) * stride + kernel_size - 2 * crop;
    if (out_t <= 0) {
        fprintf(stderr, "[VocoderModel] invalid cropped upsample length\n");
        std::abort();
    }
    op_data.push_back({profile_label, kernel_size, stride, crop});
    ggml_tensor* args[] = {x, weight};
    return ggml_custom_4d(ctx, GGML_TYPE_F32, out_t, out_ch, x->ne[2], 1,
                          args, 2, quant_conv_transpose1d_op, GGML_N_TASKS_MAX, &op_data.back());
}

#if defined(LOW_MEMORY_DEVICE)
// Sano retains small F16/F32 convolutions between quantized layers. GGML's
// generic path materializes im2col (and rounds the input to F16). Accumulate
// a short time strip in the LX7's internal task stack instead: each weight
// conversion is reused across the strip and PSRAM accesses are sequential.
static void sano_float_conv1d_op(ggml_tensor* dst, int ith, int nth, void* userdata) {
    const uint32_t started = now_ms();
    const auto* p = static_cast<const VocoderQuantConv1dOpData*>(userdata);
    const ggml_tensor* x = dst->src[0];
    const ggml_tensor* w = dst->src[1];
    const ggml_tensor* bias = dst->src[2];
    constexpr int tile = 32;
    const int64_t strips = (dst->ne[0] + tile - 1) / tile;
    const int64_t first = dst->ne[1] * strips * ith / nth;
    const int64_t last = dst->ne[1] * strips * (ith + 1) / nth;
    uint64_t outputs = 0;
    for (int64_t b = 0; b < dst->ne[2]; ++b) {
        // Split time as well as channels so mono post-convolution uses both cores.
        for (int64_t job = first; job < last; ++job) {
            const int64_t o = job / strips;
            const int64_t start = (job % strips) * tile;
            const float bias_value = bias ? tensor_get_f32(bias, o, 0, 0) : 0.0f;
                const int count = static_cast<int>(std::min<int64_t>(tile, dst->ne[0] - start));
                outputs += count;
                float sums[tile];
                std::fill_n(sums, count, bias_value);
                for (int64_t c = 0; c < x->ne[1]; ++c) {
                    for (int k = 0; k < p->kernel_size; ++k) {
                        const float weight = tensor_get_f32(w, k, c, o);
                        // Sano windows are int-sized; avoid software 64-bit
                        // division in this per-coefficient Xtensa hot loop.
                        const int origin = static_cast<int>(start) * p->stride + k * p->dilation - p->padding;
                        const int begin = std::max(0, (-origin + p->stride - 1) / p->stride);
                        const int end = std::min(count,
                            (static_cast<int>(x->ne[0]) - origin + p->stride - 1) / p->stride);
                        if (begin >= end) continue;
                        const float* source = reinterpret_cast<const float*>(
                            static_cast<const char*>(x->data) + c * x->nb[1] + b * x->nb[2]) +
                            origin + begin * p->stride;
                        for (int t = begin; t < end; ++t, source += p->stride) {
                            sums[t] += weight * *source;
                        }
                    }
                }
                conv_epilogue_strip(sums, count, start, o, b, p->epilogue);
                std::memcpy(static_cast<char*>(dst->data) + o * dst->nb[1] +
                                b * dst->nb[2] + start * sizeof(float),
                            sums, count * sizeof(float));
                runtime_cooperate();
        }
    }
    vocode_profile_add_conv1d(p->profile_label, now_ms() - started,
                             outputs, outputs * x->ne[1] * p->kernel_size);
}

static void sano_float_transpose_op(ggml_tensor* dst, int ith, int nth, void* userdata) {
    const uint32_t started = now_ms();
    const auto* p = static_cast<const QuantConvTranspose1dOpData*>(userdata);
    const ggml_tensor* x = dst->src[0];
    const ggml_tensor* w = dst->src[1];
    constexpr int tile = 32;
    const int64_t strips = (dst->ne[0] + tile - 1) / tile;
    const int64_t first = dst->ne[1] * strips * ith / nth;
    const int64_t last = dst->ne[1] * strips * (ith + 1) / nth;
    uint64_t outputs = 0;
    for (int64_t b = 0; b < dst->ne[2]; ++b) {
        for (int64_t job = first; job < last; ++job) {
                const int64_t o = job / strips;
                const int64_t start = (job % strips) * tile;
                const int count = static_cast<int>(std::min<int64_t>(tile, dst->ne[0] - start));
                outputs += count;
                float sums[tile] = {};
                for (int64_t c = 0; c < x->ne[1]; ++c) {
                    const float* source = reinterpret_cast<const float*>(
                        static_cast<const char*>(x->data) + c * x->nb[1] + b * x->nb[2]);
                    for (int k = 0; k < p->kernel_size; ++k) {
                        const float weight = tensor_get_f32(w, k, o, c);
                        const int origin = static_cast<int>(start) + p->crop_left - k;
                        const int begin = std::max(0,
                            (origin + p->stride - 1) / p->stride);
                        const int end = std::min(static_cast<int>(x->ne[0]),
                            (origin + count + p->stride - 1) / p->stride);
                        // Visit only this kernel tap's stride phase; never
                        // construct or multiply an upsampled zero-filled input.
                        for (int t = begin; t < end; ++t) {
                            sums[t * p->stride - origin] += weight * source[t];
                        }
                    }
                }
                conv_epilogue_strip(sums, count, start, o, b, p->epilogue);
                std::memcpy(static_cast<char*>(dst->data) + o * dst->nb[1] +
                                b * dst->nb[2] + start * sizeof(float),
                            sums, count * sizeof(float));
                runtime_cooperate();
        }
    }
    vocode_profile_add_conv_transpose(p->profile_label, now_ms() - started,
        outputs, outputs * x->ne[1] * p->kernel_size / p->stride);
}
#endif

namespace packed_conv {

static thread_local Q4WeightCache* active_weight_cache = nullptr;

struct Q4WeightCache::Impl {
    struct Entry {
        const ggml_tensor* tensor;
        void* allocation;
        const int8_t* values;
        const float* scales;
    };
    std::vector<Entry> entries;
    size_t budget = 0;
    size_t bytes = 0;
};

Q4WeightCache::Q4WeightCache(size_t budget)
    : impl_(new (std::nothrow) Impl()), previous_(active_weight_cache) {
    if (impl_) impl_->budget = budget;
    active_weight_cache = this;
}

Q4WeightCache::~Q4WeightCache() {
    clear();
    active_weight_cache = previous_;
}

void Q4WeightCache::clear() {
    if (!impl_) return;
    for (const auto& entry : impl_->entries) runtime_free_scratch(entry.allocation);
    impl_->entries.clear();
    impl_->bytes = 0;
}

void Q4WeightCache::get(const ggml_tensor* weight, const int8_t*& values, const float*& scales) {
    values = nullptr;
    scales = nullptr;
#if defined(LOW_MEMORY_DEVICE)
    if (!impl_ || weight->type != GGML_TYPE_Q4_0 ||
        !runtime_has_s8_dot_blocks_32()) return;
    for (const auto& entry : impl_->entries) {
        if (entry.tensor == weight) {
            values = entry.values;
            scales = entry.scales;
            return;
        }
    }
    const size_t count = static_cast<size_t>(ggml_nelements(weight));
    const size_t blocks = count / 32;
    const size_t bytes = count + blocks * sizeof(float) + 15;
    if (bytes > impl_->budget - impl_->bytes) return;
    void* allocation = runtime_alloc_scratch(bytes, ScratchMemoryKind::Psram);
    if (!allocation) return; // Cache is optional; retain the original kernel.
    auto* unpacked = reinterpret_cast<int8_t*>(
        (reinterpret_cast<uintptr_t>(allocation) + 15) & ~uintptr_t(15));
    auto* decoded_scales = reinterpret_cast<float*>(unpacked + count);
    // Decode once into PSRAM using scalar stores. SIMD operands are copied to
    // the existing aligned internal row buffers before invoking PIE assembly.
    for (int64_t row = 0; row < weight->ne[1]; ++row) {
        const auto* source = reinterpret_cast<const PackedQ4Block*>(
            static_cast<const char*>(weight->data) + row * weight->nb[1]);
        for (int64_t block = 0; block < weight->ne[0] / 32; ++block) {
            const size_t index = row * (weight->ne[0] / 32) + block;
            decoded_scales[index] = ggml_fp16_to_fp32(source[block].scale);
            for (int k = 0; k < 16; ++k) {
                unpacked[index * 32 + k] = (source[block].quants[k] & 15) - 8;
                unpacked[index * 32 + k + 16] = (source[block].quants[k] >> 4) - 8;
            }
        }
    }
    impl_->entries.push_back({weight, allocation, unpacked, decoded_scales});
    impl_->bytes += bytes;
    values = unpacked;
    scales = decoded_scales;
#else
    (void)weight;
#endif
}

void profile_reset() { vocode_profile_reset(); }
void profile_log(uint32_t elapsed_ms) { vocode_profile_log(elapsed_ms); }

namespace {
struct ProbeSite {
    std::string name;
    int kernel, stride, padding, dilation;
};
Probe probe_fn = nullptr;
void* probe_user = nullptr;
std::deque<ProbeSite> probe_sites; // stable addresses for graph userdata

// Passes the input through and reports the rows in the channel-major tap
// order of quantized Conv1d weights. At most ~64 rows per call: neighbouring
// audio-rate frames are near duplicates and the caller's covariance costs
// in^2 per row. The odd step and moving phase avoid locking to the hop.
void probe_op(ggml_tensor* dst, int ith, int, void* userdata) {
    if (ith != 0) return;
    static int64_t phase = 0;
    const auto& site = *static_cast<const ProbeSite*>(userdata);
    const ggml_tensor* x = dst->src[0];
    const int64_t frames = x->ne[0], channels = x->ne[1], kernel = site.kernel;
    const int64_t outputs = (frames + 2 * site.padding - site.dilation * (kernel - 1) - 1) / site.stride + 1;
    const int64_t step = outputs / 64 | 1, first = phase++ % step;
    std::vector<float> rows;
    float* out = static_cast<float*>(dst->data);
    for (int64_t batch = 0; batch < x->ne[2]; ++batch) {
        auto at = [&](int64_t frame, int64_t channel) {
            return *reinterpret_cast<const float*>(static_cast<const char*>(x->data) +
                frame * x->nb[0] + channel * x->nb[1] + batch * x->nb[2]);
        };
        for (int64_t c = 0; c < channels; ++c)
            for (int64_t f = 0; f < frames; ++f) *out++ = at(f, c);
        rows.clear();
        for (int64_t t = first; t < outputs; t += step)
            for (int64_t c = 0; c < channels; ++c)
                for (int64_t k = 0; k < kernel; ++k) {
                    const int64_t f = t * site.stride - site.padding + k * site.dilation;
                    rows.push_back(f >= 0 && f < frames ? at(f, c) : 0.0f);
                }
        probe_fn(("x:" + site.name).c_str(), rows.data(), rows.size(), probe_user);
    }
}
} // namespace

void set_probe(Probe probe, void* user) {
    probe_fn = probe;
    probe_user = user;
    if (!probe) probe_sites.clear();
}
bool probing() { return probe_fn != nullptr; }
void report_probe(const std::string& weight_name, const float* rows, size_t count) {
    if (probe_fn) probe_fn(("x:" + weight_name).c_str(), rows, count, probe_user);
}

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
    const VocoderConvEpilogue& epilogue,
    float input_negative_slope
) {
#if !defined(LOW_MEMORY_DEVICE)
    const auto* traits = ggml_get_type_traits_cpu(weight->type);
    if (ggml_is_quantized(weight->type) && input->type == GGML_TYPE_F32 &&
        traits && traits->vec_dot && traits->vec_dot_type == GGML_TYPE_Q8_0 &&
        ggml_get_type_traits_cpu(GGML_TYPE_Q8_0)->from_float &&
        weight->ne[0] >= static_cast<int64_t>(kernel_size) * input->ne[1] &&
        weight->ne[0] % 32 == 0) {
        return quantized_matrix_conv1d(ctx, weight, bias, input, kernel_size,
            stride, padding, dilation, op_data, profile_label, epilogue,
            input_negative_slope);
    }
#endif
    // MCU quantized paths apply LeakyReLU while staging/packing input.
    // Native floating paths retain their existing activation and rounding.
#if defined(LOW_MEMORY_DEVICE)
    const bool fuse_input = ggml_is_quantized(weight->type);
#else
    const bool fuse_input = false;
#endif
    if (input_negative_slope >= 0.0f && !fuse_input) {
        input = ggml_leaky_relu(ctx, input, input_negative_slope, false);
        input_negative_slope = -1.0f;
    }
    if (probe_fn && !ggml_is_quantized(weight->type)) {
        probe_sites.push_back({ggml_get_name(weight), kernel_size, stride, padding, dilation});
        ggml_tensor* args[] = {input};
        input = ggml_custom_4d(ctx, GGML_TYPE_F32, input->ne[0], input->ne[1], input->ne[2], 1,
            args, 1, probe_op, 1, &probe_sites.back());
    }
#if defined(LOW_MEMORY_DEVICE)
    VocoderConvEpilogue finish = epilogue;
    finish.bias = nullptr; // Existing custom Conv1D already applies its bias.
    if ((weight->type == GGML_TYPE_F16 || weight->type == GGML_TYPE_F32) &&
        input->type == GGML_TYPE_F32 && input->nb[0] == sizeof(float)) {
        const int64_t frames = (input->ne[0] + 2 * padding -
            dilation * (kernel_size - 1) - 1) / stride + 1;
        op_data.push_back({profile_label, kernel_size, stride, padding, dilation});
        op_data.back().epilogue = finish;
        ggml_tensor* args[] = {input, weight, bias};
        auto* result = ggml_custom_4d(ctx, GGML_TYPE_F32, frames, weight->ne[2], input->ne[2], 1,
            args, bias ? 3 : 2, sano_float_conv1d_op, GGML_N_TASKS_MAX, &op_data.back());
        conv_epilogue_dependencies(result, finish);
        return result;
    }
    ggml_tensor* result = conv1d_vocoder(
        ctx, weight, bias, input, kernel_size, stride, padding, dilation,
        true, op_data, profile_label);
    if (ggml_is_quantized(weight->type)) {
        op_data.back().epilogue = finish;
        op_data.back().input_negative_slope = input_negative_slope;
        conv_epilogue_dependencies(result, finish);
        if (active_weight_cache)
            active_weight_cache->get(weight, op_data.back().cached_values, op_data.back().cached_scales);
        return result;
    }
    return conv_epilogue_graph(ctx, result, op_data, finish);
#else
    // Keep ggml's matrix kernel, but perform bias/residual/activation in one
    // parallel pass instead of separate cast, add, mul and unary graph nodes.
    auto* result = conv1d_vocoder(ctx, weight, nullptr, input, kernel_size,
        stride, padding, dilation, true, op_data, profile_label);
    VocoderConvEpilogue finish = epilogue;
    finish.bias = bias;
    return conv_epilogue_graph(ctx, result, op_data, finish);
#endif
}

ggml_tensor* conv_transpose1d(
    ggml_context* ctx,
    ggml_tensor* weight,
    ggml_tensor* input,
    int kernel_size,
    int stride,
    int padding,
    std::vector<QuantConvTranspose1dOpData>& op_data,
    const char* profile_label,
    const VocoderConvEpilogue& epilogue
) {
#if defined(LOW_MEMORY_DEVICE)
    if ((weight->type == GGML_TYPE_F16 || weight->type == GGML_TYPE_F32) &&
        input->type == GGML_TYPE_F32 && input->nb[0] == sizeof(float)) {
        const int64_t frames = (input->ne[0] - 1) * stride + kernel_size - 2 * padding;
        op_data.push_back({profile_label, kernel_size, stride, padding});
        op_data.back().epilogue = epilogue;
        ggml_tensor* args[] = {input, weight};
        auto* result = ggml_custom_4d(ctx, GGML_TYPE_F32, frames, weight->ne[1], input->ne[2], 1,
            args, 2, sano_float_transpose_op, GGML_N_TASKS_MAX, &op_data.back());
        conv_epilogue_dependencies(result, epilogue);
        return result;
    }
#endif
    ggml_tensor* result = quant_or_f16_conv_transpose_1d(
        ctx, weight, input, kernel_size, stride, padding, op_data,
        profile_label);
    if (ggml_is_quantized(weight->type)) {
        op_data.back().epilogue = epilogue;
        conv_epilogue_dependencies(result, epilogue);
#if defined(LOW_MEMORY_DEVICE)
        if (active_weight_cache)
            active_weight_cache->get(weight, op_data.back().cached_values, op_data.back().cached_scales);
#endif
        return result;
    }
    return conv_epilogue_graph(ctx, result, op_data, epilogue);
}

ggml_tensor* add_channel_bias(
    ggml_context* ctx,
    ggml_tensor* input,
    ggml_tensor* bias
) {
    return ::inflect::add_channel_bias(ctx, input, bias);
}

} // namespace packed_conv

// ═════════════════════════════════════════════════════════════════════════
// Construction
// ═════════════════════════════════════════════════════════════════════════

VocoderModel::VocoderModel(const VocoderConfig& config) : config_(config) {
    const int n_ups = config.upsample_rates.size();
    const int n_res_per_up = config.resblock_kernel_sizes.size();
    weights_.resblocks.resize(n_ups * n_res_per_up);
    weights_.ups_w.resize(n_ups);
    weights_.ups_b.resize(n_ups);
    weights_.up_acts_alpha.resize(n_ups);
}

VocoderModel::~VocoderModel() {
    // ModelLoader owns the weight context; this class only keeps tensor pointers.
}

int VocoderModel::total_upsample() const {
    int total = 1;
    for (int r : config_.upsample_rates) total *= r;
    return total;
}

// ═════════════════════════════════════════════════════════════════════════
// Weight norm folding
// ═════════════════════════════════════════════════════════════════════════

void VocoderModel::fold_weight_norm(
    ggml_tensor* dst,
    ggml_tensor* weight_v,
    ggml_tensor* weight_g,
    int dim0, int dim1, int dim2,
    bool is_transpose
) {
    // For Conv1d:
    //   weight_v: [K, in, out], weight_g: [1, 1, out]
    //   folded[o] = v[:, :, o] * (g[0,0,o] / ||v[:, :, o]||)
    //
    // For ConvTranspose1d:
    //   weight_v: [K, in, out], weight_g: [1, in, 1]
    //   folded[i] = v[:, i, :] * (g[0,i,0] / ||v[:, i, :]||)

    float* v_data = (float*)weight_v->data;
    float* g_data = (float*)weight_g->data;
    float* d_data = (float*)dst->data;

    if (!is_transpose) {
        // Conv1d: normalize per output channel
        int out_ch = dim2;
        int elements_per_out = dim0 * dim1; // K * in
        for (int o = 0; o < out_ch; o++) {
            float norm = 0.0f;
            for (int e = 0; e < elements_per_out; e++) {
                float val = v_data[o * elements_per_out + e];
                norm += val * val;
            }
            norm = std::sqrt(norm) + 1e-8f;
            float scale = g_data[o] / norm;
            for (int e = 0; e < elements_per_out; e++) {
                d_data[o * elements_per_out + e] =
                    v_data[o * elements_per_out + e] * scale;
            }
        }
    } else {
        // ConvTranspose1d: normalize per input channel
        int in_ch = dim1;
        int out_ch = dim2;
        for (int i = 0; i < in_ch; i++) {
            float norm = 0.0f;
            for (int k = 0; k < dim0; k++) {
                for (int o = 0; o < out_ch; o++) {
                    float val = v_data[k * in_ch * out_ch + i * out_ch + o];
                    norm += val * val;
                }
            }
            norm = std::sqrt(norm) + 1e-8f;
            float scale = g_data[i] / norm;
            for (int k = 0; k < dim0; k++) {
                for (int o = 0; o < out_ch; o++) {
                    int idx = k * in_ch * out_ch + i * out_ch + o;
                    d_data[idx] = v_data[idx] * scale;
                }
            }
        }
    }
}

// ═════════════════════════════════════════════════════════════════════════
// Weight loading
// ═════════════════════════════════════════════════════════════════════════

bool VocoderModel::load(ModelLoader& loader) {
    const int n_ups = config_.upsample_rates.size();
    const int n_res = config_.resblock_kernel_sizes.size();
    bool ok = true;

    auto get = [&](const std::string& name) -> ggml_tensor* {
        if (loader.has_tensor(name)) {
            return loader.get_tensor(name);
        }
        static const std::string prefix = "generator.";
        if (name.rfind(prefix, 0) == 0) {
            std::string stripped = name.substr(prefix.size());
            if (loader.has_tensor(stripped)) {
                return loader.get_tensor(stripped);
            }
        }
        fprintf(stderr, "[VocoderModel] Required tensor not found: %s\n", name.c_str());
        ok = false;
        return nullptr;
    };
    auto maybe = [&](const std::string& name) -> ggml_tensor* {
        if (loader.has_tensor(name)) return loader.get_tensor(name);
        return nullptr;
    };
    const std::string root = config_.tensor_prefix.empty()
                                 ? std::string()
                                 : config_.tensor_prefix + ".";

    // ── Conv pre ────────────────────────────────────────────────────
    // Converter folds weight_norm, so runtime expects plain *.weight tensors.
    {
        weights_.conv_pre_w = get(root + "conv_pre.weight");
        weights_.conv_pre_b = config_.optional_biases
                                  ? maybe(root + "conv_pre.bias")
                                  : get(root + "conv_pre.bias");
    }

    // ── Upsampling layers ───────────────────────────────────────────
    for (int i = 0; i < n_ups; i++) {
        std::string prefix = root + "ups." + std::to_string(i);
        weights_.ups_w[i] = get(prefix + ".weight");
        weights_.ups_b[i] = config_.optional_biases
                                ? maybe(prefix + ".bias")
                                : get(prefix + ".bias");

        if (config_.activation == "snake") {
            std::string act_prefix = root + "up_acts." + std::to_string(i);
            weights_.up_acts_alpha[i] = get(act_prefix + ".log_alpha");
        }
    }

    // ── Residual blocks ─────────────────────────────────────────────
    for (int i = 0; i < n_ups; i++) {
        for (int j = 0; j < n_res; j++) {
            int rb_idx = i * n_res + j;
            auto& rb = weights_.resblocks[rb_idx];

            for (int c = 0; c < 3; c++) {
                // convs1: dilated conv, weight [K, out, out]
                std::string p1 = root + "resblocks." + std::to_string(rb_idx) +
                    ".convs1." + std::to_string(c);
                rb.convs1_w.push_back(get(p1 + ".weight"));
                rb.convs1_b.push_back(config_.optional_biases
                                         ? maybe(p1 + ".bias")
                                         : get(p1 + ".bias"));

                // convs2: dilation=1 conv, weight [K, out, out]
                std::string p2 = root + "resblocks." + std::to_string(rb_idx) +
                    ".convs2." + std::to_string(c);
                rb.convs2_w.push_back(get(p2 + ".weight"));
                rb.convs2_b.push_back(config_.optional_biases
                                         ? maybe(p2 + ".bias")
                                         : get(p2 + ".bias"));

                if (config_.activation == "snake") {
                    rb.acts1_alpha.push_back(get(
                        root + "resblocks." + std::to_string(rb_idx) +
                        ".acts1." + std::to_string(c) + ".log_alpha"));
                    rb.acts2_alpha.push_back(get(
                        root + "resblocks." + std::to_string(rb_idx) +
                        ".acts2." + std::to_string(c) + ".log_alpha"));
                } else {
                    rb.acts1_alpha.push_back(nullptr);
                    rb.acts2_alpha.push_back(nullptr);
                }
            }
        }
    }

    // ── Post layers ─────────────────────────────────────────────────
    {
        weights_.conv_post_w = get(root + "conv_post.weight");
        weights_.conv_post_b = config_.optional_biases
                                   ? maybe(root + "conv_post.bias")
                                   : get(root + "conv_post.bias");
        if (config_.activation == "snake") {
            weights_.post_act_alpha = get(root + "post_act.log_alpha");
        }
    }

    if (!ok) {
        fprintf(stderr, "[VocoderModel] Incomplete vocoder GGUF; regenerate with folded weight tensors.\n");
        return false;
    }

    wctx_ = loader.ctx();
    return true;
}

#if defined(LOW_MEMORY_DEVICE)
bool VocoderModel::load_pre_stage(ModelLoader& loader) {
    const std::string root =
        config_.tensor_prefix.empty()
            ? std::string()
            : config_.tensor_prefix + ".";
    weights_.conv_pre_w =
        loader.get_tensor(root + "conv_pre.weight");
    weights_.conv_pre_b =
        loader.has_tensor(root + "conv_pre.bias")
            ? loader.get_tensor(root + "conv_pre.bias")
            : nullptr;
    wctx_ = loader.ctx();
    return weights_.conv_pre_w != nullptr;
}

bool VocoderModel::load_upsample_stage(
    ModelLoader& loader,
    int stage
) {
    const int n_ups =
        static_cast<int>(config_.upsample_rates.size());
    const int n_res =
        static_cast<int>(config_.resblock_kernel_sizes.size());
    if (stage < 0 || stage >= n_ups) {
        return false;
    }

    const std::string root =
        config_.tensor_prefix.empty()
            ? std::string()
            : config_.tensor_prefix + ".";
    const std::string up =
        root + "ups." + std::to_string(stage);
    weights_.ups_w[stage] =
        loader.get_tensor(up + ".weight");
    weights_.ups_b[stage] =
        loader.has_tensor(up + ".bias")
            ? loader.get_tensor(up + ".bias")
            : nullptr;
    bool ok = weights_.ups_w[stage] != nullptr;

    for (int branch = 0; branch < n_res; ++branch) {
        const int rb_index = stage * n_res + branch;
        ResBlockWeights& rb = weights_.resblocks[rb_index];
        rb = {};
        for (int depth = 0; depth < 3; ++depth) {
            const std::string base =
                root + "resblocks." + std::to_string(rb_index);
            const std::string conv1 =
                base + ".convs1." + std::to_string(depth);
            const std::string conv2 =
                base + ".convs2." + std::to_string(depth);
            ggml_tensor* conv1_weight =
                loader.get_tensor(conv1 + ".weight");
            ggml_tensor* conv2_weight =
                loader.get_tensor(conv2 + ".weight");
            rb.convs1_w.push_back(conv1_weight);
            rb.convs1_b.push_back(
                loader.has_tensor(conv1 + ".bias")
                    ? loader.get_tensor(conv1 + ".bias")
                    : nullptr);
            rb.convs2_w.push_back(conv2_weight);
            rb.convs2_b.push_back(
                loader.has_tensor(conv2 + ".bias")
                    ? loader.get_tensor(conv2 + ".bias")
                    : nullptr);
            rb.acts1_alpha.push_back(nullptr);
            rb.acts2_alpha.push_back(nullptr);
            ok = ok && conv1_weight != nullptr &&
                 conv2_weight != nullptr;
        }
    }
    wctx_ = loader.ctx();
    return ok;
}

bool VocoderModel::load_post_stage(ModelLoader& loader) {
    const std::string root =
        config_.tensor_prefix.empty()
            ? std::string()
            : config_.tensor_prefix + ".";
    weights_.conv_post_w =
        loader.get_tensor(root + "conv_post.weight");
    weights_.conv_post_b =
        loader.has_tensor(root + "conv_post.bias")
            ? loader.get_tensor(root + "conv_post.bias")
            : nullptr;
    wctx_ = loader.ctx();
    return weights_.conv_post_w != nullptr;
}
#endif

// ═════════════════════════════════════════════════════════════════════════
// Snake activation: x + sin²(α·x) / α
// ═════════════════════════════════════════════════════════════════════════

static void snake_activation_op(ggml_tensor* dst, int ith, int nth, void*) {
    const ggml_tensor* input = dst->src[0];
    const ggml_tensor* alpha = dst->src[1];
    constexpr int strip = 128;
    const int64_t strips = (dst->ne[0] + strip - 1) / strip;
    const int64_t jobs = strips * dst->ne[1] * dst->ne[2];
    for (int64_t job = jobs * ith / nth; job < jobs * (ith + 1) / nth; ++job) {
        const int64_t time = job % strips * strip;
        const int64_t channel = job / strips % dst->ne[1];
        const int64_t batch = job / strips / dst->ne[1];
        const int count = static_cast<int>(std::min<int64_t>(strip, dst->ne[0] - time));
        const float a = tensor_get_f32(alpha, 0, channel);
        const char* source = static_cast<const char*>(input->data) +
            time * input->nb[0] + channel * input->nb[1] + batch * input->nb[2];
        auto* output = reinterpret_cast<float*>(static_cast<char*>(dst->data) +
            time * dst->nb[0] + channel * dst->nb[1] + batch * dst->nb[2]);
        for (int t = 0; t < count; ++t, source += input->nb[0]) {
            const float x = *reinterpret_cast<const float*>(source);
            const float sine = ::sinf(a * x);
            // Preserve the rounding points of the original square and divide
            // nodes while eliminating their utterance-sized intermediates.
            volatile float square = sine * sine;
            volatile float term = square / a;
            output[t] = x + term;
        }
#if defined(LOW_MEMORY_DEVICE)
        runtime_cooperate();
#endif
    }
}

// Inflect's historical bias selection differs between quantized host graphs
// and MCU graphs. Keep that selection, and retain native floating convolution
// rounding on the MCU, while sharing Sano's packed kernels and epilogues.
static ggml_tensor* inflect_conv1d(
    ggml_context* ctx, ggml_tensor* weight, ggml_tensor* bias, ggml_tensor* input,
    int kernel, int stride, int padding, int dilation, bool optional_biases,
    std::vector<VocoderQuantConv1dOpData>& ops, const char* label,
    const VocoderConvEpilogue& epilogue = {}, float input_negative_slope = -1.0f) {
#if defined(LOW_MEMORY_DEVICE)
    if (!ggml_is_quantized(weight->type)) {
        if (input_negative_slope >= 0.0f)
            input = ggml_leaky_relu(ctx, input, input_negative_slope, false);
        auto* result = conv1d_vocoder(ctx, weight, bias, input, kernel, stride,
            padding, dilation, optional_biases, ops, label);
        return conv_epilogue_graph(ctx, result, ops, epilogue);
    }
#else
    if (ggml_is_quantized(weight->type) && !optional_biases) bias = nullptr;
#endif
    return packed_conv::conv1d(ctx, weight, bias, input, kernel, stride,
        padding, dilation, ops, label, epilogue, input_negative_slope);
}

static ggml_tensor* inflect_conv_transpose1d(
    ggml_context* ctx, ggml_tensor* weight, ggml_tensor* input,
    int kernel, int stride, int padding,
    std::vector<QuantConvTranspose1dOpData>& ops, const char* label,
    const VocoderConvEpilogue& epilogue) {
#if defined(LOW_MEMORY_DEVICE)
    if (!ggml_is_quantized(weight->type)) {
        auto* result = quant_or_f16_conv_transpose_1d(
            ctx, weight, input, kernel, stride, padding, ops, label);
        return conv_epilogue_graph(ctx, result, ops, epilogue);
    }
#endif
    return packed_conv::conv_transpose1d(
        ctx, weight, input, kernel, stride, padding, ops, label, epilogue);
}

ggml_tensor* VocoderModel::snake(
    ggml_context* gctx,
    ggml_tensor* x,
    ggml_tensor* log_alpha
) {
    // α = exp(log_alpha), clamped to [1e-4, 100]
    ggml_tensor* alpha = ggml_exp(gctx, log_alpha);
    // Clamp: use min/max ops
    alpha = ggml_clamp(gctx, alpha, 1e-4f, 100.0f);
    alpha = channel_param_3d(gctx, alpha);

    // Keep GGML's exp/clamp for the small channel parameters. Fuse the five
    // large-tensor operations into one parallel pass, without a scratch cache.
    ggml_tensor* args[] = {x, alpha};
    return ggml_custom_4d(gctx, GGML_TYPE_F32,
        x->ne[0], x->ne[1], x->ne[2], x->ne[3], args, 2,
        snake_activation_op, GGML_N_TASKS_MAX, nullptr);
}

// ═════════════════════════════════════════════════════════════════════════
// ResBlock1
// ═════════════════════════════════════════════════════════════════════════

ggml_tensor* VocoderModel::build_resblock(
    ggml_context* gctx,
    ggml_tensor* x,   // [T, ch, 1] — GGML conv1d input layout
    const ResBlockWeights& w,
    int kernel_size,
    int max_depth,
    const VocoderConvEpilogue& epilogue
) {
    // ResBlock1:
    //   for each (c1, c2, a1, a2) in zip(convs1, convs2, acts1, acts2):
    //     y = a1(x) → c1(y) → a2(y) → c2(y) → x = x + y

    const int depth = std::max(1, std::min(3, max_depth));
    for (int i = 0; i < depth; i++) {
        int K = kernel_size;
        int dilation = config_.resblock_dilation_sizes[i % config_.resblock_dilation_sizes.size()][i];
        int pad1 = (K * dilation - dilation) / 2;
        int pad2 = (K - 1) / 2; // dilation=1 for convs2

        // a1(x)
        const bool use_snake = config_.activation == "snake";
        ggml_tensor* y = use_snake
                             ? snake(gctx, x, w.acts1_alpha[i])
                             : x;
        // c1(y) — dilated conv
        y = inflect_conv1d(gctx, w.convs1_w[i], w.convs1_b[i],
                           y, K, 1, pad1, dilation,
                           config_.optional_biases,
                           quant_conv1d_ops_, "resblock.convs1",
                           {}, use_snake ? -1.0f : 0.1f);

        // a2(y)
        y = use_snake
                ? snake(gctx, y, w.acts2_alpha[i])
                : y;
        // c2(y) — dilation=1 conv
        VocoderConvEpilogue finish = i + 1 == depth ? epilogue : VocoderConvEpilogue{};
        finish.residual = x;
        y = inflect_conv1d(gctx, w.convs2_w[i], w.convs2_b[i],
                           y, K, 1, pad2, 1,
                           config_.optional_biases,
                           quant_conv1d_ops_, "resblock.convs2",
                           finish, use_snake ? -1.0f : 0.1f);
        x = y;
    }
    return x;
}

// ═════════════════════════════════════════════════════════════════════════
// Vocoder graph
// ═════════════════════════════════════════════════════════════════════════

ggml_cgraph* VocoderModel::build_vocoder_graph(
    ggml_context* gctx,
    ggml_tensor* mel  // [n_mels, n_frames, 1]
) {
    const int n_ups = config_.upsample_rates.size();
    const int n_res = config_.resblock_kernel_sizes.size();
    const int active_res = std::min(n_res, 3);
    const int active_depth = 3;
    const int init_ch = config_.upsample_initial_channel;
    (void)init_ch;

    fprintf(stderr,
            "[VocoderModel] resblocks=%d/%d depth=%d/3 "
            "residual_convs=%d/%d im2col=%d"
#if defined(LOW_MEMORY_DEVICE)
            " packed_quant_dot=%d s8_dot=%d"
#endif
            "\n",
            active_res,
            n_res,
            active_depth,
            n_ups * active_res * active_depth * 2,
            n_ups * n_res * 3 * 2,
            1
#if defined(LOW_MEMORY_DEVICE)
            , 1
            , runtime_has_s8_dot_blocks_32() ? 1 : 0
#endif
    );

    const bool capture_debug = !debug_dump_dir().empty();
    std::vector<ggml_tensor*> debug_outputs;
    auto capture = [&](const std::string& name, ggml_tensor* t) {
        if (!capture_debug) return;
        ggml_tensor* out = ggml_cpy(gctx, t, ggml_dup_tensor(gctx, t));
        ggml_set_name(out, name.c_str());
        ggml_set_output(out);
        debug_outputs.push_back(out);
    };

    ggml_cgraph* graph = ggml_new_graph_custom(gctx, 1536, false);

    // ── Conv pre ────────────────────────────────────────────────────
    // GGML conv_1d expects input [T, in_ch, B] and weight [K, in_ch, out_ch]
    // Our mel is [n_mels, n_frames, 1] → need to permute to [n_frames, n_mels, 1]
    ggml_tensor* x = ggml_permute(gctx, mel, 1, 0, 2, 3); // [n_frames, n_mels, 1]
    x = ggml_cont(gctx, x);

    x = inflect_conv1d(gctx, weights_.conv_pre_w, weights_.conv_pre_b,
                       x, 7, 1, 3, 1,
                       config_.optional_biases,
                       quant_conv1d_ops_, "conv_pre");
    capture("vocoder_conv_pre", x);

    // ── Upsampling + ResBlocks ──────────────────────────────────────
    for (int i = 0; i < n_ups; i++) {
        int rate = config_.upsample_rates[i];
        int K = config_.upsample_kernel_sizes[i];
        int pad = (K - rate) / 2;

        x = config_.activation == "snake"
                ? snake(gctx, x, weights_.up_acts_alpha[i])
                : ggml_leaky_relu(gctx, x, 0.1f, false);

        // Transposed conv: upsampling
        // ggml_conv_transpose_1d(ctx, kernel, input, stride, padding, dilation)
        // This GGML revision only supports p0=0 and d0=1 for conv_transpose_1d.
        VocoderConvEpilogue up_finish;
        up_finish.bias = config_.optional_biases ? weights_.ups_b[i] : nullptr;
        x = inflect_conv_transpose1d(gctx, weights_.ups_w[i], x, K, rate, pad,
                                    quant_conv_transpose_ops_, "upsample", up_finish);
        capture("vocoder_upsample_" + std::to_string(i), x);

        // Residual blocks (sum and average)
        ggml_tensor* xs = nullptr;
        for (int j = 0; j < active_res; j++) {
            int rb_idx = i * n_res + j;
            int rb_kernel = config_.resblock_kernel_sizes[j];
            VocoderConvEpilogue bank_finish;
            if (!capture_debug) {
                bank_finish.accumulation = xs;
                if (j + 1 == active_res) bank_finish.output_scale = 1.0f / active_res;
            }
            ggml_tensor* rb_out = build_resblock(gctx, x, weights_.resblocks[rb_idx],
                rb_kernel, active_depth, bank_finish);
            capture("vocoder_resblock_" + std::to_string(i) + "_" + std::to_string(j), rb_out);
            if (j == 0 || !capture_debug) {
                xs = rb_out;
            } else {
                xs = ggml_add(gctx, xs, rb_out);
            }
            // Expanding only the last bank would run the banks backwards and
            // hold the intermediates of each until the first one's sum exists.
            ggml_build_forward_expand(graph, xs);
        }
        x = capture_debug ? ggml_scale(gctx, xs, 1.0f / active_res) : xs;
        capture("vocoder_resblock_avg_" + std::to_string(i), x);
    }

    // ── Post ────────────────────────────────────────────────────────
    const bool use_snake = config_.activation == "snake";
    if (use_snake) x = snake(gctx, x, weights_.post_act_alpha);
    else if (capture_debug) x = ggml_leaky_relu(gctx, x, 0.01f, false);
    capture("vocoder_post_activation", x);
    VocoderConvEpilogue post_finish;
    if (!capture_debug) post_finish.activation = VocoderActivation::Tanh;
    x = inflect_conv1d(gctx, weights_.conv_post_w, weights_.conv_post_b,
                       x, 7, 1, 3, 1,
                       config_.optional_biases,
                       quant_conv1d_ops_, "conv_post", post_finish,
                       !use_snake && !capture_debug ? 0.01f : -1.0f);
    capture("vocoder_conv_post", x);
    if (capture_debug) x = ggml_tanh(gctx, x);
    capture("vocoder_tanh", x);

    // ── Build graph ─────────────────────────────────────────────────
    for (ggml_tensor* out : debug_outputs) {
        ggml_build_forward_expand(graph, out);
    }
    ggml_set_name(x, "audio");
    ggml_set_output(x);
    ggml_build_forward_expand(graph, x);

    return graph;
}

#if defined(LOW_MEMORY_DEVICE)
// A vector that does not fit aborts the device, and some firmware builds have
// no exceptions to catch, so large ones are checked first.
static bool vector_fits(size_t values, const char* label) {
    void* volatile probe = std::malloc(values * sizeof(float)); // volatile: not optimized out
    const bool fits = probe != nullptr;
    std::free(probe);
    if (!fits) {
        std::fprintf(stderr, "[VocoderModel] staged %s: no memory for %zu values\n", label, values);
    }
    return fits;
}

static std::vector<float> execute_vocoder_stage_graph(
    ggml_context* gctx,
    ggml_cgraph* graph,
    ggml_tensor* input,
    const float* input_data,
    size_t input_bytes,
    std::vector<float>* consumed_input,
    ggml_tensor* output,
    ggml_backend_t backend,
    const char* label,
    bool log_completion
) {
    const uint32_t started_at = now_ms();
    ggml_gallocr_t allocr =
        ggml_gallocr_new(
            ggml_backend_get_default_buffer_type(backend));
    if (!reserve_and_alloc_graph(allocr, graph)) {
        ggml_gallocr_free(allocr);
        return {};
    }
    mem_trace_graph(label, gctx, allocr);
    mem_trace_top_graph_tensors(label, graph);
    ggml_backend_tensor_set(
        input, input_data, 0, input_bytes);
    if (consumed_input != nullptr) {
        std::vector<float>().swap(*consumed_input);
        mem_release_to_os();
    }
    const ggml_status status =
        ggml_backend_graph_compute(backend, graph);
    if (status != GGML_STATUS_SUCCESS) {
        std::fprintf(
            stderr,
            "[VocoderModel] staged %s computation failed\n",
            label);
        ggml_gallocr_free(allocr);
        return {};
    }

    if (!vector_fits(static_cast<size_t>(ggml_nelements(output)), label)) {
        ggml_gallocr_free(allocr);
        return {};
    }
    std::vector<float> result(
        static_cast<size_t>(ggml_nelements(output)));
    ggml_backend_tensor_get(
        output,
        result.data(),
        0,
        ggml_nbytes(output));
    ggml_gallocr_free(allocr);
    mem_release_to_os();
    if (log_completion) {
        std::fprintf(
            stderr,
            "[VocoderModel] staged %s complete "
            "values=%zu elapsed_ms=%u\n",
            label,
            result.size(),
            static_cast<unsigned>(now_ms() - started_at));
    }
    return result;
}

static ggml_context* new_vocoder_stage_context() {
    struct ggml_init_params params = {
        .mem_size = 96 * 1024,
        .mem_buffer = nullptr,
        .no_alloc = true,
    };
    return ggml_init(params);
}

std::vector<float> VocoderModel::run_pre_stage(
    const std::vector<float>& mel,
    int n_mels,
    int n_frames,
    ggml_backend_t backend
) {
    if (weights_.conv_pre_w == nullptr ||
        n_mels <= 0 || n_frames <= 0 ||
        mel.size() !=
            static_cast<size_t>(n_mels) * n_frames) {
        return {};
    }
    ggml_context* gctx = new_vocoder_stage_context();
    if (gctx == nullptr) {
        return {};
    }
    quant_conv1d_ops_.clear();
    quant_conv1d_ops_.reserve(1);
    quant_conv_transpose_ops_.clear();

    ggml_tensor* input = ggml_new_tensor_3d(
        gctx, GGML_TYPE_F32, n_mels, n_frames, 1);
    ggml_tensor* x =
        ggml_cont(gctx, ggml_permute(
            gctx, input, 1, 0, 2, 3));
    x = inflect_conv1d(
        gctx,
        weights_.conv_pre_w,
        weights_.conv_pre_b,
        x,
        7,
        1,
        3,
        1,
        config_.optional_biases,
        quant_conv1d_ops_,
        "conv_pre");
    ggml_set_name(x, "vocoder_staged_pre");
    ggml_set_output(x);
    ggml_cgraph* graph =
        ggml_new_graph_custom(gctx, 128, false);
    ggml_build_forward_expand(graph, x);
    std::vector<float> output =
        execute_vocoder_stage_graph(
            gctx,
            graph,
            input,
            mel.data(),
            mel.size() * sizeof(float),
            nullptr,
            x,
            backend,
            "pre",
            true);
    ggml_free(gctx);
    mem_release_to_os();
    return output;
}

// Only one window shape is retained. Free its graph before changing the
// member op-data vectors or releasing the current stage's weights.
struct VocoderWindowGraph {
    ggml_context* ctx = nullptr;
    ggml_gallocr_t allocator = nullptr;
    ggml_cgraph* graph = nullptr;
    ggml_tensor* input = nullptr;
    ggml_tensor* output = nullptr;
    ~VocoderWindowGraph() { clear(); }
    void clear() {
        if (allocator) ggml_gallocr_free(allocator);
        if (ctx) ggml_free(ctx);
        ctx = nullptr;
        allocator = nullptr;
        graph = nullptr;
        input = output = nullptr;
    }
};

ggml_cgraph* VocoderModel::build_upsample_stage_graph(
    ggml_context* ctx, ggml_tensor* input, int stage, ggml_tensor*& output
) {
    constexpr int active_depth = 3;
    const int n_res = static_cast<int>(config_.resblock_kernel_sizes.size());
    const int active_res = std::min(n_res, 3);
    if (active_res == 0) return nullptr;
    quant_conv1d_ops_.clear();
    quant_conv1d_ops_.reserve(static_cast<size_t>(active_res) * active_depth * 2);
    quant_conv_transpose_ops_.clear();
    quant_conv_transpose_ops_.reserve(1);

    ggml_set_input(input);
    ggml_tensor* x = ggml_leaky_relu(ctx, input, 0.1f, true);
    const int rate = config_.upsample_rates[stage];
    const int kernel = config_.upsample_kernel_sizes[stage];
    VocoderConvEpilogue up_finish;
    up_finish.bias = config_.optional_biases ? weights_.ups_b[stage] : nullptr;
    x = inflect_conv_transpose1d(ctx, weights_.ups_w[stage], x, kernel, rate,
        (kernel - rate) / 2, quant_conv_transpose_ops_, "upsample", up_finish);

    ggml_cgraph* graph = ggml_new_graph_custom(ctx, 512, false);
    ggml_tensor* sum = nullptr;
    for (int branch = 0; branch < active_res; ++branch) {
        VocoderConvEpilogue finish;
        finish.accumulation = sum;
        if (branch + 1 == active_res) finish.output_scale = 1.0f / active_res;
        sum = build_resblock(ctx, x, weights_.resblocks[stage * n_res + branch],
            config_.resblock_kernel_sizes[branch], active_depth, finish);
        ggml_build_forward_expand(graph, sum); // branch by branch, as in build_vocoder_graph
    }
    output = sum;
    ggml_set_name(output, "vocoder_staged_upsample");
    ggml_set_output(output);
    return graph;
}

// Input frames a stage needs on each side of a core so that its output is exact
// for the core and output_halo more frames.
int VocoderModel::upsample_halo(int stage, int output_halo) const {
    int radius = 0;
    const int n_res = static_cast<int>(config_.resblock_kernel_sizes.size());
    for (int branch = 0; branch < std::min(n_res, 3); ++branch) {
        const int kernel = config_.resblock_kernel_sizes[branch];
        int branch_radius = 0;
        for (int depth = 0; depth < 3; ++depth) {
            const auto& dilations = config_.resblock_dilation_sizes[
                depth % config_.resblock_dilation_sizes.size()];
            branch_radius += ((kernel - 1) / 2) * (dilations[depth] + 1);
        }
        radius = std::max(radius, branch_radius);
    }
    const int rate = config_.upsample_rates[stage];
    const int kernel = config_.upsample_kernel_sizes[stage];
    return (output_halo + radius + kernel + rate - 1) / rate + 1;
}

std::vector<float> VocoderModel::run_upsample_stage(
    std::vector<float>& input_data,
    int input_frames,
    int stage,
    ggml_backend_t backend
) {
    const int n_ups = static_cast<int>(config_.upsample_rates.size());
    if (stage < 0 || stage >= n_ups || input_frames <= 0) return {};
    const int input_channels = config_.upsample_initial_channel >> stage;
    const int output_channels = config_.upsample_initial_channel >> (stage + 1);
    if (input_channels <= 0 || output_channels <= 0 || !weights_.ups_w[stage] ||
        input_data.size() != static_cast<size_t>(input_frames) * input_channels) return {};

    int full_stage_limit = 48;
    for (int prior = 0; prior < stage; ++prior)
        full_stage_limit *= config_.upsample_rates[prior];
    if (input_frames <= full_stage_limit) {
        // Preserve the full-stage path's early release of its consumed input.
        return run_upsample_stage_once(input_data, input_frames, stage, backend, true);
    }

    static constexpr int core_frames[] = {32, 64, 128, 256};
    const int core = core_frames[std::min(stage, 3)];
    const int rate = config_.upsample_rates[stage];
    const int input_halo = upsample_halo(stage, 0);
    const int output_frames = input_frames * rate;
    const std::string label = "upsample_" + std::to_string(stage);
    const size_t output_values = static_cast<size_t>(output_frames) * output_channels;
    if (!vector_fits(output_values, label.c_str())) return {};
    std::vector<float> output(output_values);
    VocoderWindowGraph window;
    const uint32_t started_at = now_ms();
    int chunk_count = 0;
    for (int core_start = 0; core_start < input_frames;) {
        runtime_cooperate();
        if (runtime_cancelled()) return {};
        int core_end = core_start + std::min(core, input_frames - core_start);
        const int input_start = std::max(0, core_start - input_halo);
        const int input_end = core_end + std::min(input_halo, input_frames - core_end);
        // Once a window sees the real right boundary, its trailing samples
        // are valid too; consume them without constructing a redundant tail.
        if (input_end == input_frames) core_end = input_frames;
        const int chunk_frames = input_end - input_start;
        if (!window.ctx || window.input->ne[0] != chunk_frames) {
            window.clear();
            window.ctx = new_vocoder_stage_context();
            if (!window.ctx) return {};
            window.input = ggml_new_tensor_3d(window.ctx, GGML_TYPE_F32,
                chunk_frames, input_channels, 1);
            window.graph = build_upsample_stage_graph(
                window.ctx, window.input, stage, window.output);
            if (!window.graph) return {};
            window.allocator = ggml_gallocr_new(ggml_backend_get_default_buffer_type(backend));
            if (!window.allocator || !reserve_and_alloc_graph(window.allocator, window.graph)) return {};
            mem_trace_graph(label.c_str(), window.ctx, window.allocator);
            mem_trace_top_graph_tensors(label.c_str(), window.graph);
            if (window.output->ne[0] != static_cast<int64_t>(chunk_frames) * rate ||
                window.output->ne[1] != output_channels ||
                window.output->type != GGML_TYPE_F32 || !ggml_is_contiguous(window.output)) return {};
        }
        // Copy the channel slices directly into the reusable graph input.
        for (int channel = 0; channel < input_channels; ++channel) {
            ggml_backend_tensor_set(window.input,
                input_data.data() + static_cast<size_t>(channel) * input_frames + input_start,
                channel * window.input->nb[1], chunk_frames * sizeof(float));
        }
        const ggml_status status = ggml_backend_graph_compute(backend, window.graph);
        if (status != GGML_STATUS_SUCCESS) {
            std::fprintf(stderr, "[VocoderModel] staged %s stopped: %s\n",
                label.c_str(), ggml_status_to_string(status));
            return {};
        }
        const int keep_start = (core_start - input_start) * rate;
        const int keep_frames = (core_end - core_start) * rate;
        for (int channel = 0; channel < output_channels; ++channel) {
            ggml_backend_tensor_get(window.output,
                output.data() + static_cast<size_t>(channel) * output_frames + core_start * rate,
                channel * window.output->nb[1] + keep_start * sizeof(float),
                keep_frames * sizeof(float));
        }
        core_start = core_end;
        ++chunk_count;
    }
    window.clear();
    std::vector<float>().swap(input_data);
    mem_release_to_os();
    std::fprintf(stderr,
        "[VocoderModel] staged upsample_%d complete values=%zu chunks=%d elapsed_ms=%u\n",
        stage, output.size(), chunk_count, static_cast<unsigned>(now_ms() - started_at));
    return output;
}

std::vector<float> VocoderModel::run_upsample_stage_once(
    std::vector<float>& input_data,
    int input_frames,
    int stage,
    ggml_backend_t backend,
    bool log_completion
) {
    const int n_ups = static_cast<int>(config_.upsample_rates.size());
    if (stage < 0 || stage >= n_ups || input_frames <= 0) return {};
    const int input_channels = config_.upsample_initial_channel >> stage;
    const int output_channels = config_.upsample_initial_channel >> (stage + 1);
    if (input_channels <= 0 || output_channels <= 0 || !weights_.ups_w[stage] ||
        input_data.size() != static_cast<size_t>(input_frames) * input_channels) return {};
    ggml_context* ctx = new_vocoder_stage_context();
    if (!ctx) return {};
    ggml_tensor* input = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, input_frames, input_channels, 1);
    ggml_tensor* output = nullptr;
    ggml_cgraph* graph = build_upsample_stage_graph(ctx, input, stage, output);
    if (!graph) {
        ggml_free(ctx);
        return {};
    }
    const float* source = input_data.data();
    const size_t source_bytes = input_data.size() * sizeof(float);
    std::vector<float> result = execute_vocoder_stage_graph(
        ctx, graph, input, source, source_bytes, &input_data, output, backend,
        ("upsample_" + std::to_string(stage)).c_str(), log_completion);
    ggml_free(ctx);
    mem_release_to_os();
    return result;
}

std::vector<float> VocoderModel::run_post_stage(
    std::vector<float>& input_data,
    int n_frames,
    ggml_backend_t backend
) {
    const int n_ups =
        static_cast<int>(config_.upsample_rates.size());
    const int channels =
        config_.upsample_initial_channel >> n_ups;
    if (weights_.conv_post_w == nullptr ||
        n_frames <= 0 || channels <= 0 ||
        input_data.size() !=
            static_cast<size_t>(n_frames) * channels) {
        return {};
    }

    ggml_context* gctx = new_vocoder_stage_context();
    if (gctx == nullptr) {
        return {};
    }
    quant_conv1d_ops_.clear();
    quant_conv1d_ops_.reserve(1);
    quant_conv_transpose_ops_.clear();

    ggml_tensor* input = ggml_new_tensor_3d(
        gctx, GGML_TYPE_F32, n_frames, channels, 1);
    ggml_tensor* x =
        ggml_leaky_relu(gctx, input, 0.01f, true);
    VocoderConvEpilogue finish;
    const bool fused_tanh = ggml_is_quantized(weights_.conv_post_w->type);
    if (fused_tanh) finish.activation = VocoderActivation::Tanh;
    x = inflect_conv1d(
        gctx,
        weights_.conv_post_w,
        weights_.conv_post_b,
        x,
        7,
        1,
        3,
        1,
        config_.optional_biases,
        quant_conv1d_ops_,
        "conv_post",
        finish);
    // The native floating convolution cannot fuse its epilogue. Preserve the
    // staged path's in-place tanh instead of allocating another audio tensor.
    if (!fused_tanh) x = ggml_tanh_inplace(gctx, x);
    ggml_set_name(x, "vocoder_staged_audio");
    ggml_set_output(x);
    ggml_cgraph* graph =
        ggml_new_graph_custom(gctx, 128, false);
    ggml_build_forward_expand(graph, x);

    const float* source = input_data.data();
    const size_t source_bytes =
        input_data.size() * sizeof(float);
    std::vector<float> output =
        execute_vocoder_stage_graph(
            gctx,
            graph,
            input,
            source,
            source_bytes,
            &input_data,
            x,
            backend,
            "post",
            true);
    ggml_free(gctx);
    mem_release_to_os();
    return output;
}

// Decodes in two levels, so that peak memory does not grow with the utterance:
// - Segments of latent frames run conv_pre and stage 0, whose weights are most
//   of the decoder. The weights are read again for each segment.
// - Windows of stage 0's output run the later stages and conv_post, whose
//   weights are small enough to stay loaded together. Their full outputs are
//   not: each stage would need 3.4 MB for 1.8 s of Inflect-Micro audio.
// Both carry a halo covering the receptive field, so the seams are exact.
bool VocoderModel::vocode_staged(
    const std::string& model_path,
    const std::vector<float>& mel,
    int n_mels,
    int n_frames,
    ggml_backend_t backend,
    AudioCallback callback
) {
    if (model_path.empty() || !backend || !callback ||
        n_mels != config_.num_mels ||
        n_frames <= 0 ||
        mel.size() !=
            static_cast<size_t>(n_mels) * n_frames) {
        return false;
    }
    ModelLoader loader;
    if (!loader.open(model_path)) return false;
    loader.drop_metadata();

    constexpr int segment_frames = 192;
    constexpr int conv_radius = 3; // conv_pre and conv_post, k=7
    const int n_ups = static_cast<int>(config_.upsample_rates.size());
    int late_halo = conv_radius;
    for (int stage = n_ups - 1; stage > 0; --stage) late_halo = upsample_halo(stage, late_halo);
    const int halo = upsample_halo(0, late_halo) + conv_radius;

    for (int start = 0; start < n_frames;) {
        int end = std::min(n_frames, start + segment_frames);
        const int input_start = std::max(0, start - halo);
        const int input_end = std::min(n_frames, end + halo);
        if (input_end == n_frames) end = n_frames; // the tail is exact too
        std::vector<float> slice; // only when the utterance is split
        if (input_end - input_start < n_frames) {
            slice.assign(mel.begin() + static_cast<size_t>(input_start) * n_mels,
                         mel.begin() + static_cast<size_t>(input_end) * n_mels);
        }
        if (!decode_segment(loader, slice.empty() ? mel : slice, input_end - input_start,
                            start - input_start, end - input_start,
                            late_halo, backend, callback)) return false;
        start = end;
    }
    runtime_trace_heap("v2 staged decode complete");
    return true;
}

// Emits the audio of latent frames [keep_start, keep_end).
bool VocoderModel::decode_segment(
    ModelLoader& loader,
    const std::vector<float>& latent,
    int n_frames,
    int keep_start,
    int keep_end,
    int late_halo,
    ggml_backend_t backend,
    const AudioCallback& callback
) {
    const std::string root =
        config_.tensor_prefix.empty() ? std::string() : config_.tensor_prefix + ".";
    const int n_ups = static_cast<int>(config_.upsample_rates.size());
    const int n_res = static_cast<int>(config_.resblock_kernel_sizes.size());
    const auto add_stage = [&](std::vector<std::string>& prefixes, int stage) {
        prefixes.push_back(root + "ups." + std::to_string(stage) + ".");
        for (int branch = 0; branch < n_res; ++branch) {
            prefixes.push_back(root + "resblocks." +
                               std::to_string(stage * n_res + branch) + ".");
        }
    };

    if (!loader.select({root + "conv_pre."}) || !load_pre_stage(loader)) return false;
    std::vector<float> current = run_pre_stage(latent, config_.num_mels, n_frames, backend);
    if (current.empty()) return false;

    std::vector<std::string> prefixes;
    add_stage(prefixes, 0);
    if (!loader.select(prefixes) || !load_upsample_stage(loader, 0)) return false;
    current = run_upsample_stage(current, n_frames, 0, backend);
    loader.release_selected();
    mem_release_to_os();
    runtime_trace_heap("v2 staged upsample 0 released");
    if (current.empty()) return false;

    prefixes = {root + "conv_post."};
    for (int stage = 1; stage < n_ups; ++stage) add_stage(prefixes, stage);
    if (!loader.select(prefixes) || !load_post_stage(loader)) return false;
    for (int stage = 1; stage < n_ups; ++stage) {
        if (!load_upsample_stage(loader, stage)) return false;
    }

    const int rate = config_.upsample_rates[0];
    const int frames = n_frames * rate;
    const int channels = config_.upsample_initial_channel >> 1;
    const int samples_per_frame = total_upsample() / rate;
    constexpr int core = 128;
    const int last = keep_end * rate;
    std::vector<float> window;
    for (int start = keep_start * rate; start < last;) {
        runtime_cooperate();
        if (runtime_cancelled()) return false;
        int end = std::min(last, start + core);
        const int input_start = std::max(0, start - late_halo);
        const int input_end = std::min(frames, end + late_halo);
        if (input_end == frames) end = last;
        int window_frames = input_end - input_start;
        if (!vector_fits(static_cast<size_t>(window_frames) * channels, "window")) return false;
        window.resize(static_cast<size_t>(window_frames) * channels);
        for (int channel = 0; channel < channels; ++channel) {
            std::copy_n(current.data() + static_cast<size_t>(channel) * frames + input_start,
                        window_frames,
                        window.data() + static_cast<size_t>(channel) * window_frames);
        }
        for (int stage = 1; stage < n_ups; ++stage) {
            window = run_upsample_stage(window, window_frames, stage, backend);
            if (window.empty()) return false;
            window_frames *= config_.upsample_rates[stage];
        }
        const std::vector<float> audio = run_post_stage(window, window_frames, backend);
        if (audio.empty()) return false;
        callback(audio.data() + static_cast<size_t>(start - input_start) * samples_per_frame,
                 static_cast<size_t>(end - start) * samples_per_frame);
        start = end;
    }
    loader.release_selected();
    mem_release_to_os();
    return true;
}
#endif

// ═════════════════════════════════════════════════════════════════════════
// Full vocoding
// ═════════════════════════════════════════════════════════════════════════

std::vector<float> VocoderModel::vocode(
    const std::vector<float>& mel,
    int n_mels,
    int n_frames,
    ggml_backend_t backend
) {
    const uint32_t start_ms = now_ms();
    uint32_t stage_ms = start_ms;
    fprintf(stderr, "[VocoderModel] vocode begin frames=%d mels=%d samples_est=%d\n",
            n_frames, n_mels, n_frames * total_upsample());

    // Create graph context
#if defined(LOW_MEMORY_DEVICE)
    // The largest graph (F16 weights) takes 390 KB with 64-bit pointers.
    size_t gctx_size = (sizeof(void*) == 4 ? 288 : 480) * 1024;
#else
    size_t gctx_size = 1024 * 1024;
#endif
    struct ggml_init_params gparams = {
        .mem_size   = gctx_size,
        .mem_buffer = nullptr,
        .no_alloc   = true,
    };
    ggml_context* gctx = ggml_init(gparams);
    mem_trace_rss("vocoder ctx init");
    mem_trace_heap("vocoder ctx init");

    // Create input tensor
    ggml_tensor* mel_t = ggml_new_tensor_3d(gctx, GGML_TYPE_F32, n_mels, n_frames, 1);

    // Build graph
    quant_conv1d_ops_.clear();
    // All custom nodes retain pointers into this vector. Reserve for the
    // executed branches/depth, independently of the dilation-table shape.
    const size_t n_conv1d_ops = 2 + config_.upsample_rates.size() *
        std::min<size_t>(config_.resblock_kernel_sizes.size(), 3) * 3 * 2;
    quant_conv1d_ops_.reserve(n_conv1d_ops);
    quant_conv_transpose_ops_.clear();
    quant_conv_transpose_ops_.reserve(config_.upsample_rates.size());
    ggml_cgraph* graph = build_vocoder_graph(gctx, mel_t);
    mem_trace_rss("vocoder graph built");
    mem_trace_heap("vocoder graph built");
    fprintf(stderr, "[VocoderModel] graph built stage_ms=%u total_ms=%u\n",
            (unsigned)(now_ms() - stage_ms),
            (unsigned)(now_ms() - start_ms));
    stage_ms = now_ms();

    // Allocate
    ggml_gallocr_t allocr = ggml_gallocr_new(ggml_backend_get_default_buffer_type(backend));
    if (!reserve_and_alloc_graph(allocr, graph)) {
        ggml_gallocr_free(allocr);
        ggml_free(gctx);
        return {};
    }
    mem_trace_graph("vocoder", gctx, allocr);
    mem_trace_top_graph_tensors("vocoder", graph);
    mem_trace_rss("vocoder allocated");
    mem_trace_heap("vocoder allocated");
    fprintf(stderr, "[VocoderModel] allocated stage_ms=%u total_ms=%u\n",
            (unsigned)(now_ms() - stage_ms),
            (unsigned)(now_ms() - start_ms));
    stage_ms = now_ms();

    // Set input
    ggml_backend_tensor_set(mel_t, mel.data(), 0, n_mels * n_frames * sizeof(float));
    mem_trace_rss("vocoder input copied");
    mem_trace_heap("vocoder input copied");
    fprintf(stderr, "[VocoderModel] input copied stage_ms=%u total_ms=%u\n",
            (unsigned)(now_ms() - stage_ms),
            (unsigned)(now_ms() - start_ms));
    stage_ms = now_ms();

    // Compute
    vocode_profile_reset();
    ggml_status status = ggml_backend_graph_compute(backend, graph);
    const uint32_t compute_elapsed_ms = now_ms() - stage_ms;
    if (status != GGML_STATUS_SUCCESS) {
        fprintf(stderr, "[VocoderModel] Graph computation stopped: %s\n",
                ggml_status_to_string(status));
        ggml_gallocr_free(allocr);
        ggml_free(gctx);
        return {};
    }
    mem_trace_rss("vocoder computed");
    mem_trace_heap("vocoder computed");
    fprintf(stderr, "[VocoderModel] computed stage_ms=%u total_ms=%u\n",
            (unsigned)compute_elapsed_ms,
            (unsigned)(now_ms() - start_ms));
    vocode_profile_log(compute_elapsed_ms);
    stage_ms = now_ms();

    const std::string dump_dir = debug_dump_dir();
    if (!dump_dir.empty()) {
        ensure_debug_dir(dump_dir);
        std::vector<std::string> dump_names = {"vocoder_conv_pre"};
        for (int i = 0; i < (int)config_.upsample_rates.size(); i++) {
            dump_names.push_back("vocoder_upsample_" + std::to_string(i));
            for (int j = 0; j < (int)config_.resblock_kernel_sizes.size(); j++) {
                dump_names.push_back("vocoder_resblock_" + std::to_string(i) + "_" + std::to_string(j));
            }
            dump_names.push_back("vocoder_resblock_avg_" + std::to_string(i));
        }
        dump_names.push_back("vocoder_post_activation");
        dump_names.push_back("vocoder_conv_post");
        dump_names.push_back("vocoder_tanh");

        for (const std::string& name : dump_names) {
            ggml_tensor* t = ggml_get_tensor(gctx, name.c_str());
            if (!t) continue;
            if (t->type != GGML_TYPE_F32 || t->ne[2] != 1) {
                fprintf(stderr, "[VocoderModel] Skipping debug dump for non-F32 tensor %s\n", name.c_str());
                continue;
            }
            const int T = (int)t->ne[0];
            const int C = (int)t->ne[1];
            std::vector<float> data(ggml_nelements(t));
            ggml_backend_tensor_get(t, data.data(), 0, data.size() * sizeof(float));
            debug_save_f32(
                dump_dir,
                name,
                debug_transpose_time_channel(data, T, C),
                "[" + std::to_string(C) + "," + std::to_string(T) + "]"
            );
        }
    }

    // Extract audio
    ggml_tensor* audio_t = ggml_get_tensor(gctx, "audio");
    if (!audio_t) {
        fprintf(stderr, "[VocoderModel] Failed to locate named vocoder output\n");
        std::abort();
    }
    std::vector<float> audio(ggml_nelements(audio_t));
    ggml_backend_tensor_get(audio_t, audio.data(), 0, ggml_nbytes(audio_t));
    mem_trace_rss("vocoder audio copied");
    mem_trace_heap("vocoder audio copied");
    fprintf(stderr, "[VocoderModel] audio copied samples=%zu stage_ms=%u total_ms=%u\n",
            audio.size(),
            (unsigned)(now_ms() - stage_ms),
            (unsigned)(now_ms() - start_ms));
    stage_ms = now_ms();

    // Cleanup
    ggml_gallocr_free(allocr);
    mem_release_to_os();
    mem_trace_rss("vocoder allocator freed");
    mem_trace_heap("vocoder allocator freed");
    ggml_free(gctx);
    mem_release_to_os();
    mem_trace_rss("vocoder context freed");
    mem_trace_heap("vocoder context freed");
    fprintf(stderr, "[VocoderModel] vocode complete stage_ms=%u total_ms=%u\n",
            (unsigned)(now_ms() - stage_ms),
            (unsigned)(now_ms() - start_ms));

    return audio;
}

// ═════════════════════════════════════════════════════════════════════════
// Chunked vocoding (for MCU: overlap-discard strategy)
// ═════════════════════════════════════════════════════════════════════════

void VocoderModel::vocode_streaming(
    const std::vector<float>& mel,
    int n_mels,
    int n_frames,
    int chunk_frames,
    ggml_backend_t backend,
    AudioCallback callback
) {
    const bool legacy_v1_chunking =
        config_.activation == "snake" &&
        config_.tensor_prefix == "generator";

#if defined(LOW_MEMORY_DEVICE)
    constexpr int kLowMemoryMaxChunkFrames = 96;
    constexpr int kV1LowMemoryMinChunkFrames = 24;
    constexpr int kV2LowMemoryMinChunkFrames = 1;
    constexpr int low_memory_max_chunk_frames =
        kLowMemoryMaxChunkFrames;
    if (chunk_frames <= 0) {
        chunk_frames = low_memory_max_chunk_frames;
    }
    if (chunk_frames > low_memory_max_chunk_frames) {
        chunk_frames = low_memory_max_chunk_frames;
    }
    if (legacy_v1_chunking && n_frames > kLowMemoryMaxChunkFrames) {
        chunk_frames = kLowMemoryMaxChunkFrames;
    } else {
        const int minimum = legacy_v1_chunking
                                ? kV1LowMemoryMinChunkFrames
                                : kV2LowMemoryMinChunkFrames;
        if (chunk_frames > 0 && chunk_frames < minimum) {
            chunk_frames = minimum;
        }
    }
    fprintf(stderr,
            "[VocoderModel] low-memory chunk policy frames=%d "
            "chunk_frames=%d max_chunk_frames=%d\n",
            n_frames, chunk_frames, low_memory_max_chunk_frames);
#endif

#if defined(LOW_MEMORY_DEVICE)
    if (!legacy_v1_chunking &&
        chunk_frames > 0 &&
        chunk_frames < n_frames &&
        n_frames <= kLowMemoryMaxChunkFrames) {
        fprintf(
            stderr,
            "[VocoderModel] trying full short utterance "
            "frames=%d\n",
            n_frames);
        auto audio = vocode(
            mel, n_mels, n_frames, backend);
        if (!audio.empty()) {
            callback(audio.data(), audio.size());
            return;
        }
        if (runtime_cancelled()) {
            return;
        }
        fprintf(
            stderr,
            "[VocoderModel] full short utterance did not fit; "
            "using chunk_frames=%d\n",
            chunk_frames);
    }
#endif

    if (chunk_frames <= 0 || chunk_frames >= n_frames) {
        // No chunking — vocode everything at once
        auto audio = vocode(mel, n_mels, n_frames, backend);
        callback(audio.data(), audio.size());
        return;
    }

    if (legacy_v1_chunking) {
        int overlap = 64;
#if defined(LOW_MEMORY_DEVICE)
        overlap = 4;
#endif
        if (chunk_frames <= overlap) {
            auto audio = vocode(mel, n_mels, n_frames, backend);
            callback(audio.data(), audio.size());
            return;
        }
        int hop = chunk_frames - overlap;
        const int upsample = total_upsample();
        std::vector<float> mel_chunk;
        mel_chunk.reserve(n_mels * chunk_frames);
        std::vector<float> audio_chunk;
        std::vector<float> pending_tail;
        std::vector<float> blended;

        int chunk_index = 0;
        for (int start = 0; start < n_frames; start += hop) {
            if (runtime_cancelled()) {
                return;
            }
            const uint32_t chunk_start_ms = now_ms();
            const int end = std::min(start + chunk_frames, n_frames);
            const int chunk_len = end - start;
            fprintf(stderr,
                    "[VocoderModel] chunk %d begin mel_start=%d frames=%d\n",
                    chunk_index, start, chunk_len);

            mel_chunk.resize(n_mels * chunk_len);
            for (int m = 0; m < n_mels; m++) {
                for (int t = 0; t < chunk_len; t++) {
                    mel_chunk[m + n_mels * t] =
                        mel[m + n_mels * (start + t)];
                }
            }

            audio_chunk = vocode(
                mel_chunk, n_mels, chunk_len, backend);
            if (runtime_cancelled()) {
                return;
            }
            if (audio_chunk.empty()) {
                // The graph did not fit: retry this chunk at half the size,
                // as V2 does, while chunks still outlast their overlap.
                if (chunk_frames / 2 <= overlap) {
                    fprintf(stderr, "[VocoderModel] V1 vocoder allocation "
                                    "failed at minimum chunk size\n");
                    return;
                }
                chunk_frames /= 2;
                hop = chunk_frames - overlap;
                start -= hop; // the loop's += hop redoes this chunk
                fprintf(stderr, "[VocoderModel] retrying V1 vocoder "
                                "chunk_frames=%d\n", chunk_frames);
                continue;
            }
            const int discard_start =
                start > 0 ? overlap * upsample / 2 : 0;
            const int discard_end =
                end < n_frames ? overlap * upsample / 2 : 0;
            const int out_start = discard_start;
            const int out_end =
                static_cast<int>(audio_chunk.size()) - discard_end;

            if (out_end > out_start) {
                const int out_len = out_end - out_start;
                int blended_len = 0;
                if (!pending_tail.empty()) {
                    blended_len = std::min<int>(
                        pending_tail.size(), out_len);
                    blended.resize(blended_len);
                    for (int i = 0; i < blended_len; ++i) {
                        const float amount =
                            static_cast<float>(i + 1) /
                            static_cast<float>(blended_len + 1);
                        blended[i] =
                            pending_tail[i] * (1.0f - amount) +
                            audio_chunk[out_start + i] * amount;
                    }
                    callback(blended.data(), blended.size());
                }
                if (out_len > blended_len) {
                    callback(
                        audio_chunk.data() + out_start + blended_len,
                        out_len - blended_len);
                }
            } else if (!pending_tail.empty() && end >= n_frames) {
                callback(pending_tail.data(), pending_tail.size());
                pending_tail.clear();
            }

            if (discard_end > 0) {
                pending_tail.assign(
                    audio_chunk.begin() + out_end, audio_chunk.end());
            } else {
                pending_tail.clear();
            }
            fprintf(stderr,
                    "[VocoderModel] chunk %d done elapsed_ms=%u\n",
                    chunk_index,
                    static_cast<unsigned>(now_ms() - chunk_start_ms));
            ++chunk_index;
            if (end >= n_frames) break;
        }
        return;
    }

    // Receptive-field-derived latent halo for the v2 HiFi-GAN topology.
    // Back-propagating one output core through conv_post(k=7), the three
    // ResBlock1 pairs at each stage (max k=11, d=1/3/5), transposed
    // convolutions (8/8/2/2), and conv_pre(k=7) reaches at most 14 latent
    // frames beyond either edge. Decode core+halo and emit the core once;
    // no overlap blending or cumulative sample shift is needed.
    constexpr int halo_left_frames = 14;
    constexpr int halo_right_frames = 13;
    int upsample = total_upsample();
    std::vector<float> mel_chunk;
    mel_chunk.reserve(
        static_cast<size_t>(n_mels) *
        (chunk_frames + halo_left_frames + halo_right_frames));
    std::vector<float> audio_chunk;

    int chunk_index = 0;
#if defined(LOW_MEMORY_DEVICE)
    int core_start = 0;
    while (core_start < n_frames) {
#else
    for (int core_start = 0; core_start < n_frames;
         core_start += chunk_frames) {
#endif
        const uint32_t chunk_start_ms = now_ms();
        const int core_end = std::min(core_start + chunk_frames, n_frames);
        const int input_start =
            std::max(0, core_start - halo_left_frames);
        const int input_end =
            std::min(n_frames, core_end + halo_right_frames);
        const int input_frames = input_end - input_start;
        fprintf(stderr,
                "[VocoderModel] chunk %d begin core=[%d,%d) input=[%d,%d)\n",
                chunk_index, core_start, core_end, input_start, input_end);

        mel_chunk.resize(static_cast<size_t>(n_mels) * input_frames);
        for (int m = 0; m < n_mels; m++) {
            for (int t = 0; t < input_frames; t++) {
                mel_chunk[m + n_mels * t] =
                    mel[m + n_mels * (input_start + t)];
            }
        }

        audio_chunk = vocode(
            mel_chunk, n_mels, input_frames, backend);
#if defined(LOW_MEMORY_DEVICE)
        if (audio_chunk.empty()) {
            if (runtime_cancelled()) {
                return;
            }
            if (chunk_frames <= 1) {
                std::fprintf(
                    stderr,
                    "[VocoderModel] V2 decoder allocation failed at "
                    "minimum chunk size\n");
                return;
            }
            chunk_frames = std::max(1, chunk_frames / 2);
            std::fprintf(
                stderr,
                "[VocoderModel] retrying V2 decoder core=%d "
                "chunk_frames=%d\n",
                core_start, chunk_frames);
            continue;
        }
#endif
        const size_t keep_start =
            static_cast<size_t>(core_start - input_start) * upsample;
        const size_t keep_count =
            static_cast<size_t>(core_end - core_start) * upsample;
        if (keep_start + keep_count > audio_chunk.size()) {
            std::fprintf(stderr,
                         "[VocoderModel] haloed chunk output is too short\n");
            return;
        }
        callback(audio_chunk.data() + keep_start, keep_count);
        fprintf(stderr, "[VocoderModel] chunk %d done elapsed_ms=%u\n",
                chunk_index,
                (unsigned)(now_ms() - chunk_start_ms));
        chunk_index++;
#if defined(LOW_MEMORY_DEVICE)
        core_start = core_end;
#endif
    }
}

} // namespace inflect
