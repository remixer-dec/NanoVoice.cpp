#pragma once

#include "inflect-nano.h"
#include "inference_runtime.h"
#include "../ggml/include/ggml-cpu.h"

#include <algorithm>
#include <cstdio>
#include <limits>
#include <type_traits>
#include <utility>

namespace inflect {

using SanoThreadpoolScope = InferenceThreadpoolScope;

// Large activations must not depend on the platform's default new/malloc
// routing. Allocation failure is recoverable, including on exceptionless MCUs.
class SanoBuffer {
public:
    SanoBuffer() = default;
    ~SanoBuffer() { runtime_free_scratch(data_); }
    SanoBuffer(const SanoBuffer&) = delete;
    SanoBuffer& operator=(const SanoBuffer&) = delete;
    SanoBuffer(SanoBuffer&& other) noexcept { swap(other); }
    SanoBuffer& operator=(SanoBuffer&& other) noexcept {
        SanoBuffer moved(std::move(other));
        swap(moved);
        return *this;
    }
    bool allocate(size_t count) {
        SanoBuffer next;
        if (count > std::numeric_limits<size_t>::max() / sizeof(float)) return false;
        if (count) {
            next.data_ = static_cast<float*>(runtime_alloc_scratch(
                count * sizeof(float), ScratchMemoryKind::Psram));
            if (!next.data_) {
                std::fprintf(stderr, "[SanoMemory] allocation failed bytes=%zu\n",
                             count * sizeof(float));
                runtime_trace_heap("sano allocation failed");
                return false;
            }
        }
        next.size_ = count;
        swap(next);
        return true;
    }
    float* data() { return data_; }
    const float* data() const { return data_; }
    size_t size() const { return size_; }
    bool empty() const { return size_ == 0; }
    void copy_to(float* destination, size_t offset, size_t count) const {
        std::copy_n(data_ + offset, count, destination);
    }
private:
    void swap(SanoBuffer& other) noexcept {
        std::swap(data_, other.data_);
        std::swap(size_, other.size_);
    }
    float* data_ = nullptr;
    size_t size_ = 0;
};

// A graph result is borrowed until the next execution or graph destruction.
// The tiler copies only its valid core before either can happen, avoiding an
// allocation and a full halo-inclusive readback for every window.
struct SanoGraphOutput {
    ggml_tensor* tensor = nullptr;
    size_t size() const {
        return tensor ? static_cast<size_t>(ggml_nelements(tensor)) : 0;
    }
    void copy_to(float* destination, size_t offset, size_t count) const {
        ggml_backend_tensor_get(tensor, destination, offset * sizeof(float),
                                count * sizeof(float));
    }
};

// Keep only [output_begin, output_end) in output-frame units. Graphs still see
// the dependency halo in the supplied input; cropping never zero-pads a core.
// Clip at input boundaries, whose original padding is needed at sentence ends.
template<class Run>
SanoBuffer sano_run_tiled(const float* input, int frames, int in_channels,
                          int out_channels, int rate, int core, int halo,
                          const char* label, Run run,
                          int output_begin = 0, int output_end = -1) {
    const uint32_t started = runtime_now_ms();
    SanoBuffer output;
    if (!input || frames <= 0 || out_channels <= 0 || rate <= 0 || core <= 0 ||
        halo < 0 || frames > std::numeric_limits<int>::max() / rate) {
        return {};
    }
    if (output_end < 0) output_end = frames * rate;
    if (output_begin < 0 || output_end <= output_begin || output_end > frames * rate)
        return {};
    const int output_frames = output_end - output_begin;
    if (!output.allocate(static_cast<size_t>(output_frames) * out_channels)) {
        return {};
    }
    const int limit = output_end / rate + (output_end % rate != 0);
    int chunks = 0;
    uint32_t last_report = started;
    for (int start = output_begin / rate; start < limit;) {
#if defined(INFLECT_LOW_MEMORY)
        runtime_cooperate();
#endif
        if (runtime_cancelled()) return {};
        int end = start + std::min(core, limit - start);
        const int left = std::max(0, start - halo);
        const int right = end + std::min(halo, frames - end);
        // The graph already sees the true right boundary. Its remaining halo
        // outputs are valid, so keep them instead of recomputing a tiny tail.
        // Do not enlarge the graph or shorten the left dependency halo.
        if (right == frames) end = limit;
        auto tile = [&]() {
            if constexpr (std::is_invocable_v<Run, const float*, int, int, int, int>) {
                const int next_left = end < limit ? std::max(0, end - halo) : -1;
                return run(input, frames, left, right - left, next_left);
            } else {
                return run(input, frames, left, right - left);
            }
        }();
        const int tile_frames = (right - left) * rate;
        if (tile.size() != static_cast<size_t>(tile_frames) * out_channels) return {};
        const int copy_begin = std::max(output_begin, start * rate);
        const int copy_end = std::min(output_end, end * rate);
        for (int channel = 0; channel < out_channels; ++channel) {
            tile.copy_to(
                output.data() + static_cast<size_t>(channel) * output_frames +
                    copy_begin - output_begin,
                static_cast<size_t>(channel) * tile_frames + copy_begin - left * rate,
                copy_end - copy_begin);
        }
        start = end;
        ++chunks;
        const uint32_t now = runtime_now_ms();
        if (now - last_report >= 1000) {
            std::fprintf(stderr, "[SanoProgress] %s frames=%d/%d elapsed_ms=%u\n",
                         label, start, limit, static_cast<unsigned>(now - started));
            last_report = now;
        }
    }
    std::fprintf(stderr,
                 "[SanoStage] %s frames=%d channels=%d->%d chunks=%d "
                 "core=%d halo=%d kept_frames=%d output_bytes=%zu elapsed_ms=%u\n",
                 label, frames, in_channels, out_channels, chunks, core, halo,
                 output_frames, output.size() * sizeof(float),
                 static_cast<unsigned>(runtime_now_ms() - started));
    return output;
}

} // namespace inflect
