#pragma once

#include "inflect-nano.h"
#include "vocoder_model.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <cstdio>
#include <cstring>

#ifndef INFLECT_SANO_CHUNK_REUSE
#define INFLECT_SANO_CHUNK_REUSE 1
#endif
#ifndef INFLECT_SANO_CHUNK_CACHE_BYTES
#define INFLECT_SANO_CHUNK_CACHE_BYTES (256 * 1024)
#endif

namespace inflect {

// Immutable read bank and disjoint write bank for one convolution. Workers
// copy only the time positions they own, after those positions are complete.
struct VocoderConv1dReuse {
    const float* read = nullptr;
    float* write = nullptr;
    int64_t read_first = 0, read_last = 0, read_stride = 0, read_offset = 0;
    int64_t write_first = 0, write_last = 0;
    std::atomic<bool> packed_failed{false};

    void reset() {
        read = nullptr;
        write = nullptr;
        read_first = read_last = read_stride = read_offset = 0;
        write_first = write_last = 0;
        packed_failed.store(false, std::memory_order_relaxed);
    }
    void restore(ggml_tensor* dst, int64_t first, int64_t last) const {
        if (!read || first >= last) return;
        for (int64_t c = 0; c < dst->ne[1]; ++c) {
            auto* target = static_cast<char*>(dst->data) + c * dst->nb[1] + first * sizeof(float);
            std::memcpy(target, read + c * read_stride + read_offset + first - read_first,
                        static_cast<size_t>(last - first) * sizeof(float));
        }
    }
    void capture(const ggml_tensor* dst, int64_t first, int64_t last) const {
        if (!write) return;
        first = std::max(first, write_first);
        last = std::min(last, write_last);
        if (first >= last) return;
        const int64_t stride = write_last - write_first;
        for (int64_t c = 0; c < dst->ne[1]; ++c) {
            const auto* source = static_cast<const char*>(dst->data) + c * dst->nb[1] + first * sizeof(float);
            std::memcpy(write + c * stride + first - write_first, source,
                        static_cast<size_t>(last - first) * sizeof(float));
        }
    }
};

// Six residual convolutions at most. Storage is stage-local, PSRAM-only, and
// independent of utterance length. Neither graph outputs nor SRAM are retained.
class SanoChunkReuse {
public:
    SanoChunkReuse(bool enabled, int channels, int rate, int halo,
                   const std::array<int, 6>& radii, int count)
        : enabled_(enabled), channels_(channels), rate_(rate), halo_(halo),
          radii_(radii), count_(count) {}
    ~SanoChunkReuse() { runtime_free_scratch(storage_); }
    SanoChunkReuse(const SanoChunkReuse&) = delete;
    SanoChunkReuse& operator=(const SanoChunkReuse&) = delete;

    void prepare(std::vector<VocoderQuantConv1dOpData>& ops,
                 int full_frames, int offset, int frames, int next_offset) {
        for (auto& op : ops) op.reuse = nullptr;
        for (auto& plan : plans_) plan.reset();
        current_ = {};
        reused_values_ = saved_values_ = 0;
        if (!enabled_ || count_ <= 0 || count_ > 6 ||
            ops.size() != static_cast<size_t>(count_)) return;
        if (!initialized_ && !initialize(ops)) return;
        const int64_t origin = static_cast<int64_t>(offset) * rate_;
        const int64_t end = static_cast<int64_t>(offset + frames) * rate_;
        for (int i = 0; i < count_; ++i) {
            if (!ops[i].sano_reuse_eligible || capacity_[i] == 0) continue;
            const int64_t safe_first = origin + (offset == 0 ? 0 : radii_[i]);
            const int64_t safe_last = end - (offset + frames == full_frames ? 0 : radii_[i]);
            auto& plan = plans_[i];
            const auto& old = previous_[i];
            const int64_t first = std::max(safe_first, old.first);
            const int64_t last = std::min(safe_last, old.first + old.frames);
            if (old.frames > 0 && first < last) {
                plan.read = storage_ + read_bank_ * bank_floats_ + offsets_[i];
                plan.read_first = first - origin;
                plan.read_last = last - origin;
                plan.read_offset = first - old.first;
                plan.read_stride = old.frames;
                reused_values_ += static_cast<uint64_t>(last - first) * channels_;
            }
            if (next_offset >= 0) {
                const int64_t next_first = static_cast<int64_t>(next_offset) * rate_ +
                    (next_offset == 0 ? 0 : radii_[i]);
                const int64_t save_first = std::max(safe_first, next_first);
                const int64_t save_last = std::min(safe_last, save_first + capacity_[i]);
                if (save_first < save_last) {
                    current_[i] = {save_first, save_last - save_first};
                    plan.write = storage_ + (1 - read_bank_) * bank_floats_ + offsets_[i];
                    plan.write_first = save_first - origin;
                    plan.write_last = save_last - origin;
                    saved_values_ += static_cast<uint64_t>(save_last - save_first) * channels_;
                }
            }
            if (plan.read || plan.write) ops[i].reuse = &plan;
        }
    }

    bool failed() const {
        for (const auto& plan : plans_)
            if (plan.packed_failed.load(std::memory_order_relaxed)) return true;
        return false;
    }
    void commit() {
        if (!storage_) return;
        previous_ = current_;
        read_bank_ = 1 - read_bank_;
        std::fprintf(stderr, "[SanoReuse] cache_bytes=%zu reused_values=%llu saved_values=%llu\n",
            bank_floats_ * 2 * sizeof(float),
            static_cast<unsigned long long>(reused_values_),
            static_cast<unsigned long long>(saved_values_));
    }
    void disable(std::vector<VocoderQuantConv1dOpData>& ops) {
        for (auto& op : ops) op.reuse = nullptr;
        enabled_ = false;
        runtime_free_scratch(storage_);
        storage_ = nullptr;
        previous_ = {};
        current_ = {};
    }

private:
    struct Entry { int64_t first = 0, frames = 0; };
    bool initialize(const std::vector<VocoderQuantConv1dOpData>& ops) {
        initialized_ = true;
        const size_t budget_floats = static_cast<size_t>(INFLECT_SANO_CHUNK_CACHE_BYTES) /
            (2 * sizeof(float));
        uint64_t wanted = 0;
        for (int i = 0; i < count_; ++i) {
            if (ops[i].sano_reuse_eligible) {
                capacity_[i] = std::max<int64_t>(0,
                    2LL * halo_ * rate_ - 2LL * radii_[i]);
                wanted += static_cast<uint64_t>(capacity_[i]) * channels_;
            }
        }
        if (!wanted || !budget_floats) { enabled_ = false; return false; }
        for (int i = 0; i < count_; ++i) {
            if (wanted > budget_floats)
                capacity_[i] = static_cast<uint64_t>(capacity_[i]) * budget_floats / wanted;
            offsets_[i] = bank_floats_;
            bank_floats_ += static_cast<size_t>(capacity_[i]) * channels_;
        }
        if (!bank_floats_) { enabled_ = false; return false; }
        storage_ = static_cast<float*>(runtime_alloc_scratch(
            bank_floats_ * 2 * sizeof(float), ScratchMemoryKind::Psram));
        if (!storage_) {
            enabled_ = false;
            std::fprintf(stderr, "[SanoReuse] cache unavailable; using normal chunks\n");
        }
        return storage_ != nullptr;
    }
    bool enabled_ = false, initialized_ = false;
    int channels_, rate_, halo_;
    std::array<int, 6> radii_;
    int count_, read_bank_ = 0;
    float* storage_ = nullptr;
    size_t bank_floats_ = 0;
    std::array<int64_t, 6> capacity_{};
    std::array<size_t, 6> offsets_{};
    std::array<Entry, 6> previous_{}, current_{};
    std::array<VocoderConv1dReuse, 6> plans_;
    uint64_t reused_values_ = 0, saved_values_ = 0;
};

} // namespace inflect
