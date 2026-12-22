#include "sano_piper_decoder.h"
#include "parallel.h"
#include "sano_conv.h"
#include <algorithm>
#include <cmath>
#include <functional>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>

#if defined(ESP_PLATFORM)
#pragma GCC optimize("O2")
#endif
namespace inflect {
namespace {
constexpr int kBankKernels[3] = {3, 5, 7}, kBankDilations1[3] = {1, 2, 3}, kBankDilations2[3] = {2, 6, 12};
constexpr float kSlope = 0.1f, kPostSlope = 0.01f;
constexpr int kLatentBlock = 64;                // latent frames per pre-convolution run
constexpr int kStageBlock[3] = {64, 128, 256};  // output frames per stage run

using Rows = std::function<void(const float* rows, int count)>; // consumes [count][channels]

// Upsampling by a transposed convolution, then the mean of residual branches
//   y1 = conv1(lrelu(x)) + x,  y = conv2(lrelu(y1)) + y1.
class Stage {
public:
    Stage(const ModelLoader& loader, const SanoConfig& config, int index, int in_frames, Rows next)
        : in_(config.decoder_channels[index]), out_(config.decoder_channels[index + 1]),
          rate_(config.decoder_up_strides[index]), block_(kStageBlock[index]), total_(in_frames * rate_),
          next_(std::move(next)), up_(loader, "decoder.up" + std::to_string(index), in_, out_,
                                      config.decoder_up_kernels[index], 1, rate_),
          input_(in_, in_frames, up_.pad(), kSlope) {
        int pad = 0;
        for (int b = 2; b >= 0; --b) { // the widest first: it makes up half of the work
            if (!config.branch_enabled(index, b)) continue;
            const std::string root = "decoder.res" + std::to_string(index) + ".0.blocks." + std::to_string(b);
            branches_.push_back(std::make_unique<Branch>(loader, root, out_, b, total_));
            const Branch& branch = *branches_.back();
            pad = std::max(pad, branch.conv1.pad() + branch.conv2.pad());
        }
        if (branches_.empty()) throw std::runtime_error("Sano stage without branches");
        lookahead_ = pad;
        x_ = std::make_unique<SanoStream>(out_, total_, pad, kSlope);
        for (AtomFloats& buffer : work_) buffer.resize(static_cast<size_t>(block_) * out_);
    }
    void push(const float* rows, int count) {
        input_.push(rows, count);
        // Runs end where an input frame's outputs do, so none is computed twice.
        const int padding = rate_ / 2, frame = input_.ready(1);
        const int ready = frame == total_ / rate_ ? total_ : std::max(0, frame * rate_ + rate_ - padding);
        while (x_->end() < ready) {
            const int begin = x_->end(), end = std::min(ready, (begin + padding) / rate_ * rate_ + block_ - padding);
            up_.run(input_, begin, end, work_[0].data());
            input_.discard((end + padding) / rate_ - 1);
            x_->push(work_[0].data(), end - begin);
            while (emitted_ < x_->ready(lookahead_)) emit(std::min(x_->ready(lookahead_), emitted_ + block_));
        }
    }
    size_t kept_bytes() const {
        size_t bytes = up_.kept_bytes();
        for (const auto& b : branches_) bytes += b->conv1.kept_bytes() + b->conv2.kept_bytes();
        return bytes;
    }
private:
    struct Branch {
        SanoConv conv1, conv2;
        SanoStream y1;
        Branch(const ModelLoader& loader, const std::string& root, int channels, int b, int total)
            : conv1(loader, root + ".conv1", channels, channels, kBankKernels[b], kBankDilations1[b]),
              conv2(loader, root + ".conv2", channels, channels, kBankKernels[b], kBankDilations2[b]),
              y1(channels, total, conv2.pad(), kSlope) {}
    };
    void emit(int end) {
        const int count = end - emitted_, values = count * out_;
        // One hand-off to the other core per block: it runs all but the widest branch.
        parallel_for(2, [&](int core0, int core1) {
            for (int core = core0; core < core1; ++core) {
                float *sum = work_[2 * core].data(), *y1 = work_[2 * core + 1].data();
                std::fill_n(sum, values, 0.0f);
                const size_t first = core ? 1 : 0, last = core ? branches_.size() : 1;
                for (size_t b = first; b < last; ++b) {
                    Branch& branch = *branches_[b];
                    const int wanted = std::min(total_, end + branch.conv2.pad());
                    while (branch.y1.end() < wanted) {
                        const int t0 = branch.y1.end(), t1 = std::min(wanted, t0 + block_);
                        branch.conv1.run(*x_, t0, t1, y1, x_.get());
                        branch.y1.push(y1, t1 - t0);
                    }
                    branch.conv2.run(branch.y1, emitted_, end, sum, &branch.y1, 1, true);
                    branch.y1.discard(end - branch.conv2.pad());
                }
            }
        });
        const float mean = 1.0f / branches_.size();
        float *a = work_[0].data(), *b = work_[2].data();
        for (int i = 0; i < values; ++i) a[i] = (a[i] + b[i]) * mean;
        emitted_ = end;
        int oldest = total_;
        for (const auto& branch : branches_) oldest = std::min(oldest, branch->y1.end() - branch->conv1.pad());
        x_->discard(oldest);
        next_(a, count);
    }
    int in_, out_, rate_, block_, total_, lookahead_ = 0, emitted_ = 0;
    Rows next_;
    SanoConv up_;
    SanoStream input_;
    std::unique_ptr<SanoStream> x_;
    std::vector<std::unique_ptr<Branch>> branches_;
    AtomFloats work_[4]; // per core: branch sum, conv1 output
};

// One convolution at audio rate, with an optional residual from an earlier
// layer's input. The post convolution and post-filter are a chain of these.
struct AudioLayer {
    SanoConv conv;
    SanoStream input;
    int residual; // index of the layer whose input is added, or -1
    float gain;
    int done = 0;
    AudioLayer(const ModelLoader& loader, const std::string& name, int in, int out, int kernel, int dilation,
               int total, float slope, int residual, float gain)
        : conv(loader, name, in, out, kernel, dilation), input(in, total, conv.pad(), slope),
          residual(residual), gain(gain) {}
};

class AudioChain {
public:
    AudioChain(const ModelLoader& loader, const SanoConfig& config, int samples, const AudioCallback& sink)
        : sink_(sink) {
        auto add = [&](const std::string& name, int in, int out, int kernel, int dilation, float slope, int residual, float gain) {
            layers_.push_back(std::make_unique<AudioLayer>(loader, "decoder." + name, in, out, kernel, dilation,
                                                           samples, slope, residual, gain));
        };
        add("post", config.decoder_channels[3], 1, config.decoder_post_kernel, 1, kPostSlope, -1, 1);
        const int channels = config.post_filter_channels;
        if (channels <= 0) return;
        add("post_filter.in_conv", 1, channels, config.post_filter_kernel, 1, 1, -1, 1);
        for (int unit = 0; unit < config.post_filter_layers; ++unit) {
            const std::string root = "post_filter.units." + std::to_string(unit);
            AtomFloats scale;
            loader.read_f32("decoder." + root + ".scale", "sanotts", scale);
            if (scale.size() != 1) throw std::runtime_error("invalid Sano post-filter scale");
            add(root + ".conv1", channels, channels, 3, 1 + unit, kSlope, -1, 1);
            add(root + ".conv2", channels, channels, 3, 1, kSlope, static_cast<int>(layers_.size()) - 1, scale[0]);
        }
        add("post_filter.out_conv", channels, 1, config.post_filter_kernel, 1, 1, 1, config.post_filter_scale);
    }
    void push(const float* rows, int count) {
        layers_[0]->input.push(rows, count);
        for (size_t i = 0; i < layers_.size(); ++i) {
            AudioLayer& layer = *layers_[i];
            const bool last = i + 1 == layers_.size();
            for (int ready = layer.input.ready(layer.conv.pad()); layer.done < ready;) {
                const int end = std::min(ready, layer.done + kStageBlock[2]);
                const size_t values = static_cast<size_t>(end - layer.done) * (last ? 1 : layers_[i + 1]->input.channels());
                if (work_.size() < values) work_.resize(values);
                layer.conv.run(layer.input, layer.done, end, work_.data(),
                               layer.residual < 0 ? nullptr : &layers_[layer.residual]->input, layer.gain);
                if (i == 0 || last)
                    for (size_t v = 0; v < values; ++v) work_[v] = std::tanh(work_[v]);
                if (last) sink_(work_.data(), values);
                else layers_[i + 1]->input.push(work_.data(), end - layer.done);
                layer.done = end;
            }
        }
        for (size_t i = 0; i < layers_.size(); ++i) {
            int oldest = layers_[i]->done - layers_[i]->conv.pad();
            for (const auto& reader : layers_)
                if (reader->residual == static_cast<int>(i)) oldest = std::min(oldest, reader->done);
            layers_[i]->input.discard(oldest);
        }
    }
private:
    const AudioCallback& sink_;
    std::vector<std::unique_ptr<AudioLayer>> layers_;
    AtomFloats work_;
};
} // namespace

bool SanoPiperDecoder::decode(ModelLoader& loader, const std::vector<float>& hidden, int frames,
                              const AudioCallback& sink) const {
    const int in = config_.acoustic_hidden, latents = config_.acoustic_out_channels, out = config_.decoder_channels[0];
    if (!sink || frames <= 0 || hidden.size() != static_cast<size_t>(frames) * in ||
        frames > std::numeric_limits<int>::max() / SanoConfig::kHopLength) return false;
    const uint32_t started = runtime_now_ms();
    if (!loader.select({"acoustic.output.", "decoder."})) return false;
    bool finished = false;
    try {
        ParallelScope cores;
        const int strides[3] = {config_.decoder_up_strides[0], config_.decoder_up_strides[1], config_.decoder_up_strides[2]};
        AudioChain audio(loader, config_, frames * SanoConfig::kHopLength, sink);
        Stage stage2(loader, config_, 2, frames * strides[0] * strides[1], [&](const float* rows, int count) { audio.push(rows, count); });
        Stage stage1(loader, config_, 1, frames * strides[0], [&](const float* rows, int count) { stage2.push(rows, count); });
        Stage stage0(loader, config_, 0, frames, [&](const float* rows, int count) {
            // About every 0.1 s of audio.
#if defined(LOW_MEMORY_DEVICE)
            runtime_cooperate();
#endif
            if (runtime_cancelled()) throw std::runtime_error("cancelled");
            stage1.push(rows, count);
        });
        const SanoConv widen(loader, "acoustic.output", in, latents, 1);
        // The largest matrix by far and only a few percent of the work:
        // expanded from the file's weights for each block.
        const SanoConv pre(loader, "decoder.pre", latents, out, config_.decoder_pre_kernel, 1, 1, false);
        SanoStream states(in, frames, 0), input(latents, frames, pre.pad());
        AtomFloats rows(static_cast<size_t>(kLatentBlock) * std::max({in, latents, out}));
        runtime_log("[SanoDecoder] frames=%d weight_bytes=%zu setup_ms=%u\n", frames,
                    stage0.kept_bytes() + stage1.kept_bytes() + stage2.kept_bytes(),
                    static_cast<unsigned>(runtime_now_ms() - started));
        for (int done = 0; done < frames;) {
            const int first = input.end(), count = std::min(kLatentBlock, frames - first);
            for (int c = 0; c < in; ++c) {
                const float* source = hidden.data() + static_cast<size_t>(c) * frames + first;
                for (int t = 0; t < count; ++t) rows[static_cast<size_t>(t) * in + c] = source[t];
            }
            states.push(rows.data(), count);
            widen.run(states, first, first + count, rows.data());
            states.discard(first + count);
            input.push(rows.data(), count);
            while (done < input.ready(pre.pad())) {
                const int end = std::min(input.ready(pre.pad()), done + kLatentBlock);
                pre.run(input, done, end, rows.data());
                stage0.push(rows.data(), end - done);
                done = end;
            }
            input.discard(done - pre.pad());
        }
        finished = true;
    } catch (const std::exception& error) {
        runtime_log("[SanoDecoder] failed: %s\n", error.what());
        runtime_trace_heap("sano decoder failed");
    }
    loader.release_selected();
    runtime_log("[SanoStage] decoder frames=%d elapsed_ms=%u\n", frames, static_cast<unsigned>(runtime_now_ms() - started));
    return finished;
}

} // namespace inflect
