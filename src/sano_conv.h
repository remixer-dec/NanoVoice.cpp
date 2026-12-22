#pragma once
#include "atom_model.h"
#include "model_loader.h"
#include <cstdint>
#include <string>
#include <vector>

// Streaming int16 convolutions for the Piperlite decoder. Activations are
// quantized once, when a layer writes them, and every later window reads them
// in place: quantizing each window for a Q8 kernel took most of the time.
namespace inflect {

// The input of a layer: frames [t][channels] of a sequence of `total` frames
// that reads as zero outside [0, total). Values are leaky ReLU outputs stored
// as int16 times one scale; the scale grows (and the kept frames are
// rescaled) when a louder frame arrives.
class SanoStream {
public:
    SanoStream(int channels, int total, int pad, float slope = 1);
    int channels() const { return channels_; }
    int stride() const { return stride_; } // int16 values per frame, a multiple of 8
    int end() const { return end_; }
    float scale() const { return scale_; }
    float slope() const { return slope_; }
    // Frames whose window reaching `lookahead` frames ahead is complete.
    int ready(int lookahead) const { return end_ == total_ ? total_ : std::max(0, end_ - lookahead); }
    void push(const float* rows, int count);
    void discard(int before) { keep_ = std::max(keep_, before); } // frames no longer read
    const int16_t* frame(int t) const { return data_.data() + static_cast<ptrdiff_t>(t - first_) * stride_; }
private:
    int channels_, stride_, total_, pad_;
    float slope_, scale_ = 0;
    int first_, keep_, end_ = 0; // frame of data_[0], oldest needed frame, frames pushed
    std::vector<int16_t, AtomAllocator<int16_t>> data_;
};

// A Conv1d (stride 1, same length) or, with `upsample` > 1, a ConvTranspose1d
// with kernel 2 * upsample and padding upsample / 2, computed as one two-tap
// convolution per output phase. Weights of any GGML type become int16 rows,
// each with its own scale.
class SanoConv {
public:
    // `keep` holds the int16 weights in memory; otherwise each run() expands
    // them again, which pays off only for long runs of a large matrix.
    SanoConv(const ModelLoader& loader, const std::string& name, int in, int out, int kernel,
             int dilation = 1, int upsample = 1, bool keep = true);
    int pad() const { return pad_; } // frames read ahead of (and behind) an output
    // y[t - t0][o] = (accumulate ? y : 0) + gain * (conv(x)[t] + bias) + residual[t],
    // t in [t0, t1). `residual` is a stream's value before its leaky ReLU.
    void run(const SanoStream& x, int t0, int t1, float* y, const SanoStream* residual = nullptr,
             float gain = 1, bool accumulate = false) const;
    size_t kept_bytes() const { return packed_.size() * sizeof(int16_t); }
private:
    // Up to 7 input vectors (8 channels each) at a constant distance; a
    // window is a list of these, and weights are stored in the same order.
    struct Slice { int tap, vector, count; bool along_taps; };
    void pack(int first, int count, int16_t* dst) const;
    void probe(const SanoStream& x, int t0, int t1) const;
    int group_values() const { return group_ * taps_ * vectors_ * 8 + 8; } // the kernel reads 8 past the end

    std::string name_;
    int in_, out_, taps_, dilation_, upsample_, pad_;
    int vectors_, rows_, group_; // rows = outputs * phases, computed `group` at a time
    AtomMatrix weight_;
    AtomFloats transposed_; // F32/F16 ConvTranspose1d in the quantized files' row order
    std::vector<Slice, AtomAllocator<Slice>> slices_;
    AtomFloats scales_, bias_;
    std::vector<int16_t, AtomAllocator<int16_t>> packed_;
};

} // namespace inflect
