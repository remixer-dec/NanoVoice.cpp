#pragma once

#include "model_loader.h"
#include <array>
#include <cstdint>
#include <functional>
#include <map>
#include <limits>
#include <new>
#include <string>
#include <vector>

namespace inflect {

void* atom_allocate(size_t bytes);
void atom_deallocate(void* pointer);
struct AtomMemoryStats { size_t current_bytes, peak_bytes; };
AtomMemoryStats atom_memory_stats();
void atom_reset_peak_memory();
// Route large Atom weights, activations and features through runtime scratch
// hooks rather than relying on the target's default std::vector heap policy.
template<class T> struct AtomAllocator {
    using value_type = T;
    AtomAllocator() = default;
    template<class U> AtomAllocator(const AtomAllocator<U>&) {}
    T* allocate(size_t count) {
        if(count > std::numeric_limits<size_t>::max()/sizeof(T)) throw std::bad_alloc();
        return static_cast<T*>(atom_allocate(count*sizeof(T)));
    }
    void deallocate(T* pointer,size_t) { atom_deallocate(pointer); }
};
template<class T,class U> bool operator==(const AtomAllocator<T>&,const AtomAllocator<U>&) { return true; }
template<class T,class U> bool operator!=(const AtomAllocator<T>&,const AtomAllocator<U>&) { return false; }
using AtomFloats = std::vector<float,AtomAllocator<float>>;
using AtomSamples = std::vector<double,AtomAllocator<double>>;
// y[rows, out] = x[rows, in] . w[out, in]^T, using esp-dsp dot products on device.
void atom_float_matrix(const float* x,size_t rows,int in,int out,const AtomFloats& w,float* y);

// c[m][k] = a[m][n] . b[n][k], each output summed in order over n; esp-dsp's
// S3 matrix product on device (16-byte aligned arrays, m, n, k multiples of 4).
void atom_multiply(const float* a, const float* b, float* c, int m, int n, int k);

// Weight matrix [out][in] for atom_matrix(), rows stored as any GGML type
// (F32, F16, Q8_0, Q4_0, Q2_K, ...) and expanded to floats where used.
// row_bytes is the stored row stride; 0 when blocks run across rows (flat
// Q2_K, see ModelLoader::read_f32).
struct AtomMatrix {
    const void* data = nullptr;
    int type = GGML_TYPE_F32;
    int in = 0, out = 0;
    size_t row_bytes = 0;
};
// Writes input row r (`in` floats) to `row`; called from both cores.
using AtomRowLoader = std::function<void(int r, float* row)>;
// y[rows, out] = (accumulate ? y : 0) + load(...) . w^T + bias (bias may be null).
void atom_matrix(const AtomMatrix& w, int rows, const AtomRowLoader& load, const float* bias,
                 bool accumulate, float* y);
// Cycles both cores spent in atom_matrix since the last call (then reset):
// loading input rows, expanding weight rows, dot products and stores.
struct AtomMatrixProfile { uint64_t fill_cycles, expand_cycles, dot_cycles, macs; };
AtomMatrixProfile atom_matrix_profile();
// Temporary device diagnostic: prints isolated kernel costs once.
void atom_kernel_benchmark();

struct AtomFeatures {
    int frames = 0;
    int speaker = 0;
    AtomFloats f0_norm, voiced_logits, harmonic_log, noise_log;
};
struct AtomFirResponse {
    std::array<float,513> log_magnitude, phase;
    std::array<float,1026> bins; // interleaved real/imaginary, exp(+i*w*(k-32))
};

// The reference path keeps PyTorch row-major F32 weights and exact activations.
// Alternative precisions are host accuracy probes, not qualified device models.
class AtomModel {
public:
    enum class Precision { F32, Int8, Int8Weights, F16 };
    void load(const std::string& path);
    // Experimental host accuracy probes. Quantization happens once at load;
    // the source GGUF and the reference F32 path remain lossless.
    void set_precision(Precision precision);
    void set_table_activations(bool enabled) { table_activations_ = enabled; }
    float sigmoid(float value) const;
    float tanh(float value) const;
    AtomFloats matrix(const std::string& weight_name,
                              const AtomFloats& input,
                              int in, int out) const;
    void matrix_into(const std::string& weight_name,const float* input,
                     size_t rows,int in,int out,float* output) const;
    AtomFeatures predict(const std::vector<int32_t>& ids, int speaker,
                         int max_frames = 4096,
                         const std::vector<int32_t>* alignment_durations = nullptr) const;
    const AtomFloats& weight(const std::string& name) const;
    // Computed on first use: only the experimental FIR-folding modes need it,
    // and its double-precision setup costs about a second on the ESP32-S3.
    const AtomFirResponse& fir_response() const;
    void dump_weights() const;
private:
    struct QuantizedMatrix {
        std::vector<int8_t> values;
        std::vector<float> scales;
    };
    std::map<std::string, AtomFloats> weights_;
    std::map<std::string, QuantizedMatrix> quantized_;
    std::map<std::string, AtomFloats> half_weights_;
    Precision precision_ = Precision::F32;
    bool table_activations_ = false;
    mutable AtomFirResponse fir_response_{};
    mutable bool fir_response_ready_ = false;
};

// Optional observer of every matrix input, as "x:<weight name>" with
// count = rows * input width (calibration for tools/quantize_atom.py).
using AtomProbe = void (*)(const char* name, const float* x, size_t count, void* user);
void atom_set_probe(AtomProbe probe, void* user);

// Optional raw dumps selected by INFLECT_DUMP_DIR; little-endian f32/f64/i32.
// Dumps are written only when INFLECT_DUMP_DIR is set.
bool atom_dump_enabled();
void atom_dump(const std::string& name, const std::vector<float>& values);
void atom_dump(const std::string& name, const AtomFloats& values);
void atom_dump(const std::string& name, const std::vector<double>& values);
void atom_dump(const std::string& name, const std::vector<int32_t>& values);

} // namespace inflect
