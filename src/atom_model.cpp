#include "atom_model.h"
#include "fast_math.h"
#include "atom_symbols.h"
#include "inflect-nano.h"
#include "memory_trace.h"
#include "parallel.h"
#include "vocoder_quant_math.h"
#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <complex>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <memory>
#include <stdexcept>
#include <sys/stat.h>


#if __has_include(<esp_dsp.h>)
#include <esp_dsp.h>
#define INFLECT_HAS_ESP_DSP 1
#else
#define INFLECT_HAS_ESP_DSP 0
#endif
// Arduino builds sketches at -Os; these inner loops dominate Atom's device
// time, so compile them for speed there. Host builds keep their own flags.
#if defined(ESP_PLATFORM)
#pragma GCC optimize("O2")
#endif
namespace inflect {
namespace {
using Values = AtomFloats;
AtomProbe g_probe = nullptr;
void* g_probe_user = nullptr;
constexpr const char* kRevision = "1f06119fd84c0156132382ff7519cdcea6d48e46";
constexpr const char* kVocabHash = "8d65b0188b77eafc60751dac42bbac7ab5f5685074af44db91d1877b42dc1d7c";
constexpr const char* kCheckpointHash = "aad761146483f24f2669223e54bc66db6cfb869da9a4f2fdc969b7e03f9f8e96";

std::map<std::string, std::vector<int64_t>> shapes() {
    std::map<std::string, std::vector<int64_t>> s = {
        {"regulator_sigma", {1}}, {"theta", {80}}, {"fir", {65}},
        {"f0_mean", {6}}, {"f0_std", {6}}, {"phoneme.weight", {178,64}},
        {"speaker.weight", {6,8}}};
    auto affine = [&](const std::string& n, std::vector<int64_t> dims) {
        s[n + ".weight"] = dims;
        s[n + ".bias"] = {dims[0]};
    };
    auto ffn = [&](const std::string& n) {
        affine(n + ".net.0", {128,64}); affine(n + ".net.2", {64,128});
    };
    affine("speaker_projection", {64,8});
    affine("encoder_conv.conv", {128,64,5}); ffn("encoder_ffn");
    for (int i = 0; i < 4; ++i) {
        affine("encoder_norms." + std::to_string(i), {64});
        affine("encoder_ffn_norms." + std::to_string(i), {64});
    }
    for (const std::string suffix : {"", "_reverse"}) {
        s["encoder_gru.weight_ih_l0" + suffix] = {96,64};
        s["encoder_gru.weight_hh_l0" + suffix] = {96,32};
        s["encoder_gru.bias_ih_l0" + suffix] = {96};
        s["encoder_gru.bias_hh_l0" + suffix] = {96};
    }
    affine("gru_projection", {64,64});
    for (const std::string n : {"duration_predictor", "pitch_predictor"}) {
        affine(n + ".depthwise", {64,1,3});
        affine(n + ".project", {32,64,1}); affine(n + ".output", {1,32});
    }
    for (int i = 0; i < 9; ++i) {
        std::string n = "decoder_layers." + std::to_string(i);
        affine(n + ".depthwise", {64,1,5}); affine(n + ".norm", {64});
    }
    for (int i = 0; i < 3; ++i) ffn("decoder_ffns." + std::to_string(i));
    affine("frame_pitch", {1,64}); affine("frame_voiced", {1,64});
    affine("harmonic_head", {40,64}); affine("noise_head", {24,64});
    return s;
}

void silu(const AtomModel& m, Values& x) { for (float& v : x) v *= m.sigmoid(v); }
void add(Values& x, const Values& y) {
    for (size_t i = 0; i < x.size(); ++i) x[i] += y[i];
}

Values linear(const AtomModel& m, const Values& x, int in, const std::string& name, const Values& b) {
    Values y = m.matrix(name, x, in, static_cast<int>(b.size()));
    for (size_t t=0;t<y.size();++t) y[t]+=b[t%b.size()];
    return y;
}

void float_matrix(const float* x, size_t rows, int in, int out, const Values& w, float* y);

// The encoder accumulates in double for duration parity. The decoder runs after
// durations are fixed and uses float, which the ESP32-S3 FPU does natively.
template<class Accumulator=double>
void norm_into(const AtomModel& m, const float* x,size_t count, const std::string& name,float* y) {
    const auto& w = m.weight(name + ".weight");
    const auto& b = m.weight(name + ".bias");
    for (size_t t = 0; t < count; t += 64) {
        Accumulator mean = 0, variance = 0;
        for (int c = 0; c < 64; ++c) mean += x[t+c];
        mean /= 64;
        for (int c = 0; c < 64; ++c) {
            Accumulator d = x[t+c] - mean; variance += d*d;
        }
        float inv = static_cast<float>(Accumulator(1) / std::sqrt(variance / 64 + Accumulator(1e-5)));
        for (int c = 0; c < 64; ++c)
            y[t+c] = (x[t+c] - static_cast<float>(mean)) * inv * w[c] + b[c];
    }
}

Values norm(const AtomModel& m, const Values& x, const std::string& name) {
    Values y(x.size()); norm_into(m,x.data(),x.size(),name,y.data()); return y;
}

// Two full sentence buffers: residual x and normalized scratch. Depthwise
// convolution reads scratch while updating x. FFNs use a bounded 32-row tile
// so each PSRAM weight matrix is streamed once per 32 frames (24 KB scratch).
void decode_layer(const AtomModel& m,Values& x,Values& scratch,int layer) {
    const size_t rows=x.size()/64;
    const std::string name="decoder_layers."+std::to_string(layer);
    norm_into<float>(m,x.data(),x.size(),name+".norm",scratch.data());
    const auto& w=m.weight(name+".depthwise.weight");
    const auto& b=m.weight(name+".depthwise.bias");
    const int dilation=1<<(layer%4);
    for(size_t t=0;t<rows;++t) for(int c=0;c<64;++c) {
        float value=0;
        for(int k=0;k<5;++k) {
            const auto position=static_cast<int64_t>(t)+(k-2)*dilation;
            if(position>=0&&position<static_cast<int64_t>(rows)) value+=scratch[position*64+c]*w[c*5+k];
        }
        value+=b[c]; x[t*64+c]+=value*m.sigmoid(value);
    }
    norm_into<float>(m,x.data(),x.size(),name+".norm",scratch.data());
    const std::string ffn="decoder_ffns."+std::to_string(layer%3);
    const auto& b0=m.weight(ffn+".net.0.bias");
    const auto& b2=m.weight(ffn+".net.2.bias");
    constexpr size_t tile=32;
    Values hidden(tile*128),output(tile*64);
    for(size_t start=0;start<rows;start+=tile) {
        const size_t count=std::min(tile,rows-start);
        m.matrix_into(ffn+".net.0.weight",scratch.data()+start*64,count,64,128,hidden.data());
        for(size_t i=0;i<count*128;++i) { float v=hidden[i]+b0[i%128]; hidden[i]=v*m.sigmoid(v); }
        m.matrix_into(ffn+".net.2.weight",hidden.data(),count,128,64,output.data());
        for(size_t i=0;i<count*64;++i) x[start*64+i]+=output[i]+b2[i%64];
        if(runtime_cancelled()) throw std::runtime_error("Atom cancelled");
#if defined(INFLECT_LOW_MEMORY)
        runtime_cooperate();
#endif
    }
}

Values affine(const AtomModel& m, const Values& x, int in, const std::string& name) {
    return linear(m, x, in, name + ".weight", m.weight(name + ".bias"));
}
Values ffn(const AtomModel& m, const Values& x, const std::string& name) {
    Values a = affine(m, x, 64, name + ".net.0"); silu(m,a);
    return affine(m, a, 128, name + ".net.2");
}

Values conv(const AtomModel& m, const Values& x, const std::string& name,
            int kernel, int dilation, bool depthwise) {
    const auto& w = m.weight(name + ".weight");
    const auto& b = m.weight(name + ".bias");
    int rows = static_cast<int>(x.size() / 64), out = static_cast<int>(b.size());
    if (!depthwise) {
        Values windows(rows * 64 * kernel, 0);
        for (int t=0;t<rows;++t) for (int c=0;c<64;++c) for (int k=0;k<kernel;++k) {
            int pos=t+(k-kernel/2)*dilation;
            if(pos>=0&&pos<rows) windows[(t*64+c)*kernel+k]=x[pos*64+c];
        }
        return linear(m,windows,64*kernel,name+".weight",b);
    }
    Values y(rows * out);
    for (int t = 0; t < rows; ++t) {
        for (int o = 0; o < out; ++o) {
            float v = 0;
            int channels = depthwise ? 1 : 64;
            for (int c = 0; c < channels; ++c) {
                for (int k = 0; k < kernel; ++k) {
                    int pos = t + (k - kernel / 2) * dilation;
                    if (pos >= 0 && pos < rows)
                        v += x[pos*64 + (depthwise ? o : c)] * w[(o*channels+c)*kernel+k];
                }
            }
            y[t*out+o] = v + b[o];
        }
    }
    return y;
}

Values predictor(const AtomModel& m, const Values& x, const std::string& name) {
    Values a = conv(m, x, name + ".depthwise", 3, 1, true); silu(m,a);
    a = affine(m, a, 64, name + ".project"); silu(m,a);
    return affine(m, a, 32, name + ".output");
}

Values gru(const AtomModel& m, const Values& x) {
    int rows = static_cast<int>(x.size() / 64);
    Values y(rows * 64);
    for (int direction = 0; direction < 2; ++direction) {
        std::string suffix = direction ? "_reverse" : "";
        Values input_gates=m.matrix("encoder_gru.weight_ih_l0"+suffix,x,64,96);
        const auto& bi = m.weight("encoder_gru.bias_ih_l0" + suffix);
        const auto& bh = m.weight("encoder_gru.bias_hh_l0" + suffix);
        std::array<float,32> h{};
        for (int step = 0; step < rows; ++step) {
            int t = direction ? rows - 1 - step : step;
            Values hidden(h.begin(),h.end());
            Values recurrent=m.matrix("encoder_gru.weight_hh_l0"+suffix,hidden,32,96);
            std::array<float,96> iv{},hv{};
            for(int o=0;o<96;++o) { iv[o]=input_gates[t*96+o]+bi[o]; hv[o]=recurrent[o]+bh[o]; }
            for (int c = 0; c < 32; ++c) {
                float r = m.sigmoid(iv[c] + hv[c]);
                float z = m.sigmoid(iv[32+c] + hv[32+c]);
                float n = m.tanh(iv[64+c] + r * hv[64+c]);
                h[c] = (1-z)*n + z*h[c];
                y[t*64+direction*32+c] = h[c];
            }
        }
    }
    return y;
}

int32_t round_even(float x) {
    float a = std::floor(x), delta = x - a;
    int32_t n = static_cast<int32_t>(a);
    return n + (delta > 0.5f || (delta == 0.5f && (n & 1)));
}

Values regulate(const Values& x, int width, const std::vector<int32_t>& durations,
                int frames, float sigma) {
    const size_t tokens = durations.size();
    Values centers(tokens), logits(tokens), y(frames * width, 0);
    int end = 0;
    for (size_t i = 0; i < tokens; ++i) {
        end += durations[i]; centers[i] = end - 0.5f * durations[i];
    }
    sigma = std::max(std::abs(sigma), 0.1f);
    size_t nearest=0,left=0,right=0,maximum_active=0;
    for (int t = 0; t < frames; ++t) {
        const float position=t+0.5f;
        // Centers and both support boundaries move only to the right. Locate
        // the nearest center, then retain logits within 16 of its maximum.
        while(nearest+1<tokens && std::abs(position-centers[nearest+1]) <=
                std::abs(position-centers[nearest])) ++nearest;
        auto logit=[&](size_t i) {
            float d=(position-centers[i])/sigma; return -0.5f*d*d;
        };
        const float maximum=logit(nearest),cutoff=maximum-16;
        while(left<nearest && logit(left)<cutoff) ++left;
        right=std::max(right,nearest+1);
        while(right<tokens && logit(right)>=cutoff) ++right;
        maximum_active=std::max(maximum_active,right-left);
        float sum = 0;
        for (size_t i=left;i<right;++i) { logits[i]=std::exp(logit(i)-maximum); sum+=logits[i]; }
        // Keep both reference normalizations and token accumulation order.
        float normalized_sum = 0;
        for (size_t i=left;i<right;++i) { logits[i]/=sum; normalized_sum+=logits[i]; }
        for (size_t i=left;i<right;++i) {
            float a = logits[i] / normalized_sum;
            for (int c = 0; c < width; ++c) y[t*width+c] += a*x[i*width+c];
        }
    }
    std::fprintf(stderr,"[Atom] regulator_max_active_tokens=%zu cutoff_logit=16\n",maximum_active);
    return y;
}

template<class T,class A> void dump(const std::string& name, const std::vector<T,A>& v, const char* suffix) {
    if (!atom_dump_enabled()) return;
    const char* dir = std::getenv("INFLECT_DUMP_DIR");
    std::string path = std::string(dir) + "/" + name + suffix;
    for (size_t i = 1; i < path.size(); ++i)
        if (path[i] == '/') mkdir(path.substr(0,i).c_str(), 0755);
    std::ofstream file(path, std::ios::binary);
    if (!file) throw std::runtime_error("cannot create dump: " + path);
    // Dumps are little-endian, regardless of the host byte order.
    uint16_t test = 1;
    if (*reinterpret_cast<uint8_t*>(&test))
        file.write(reinterpret_cast<const char*>(v.data()), v.size()*sizeof(T));
    else for (T value : v) {
        auto* p = reinterpret_cast<const char*>(&value);
        for (size_t j = sizeof(T); j-- > 0;) file.put(p[j]);
    }
    if (!file) throw std::runtime_error("cannot write dump: " + path);
}
} // namespace

void atom_float_matrix(const float* x,size_t rows,int in,int out,const AtomFloats& w,float* y) {
    float_matrix(x,rows,in,out,w,y);
}

namespace {
struct alignas(16) AllocationHeader { void* base; size_t bytes; };
std::atomic<size_t> atom_current_bytes{0},atom_peak_bytes{0};
}
void* atom_allocate(size_t bytes) {
    if(bytes>std::numeric_limits<size_t>::max()-sizeof(AllocationHeader)-15) throw std::bad_alloc();
    const size_t allocated=bytes+sizeof(AllocationHeader)+15;
    void* base=runtime_alloc_scratch(allocated,ScratchMemoryKind::Psram);
    if(!base) throw std::bad_alloc();
    const uintptr_t address=(reinterpret_cast<uintptr_t>(base)+sizeof(AllocationHeader)+15)&~uintptr_t(15);
    auto* header=new(reinterpret_cast<void*>(address-sizeof(AllocationHeader))) AllocationHeader{base,allocated};
    const size_t current=atom_current_bytes.fetch_add(allocated)+allocated;
    size_t peak=atom_peak_bytes.load();
    while(peak<current&&!atom_peak_bytes.compare_exchange_weak(peak,current)) {}
    return header+1;
}
void atom_deallocate(void* pointer) {
    if(!pointer) return;
    auto* header=static_cast<AllocationHeader*>(pointer)-1;
    atom_current_bytes.fetch_sub(header->bytes); runtime_free_scratch(header->base);
}
AtomMemoryStats atom_memory_stats() { return {atom_current_bytes.load(),atom_peak_bytes.load()}; }
void atom_reset_peak_memory() { atom_peak_bytes.store(atom_current_bytes.load()); }
bool atom_dump_enabled() {
    const char* dir = std::getenv("INFLECT_DUMP_DIR");
    return dir && *dir;
}
void atom_dump(const std::string& n, const std::vector<float>& v) { dump(n,v,".f32"); }
void atom_dump(const std::string& n, const Values& v) { dump(n,v,".f32"); }
void atom_dump(const std::string& n, const std::vector<double>& v) { dump(n,v,".f64"); }
void atom_dump(const std::string& n, const std::vector<int32_t>& v) { dump(n,v,".i32"); }

const Values& AtomModel::weight(const std::string& name) const { return weights_.at(name); }

namespace {
bool heavy_matrix(const std::string& name) {
    return name == "encoder_conv.conv.weight" || name == "gru_projection.weight" ||
        name == "duration_predictor.project.weight" || name == "pitch_predictor.project.weight" ||
        name.find("encoder_gru.weight_") == 0 ||
        (name.find("encoder_ffn.net.") == 0 && name.find(".weight") != std::string::npos) ||
        (name.find("decoder_ffns.") == 0 && name.find(".weight") != std::string::npos);
}
template<class T> T* aligned(std::vector<T>& storage) {
    return reinterpret_cast<T*>((reinterpret_cast<uintptr_t>(storage.data())+15)&~uintptr_t(15));
}
template<class T> const T* aligned(const std::vector<T>& storage) {
    return reinterpret_cast<const T*>((reinterpret_cast<uintptr_t>(storage.data())+15)&~uintptr_t(15));
}
// Runtime hooks share the vocoder's half-rounded scales and half-away rounding.
void quantize_blocks(const float* x, int8_t* q, float* scales, size_t blocks) {
    for(size_t b=0;b<blocks;++b) {
        float maximum=0;
        for(int c=0;c<32;++c) maximum=std::max(maximum,std::abs(x[b*32+c]));
        float scale=maximum/127.0f, inv=scale?1.0f/scale:0;
        scales[b]=vocoder_quant::cache_positive_scale_fp16(scale);
        for(int c=0;c<32;++c)
            q[b*32+c]=static_cast<int8_t>(vocoder_quant::round_half_away_from_zero(x[b*32+c]*inv));
    }
}

// Exact half to float conversion (ggml_fp16_to_fp32 is a call per value).
// Weights are finite, so exponent 31 (inf/nan) needs no case.
float half_to_float(uint16_t h) {
    if ((h & 0x7c00) == 0) { // zero or subnormal: mantissa * 2^-24, exact
        const float value = static_cast<float>(h & 0x3ff) * 5.9604644775390625e-8f;
        return h & 0x8000 ? -value : value;
    }
    return __builtin_bit_cast(float, (static_cast<uint32_t>(h & 0x8000) << 16) |
                                     ((static_cast<uint32_t>(h & 0x7fff) << 13) + (112u << 23)));
}

// Writes row o of w as floats to dst[0, w.in). F16, Q8_0 and Q4_0 are
// expanded here, compiled for speed, to exactly the values of ggml's
// to_float; other types go through ggml into `spill` (w.in + 512 floats).
// The S3 runs instructions in source order and stalls when a load or float
// result is used by the next instruction, so the loops below do each step for
// four values before the next.
void matrix_row(const AtomMatrix& w, int o, float* __restrict dst, float* spill) {
    const auto* bytes = static_cast<const uint8_t*>(w.data);
    const auto type = static_cast<ggml_type>(w.type);
    if (w.row_bytes == 0) { // blocks run across rows: expand the covering ones
        const int64_t block = ggml_blck_size(type), first = static_cast<int64_t>(o) * w.in;
        const int64_t b0 = first / block, b1 = (first + w.in - 1) / block;
        ggml_get_type_traits(type)->to_float(bytes + b0 * ggml_type_size(type), spill, (b1 - b0 + 1) * block);
        std::memcpy(dst, spill + (first - b0 * block), w.in * sizeof(float));
        return;
    }
    const uint8_t* row = bytes + static_cast<size_t>(o) * w.row_bytes;
    auto scale = [](const uint8_t* block) { uint16_t h; std::memcpy(&h, block, 2); return half_to_float(h); };
    switch (type) {
    case GGML_TYPE_F32:
        std::memcpy(dst, row, w.in * sizeof(float));
        return;
    case GGML_TYPE_F16:
        for (int i = 0; i < w.in; ++i) { uint16_t h; std::memcpy(&h, row + 2 * i, 2); dst[i] = half_to_float(h); }
        return;
    case GGML_TYPE_Q8_0: // [d: f16][32 x int8]
        for (int b = 0; b * 32 < w.in; ++b, row += 34) {
            const float d = scale(row);
            const auto* q = reinterpret_cast<const int8_t*>(row + 2);
            float* out = dst + b * 32;
            const int end = std::min(32, w.in - b * 32);
            int j = 0;
            for (; j + 4 <= end; j += 4) {
                float v[4];
                FOUR_LANES v[l] = q[j + l];
                FOUR_LANES v[l] *= d;
                FOUR_LANES out[j + l] = v[l];
            }
            for (; j < end; ++j) out[j] = q[j] * d;
        }
        return;
    case GGML_TYPE_Q4_0: // [d: f16][16 bytes: values j (low) and j + 16 (high), minus 8]
        // The 16 possible values of a block are computed once; each value is
        // then an integer table load and store.
        for (int b = 0; b * 32 < w.in; ++b, row += 18) {
            const float d = scale(row);
            static constexpr float kLevels[16] = {-8, -7, -6, -5, -4, -3, -2, -1, 0, 1, 2, 3, 4, 5, 6, 7};
            uint32_t table[16];
            for (int g = 0; g < 16; g += 4) FOUR_LANES table[g + l] = __builtin_bit_cast(uint32_t, kLevels[g + l] * d);
            using Bits = uint32_t __attribute__((may_alias)); // stored into float memory
            auto* out = reinterpret_cast<Bits*>(dst + b * 32);
            const uint8_t* q = row + 2;
            const int end = std::min(32, w.in - b * 32);
            if (end == 32) {
                for (int j = 0; j < 16; j += 4) {
                    uint32_t v[4], low[4], high[4];
                    FOUR_LANES v[l] = q[j + l];
                    FOUR_LANES low[l] = table[v[l] & 0x0F];
                    FOUR_LANES high[l] = table[v[l] >> 4];
                    FOUR_LANES out[j + l] = low[l];
                    FOUR_LANES out[j + 16 + l] = high[l];
                }
            } else { // padded last block
                for (int j = 0; j < end; ++j) out[j] = table[j < 16 ? q[j] & 0x0F : q[j - 16] >> 4];
            }
        }
        return;
    default:
        ggml_get_type_traits(type)->to_float(row, spill, w.row_bytes / ggml_type_size(type) * ggml_blck_size(type));
        std::memcpy(dst, spill, w.in * sizeof(float));
        return;
    }
}

} // namespace

// c[m][k] = a[m][n] . b[n][k], each output summed in order over n. On device
// esp-dsp's S3 matrix product: 16 multiply-adds per 21 instructions, for
// 16-byte aligned arrays and m, n, k multiples of 4.
void atom_multiply(const float* a, const float* b, float* c, int m, int n, int k) {
#if INFLECT_HAS_ESP_DSP
    if (dspm_mult_f32(a, b, c, m, n, k) == ESP_OK) return;
#endif
    // Host: rows of b in turn, so the compiler vectorizes across outputs.
    for (int i = 0; i < m; ++i) {
        float* out = c + i * k;
        std::fill_n(out, k, 0.0f);
        for (int s = 0; s < n; ++s) {
            const float value = a[i * n + s];
            const float* row = b + s * k;
            for (int j = 0; j < k; ++j) out[j] += value * row[j];
        }
    }
}

namespace {

float dot(const float* x, const float* w, int n) {
    float v = 0;
#if INFLECT_HAS_ESP_DSP
    // esp-dsp's assembly dot product (4 multiply-adds per 6 instructions
    // when 16-byte aligned with n a multiple of 4): on device it cut Atom's
    // decoder FFNs by ~35% and long-text RTF from 1.07 to 0.98.
    if (dsps_dotprod_f32(x, w, &v, n) == ESP_OK) return v;
#endif
    for (int c = 0; c < n; ++c) v += x[c] * w[c];
    return v;
}

std::atomic<uint64_t> g_fill_cycles{0}, g_expand_cycles{0}, g_dot_cycles{0}, g_macs{0};

// Outputs [o0, o1) for the tile xt [stride][height] (inputs transposed,
// zero-padded; `count` rows are real). Four outputs per pass: their weight
// rows are expanded contiguously into a small internal buffer and multiply
// the whole tile in one call, w[4][stride] . xt -> [4][height]. Writes to
// cached PSRAM that scatter across lines measured ~20 cycles each on the
// S3, so all hot writes here are contiguous and internal.
void matrix_tile(const AtomMatrix& w, const float* xt, size_t height, size_t count, size_t stride, int o0, int o1,
                 const float* bias, bool accumulate, float* y) {
    constexpr int kChunk = 4;
    ScratchBuffer scratch(sizeof(float) * kChunk * (stride + height));
    float* weights = static_cast<float*>(scratch.data); // [kChunk][stride]
    float* results = weights + kChunk * stride;          // [kChunk][height]
    std::fill_n(weights, kChunk * stride, 0.0f);         // padding stays zero
    std::unique_ptr<ScratchBuffer> spill_buffer;         // types expanded through ggml
    const auto type = static_cast<ggml_type>(w.type);
    if (w.row_bytes == 0 || (type != GGML_TYPE_F32 && type != GGML_TYPE_F16 && type != GGML_TYPE_Q8_0 &&
                             type != GGML_TYPE_Q4_0))
        spill_buffer = std::make_unique<ScratchBuffer>((w.in + 512) * sizeof(float), ScratchMemoryKind::Psram);
    float* spill = spill_buffer ? static_cast<float*>(spill_buffer->data) : nullptr;
    uint64_t expand_cycles = 0, dot_cycles = 0;
    for (int c0 = o0; c0 < o1; c0 += kChunk) {
        const int width = std::min(kChunk, o1 - c0);
        const uint32_t mark = runtime_now_cycles();
        for (int j = 0; j < width; ++j) matrix_row(w, c0 + j, weights + j * stride, spill);
        const uint32_t expanded = runtime_now_cycles();
        expand_cycles += expanded - mark;
        atom_multiply(weights, xt, results, kChunk, static_cast<int>(stride), static_cast<int>(height));
        for (size_t t = 0; t < count; ++t) {
            float* dst = y + t * w.out + c0;
            for (int j = 0; j < width; ++j) {
                float v = results[j * height + t];
                if (bias) v += bias[c0 + j];
                dst[j] = accumulate ? dst[j] + v : v;
            }
        }
        dot_cycles += runtime_now_cycles() - expanded;
    }
    g_expand_cycles += expand_cycles;
    g_dot_cycles += dot_cycles;
    g_macs += static_cast<uint64_t>(count) * w.in * (o1 - o0);
}
} // namespace

// Temporary device diagnostic: kernel costs in isolation, printed once.
void atom_kernel_benchmark() {
    constexpr int n = 160, calls = 64;
    ScratchBuffer internal(8 * n * sizeof(float)), psram(256 * n * sizeof(float), ScratchMemoryKind::Psram);
    auto* x = static_cast<float*>(internal.data);
    auto* far = static_cast<float*>(psram.data);
    for (int i = 0; i < 2 * n; ++i) x[i] = 0.001f * i;
    for (int i = 0; i < 256 * n; ++i) far[i] = 0.002f * (i % 977);
    volatile float sink = 0;
    auto per_mac = [&](const float* w, int row_step) {
        const uint32_t start = runtime_now_cycles();
        float total = 0;
        for (int i = 0; i < calls; ++i) total += dot(x, w + i * row_step * n, n);
        sink = sink + total;
        return static_cast<float>(runtime_now_cycles() - start) / (calls * n);
    };
    // Reading 128 KB of other PSRAM evicts everything from the data cache.
    ScratchBuffer flush(131072, ScratchMemoryKind::Psram);
    std::memset(flush.data, 0, 131072);
    auto evict = [&] {
        uint32_t total = 0;
        for (size_t i = 0; i < 131072 / 4; i += 4) total += static_cast<const volatile uint32_t*>(flush.data)[i];
        sink = sink + static_cast<float>(total);
    };
    const float in_internal = per_mac(x + n, 0);
    per_mac(far + 255 * n, 0); // warm one PSRAM row
    const float in_cache = per_mac(far + 255 * n, 0);
    evict();
    const float streamed = per_mac(far, 1);
    // The matrix kernel's shape: 8 input rows (internal) x [160][8] weights (cached PSRAM).
    float results[64];
    atom_multiply(x, far + 128 * n, results, 8, n, 8);
    uint32_t start = runtime_now_cycles();
    for (int i = 0; i < 8; ++i) atom_multiply(x, far + 128 * n, results, 8, n, 8);
    const float product = static_cast<float>(runtime_now_cycles() - start) / (8 * 8 * 8 * n);
    sink = sink + results[0];
    // Stores 32 bytes apart (one per cache line), as a transposing write does.
    auto scatter = [&](float* buffer) {
        const uint32_t begin = runtime_now_cycles();
        for (int pass = 0; pass < 4; ++pass)
            for (int i = 0; i < 256; ++i) buffer[i * 8 + pass] = static_cast<float>(i);
        return static_cast<float>(runtime_now_cycles() - begin) / 1024;
    };
    const float scatter_psram = scatter(far + 64 * n);
    ScratchBuffer internal_scatter(256 * 8 * sizeof(float));
    const float scatter_internal = scatter(static_cast<float*>(internal_scatter.data));
    // Q4_0 expansion of 160-wide rows: one row repeated (cached), and rows
    // 0..255 of 1024 (evicted by the later ones: streamed from PSRAM).
    constexpr int kRows = 1024, kRowBytes = 5 * 18;
    ScratchBuffer packed(kRows * kRowBytes, ScratchMemoryKind::Psram);
    auto* bytes = static_cast<uint8_t*>(packed.data);
    for (int i = 0; i < kRows * kRowBytes; ++i) bytes[i] = i % 18 == 1 ? 0x3c : static_cast<uint8_t>(i * 37);
    const AtomMatrix q4{bytes, GGML_TYPE_Q4_0, n, kRows, kRowBytes};
    auto expand = [&](int row_step) {
        const uint32_t begin = runtime_now_cycles();
        for (int i = 0; i < 256; ++i) matrix_row(q4, i * row_step + (row_step ? 0 : kRows - 1), x + 4 * n, nullptr);
        return static_cast<float>(runtime_now_cycles() - begin) / (256 * n);
    };
    evict();
    const float expand_streamed = expand(1), expand_cached = expand(0);
    start = runtime_now_cycles();
    float total = 0;
    for (int i = 0; i < 256; ++i) total += x[i] / (x[i + 1] + 1.0f);
    const float division = static_cast<float>(runtime_now_cycles() - start) / 256;
    start = runtime_now_cycles();
    for (int i = 0; i < 256; ++i) total += fast_exp(x[i]);
    const float exponential = static_cast<float>(runtime_now_cycles() - start) / 256;
    sink = sink + total;
    std::fprintf(stderr, "[AtomBench] dot160 cycles/MAC internal=%.2f psram_cached=%.2f psram_streamed=%.2f;"
                 " matrix 8x160x8 cycles/MAC=%.2f; scattered store cycles psram=%.1f internal=%.1f;"
                 " q4_0 expand cycles/value cached=%.1f streamed=%.1f; cycles per division=%.1f"
                 " fast_exp=%.1f (loop included)\n", in_internal, in_cache, streamed, product,
                 scatter_psram, scatter_internal, expand_cached, expand_streamed, division,
                 exponential);
}

AtomMatrixProfile atom_matrix_profile() {
    return {g_fill_cycles.exchange(0), g_expand_cycles.exchange(0), g_dot_cycles.exchange(0), g_macs.exchange(0)};
}

// Inputs are loaded in balanced tiles of at most 32 rows, transposed into
// internal RAM when available: every output reads the whole tile, which would
// otherwise come from PSRAM through the data cache. Weight rows are expanded
// once per tile, so tiles are as tall as a 28 KB internal budget allows for
// the tile (at most 20 KB) and both cores' four expanded weight rows. Within a ParallelScope both cores load half of
// each tile and compute half of its outputs. Results do not depend on tiling
// or the split.
void atom_matrix(const AtomMatrix& w, int rows, const AtomRowLoader& load, const float* bias,
                 bool accumulate, float* y) {
    if (rows < 1) return;
    const size_t stride = (w.in + 3) & ~size_t(3);
    const size_t weights = std::min<size_t>(28672, 2 * 4 * sizeof(float) * stride);
    const size_t budget = std::min<size_t>(20480, 28672 - weights);
    const size_t most = std::clamp<size_t>(budget / (sizeof(float) * stride), 1, 32);
    const size_t tiles = (rows + most - 1) / most, tile = (rows + tiles - 1) / tiles;
    // Columns are computed in multiples of 4; extra columns are zero or left
    // over from the previous tile, and never stored.
    const size_t height = (tile + 3) & ~size_t(3);
    ScratchBuffer buffer(height * stride * sizeof(float));
    auto* xt = static_cast<float*>(buffer.data); // [stride][height]
    std::fill_n(xt, height * stride, 0.0f);      // padding rows stay zero
    for (size_t t = 0; t < static_cast<size_t>(rows); t += tile) {
        const size_t count = std::min(tile, rows - t);
        auto fill = [&](int r0, int r1) {
            const uint32_t mark = runtime_now_cycles();
            ScratchBuffer row_buffer(w.in * sizeof(float));
            auto* row = static_cast<float*>(row_buffer.data);
            for (int r = r0; r < r1; ++r) {
                load(static_cast<int>(t) + r, row);
                for (int c = 0; c < w.in; ++c) xt[c * height + r] = row[c];
            }
            g_fill_cycles += runtime_now_cycles() - mark;
        };
        auto compute = [&](int o0, int o1) {
            matrix_tile(w, xt, height, count, stride, o0, o1, bias, accumulate, y + t * w.out);
        };
        if (count * w.in * w.out < 65536) { fill(0, count); compute(0, w.out); continue; }
        parallel_for(count, fill);
        parallel_for(w.out, compute);
    }
}

namespace {
void float_matrix(const float* x, size_t rows, int in, int out, const Values& w, float* y) {
    const AtomMatrix matrix{w.data(), GGML_TYPE_F32, in, out, in * sizeof(float)};
    atom_matrix(matrix, static_cast<int>(rows), [&](int r, float* row) { std::memcpy(row, x + static_cast<size_t>(r) * in, in * sizeof(float)); },
                nullptr, false, y);
}
struct ActivationTables {
    std::array<float,4097> sigmoid, tanh;
    ActivationTables() {
        for(size_t i=0;i<sigmoid.size();++i) {
            sigmoid[i]=1.0f/(1.0f+std::exp(-(-16.0f+i/128.0f)));
            tanh[i]=std::tanh(-8.0f+i/256.0f);
        }
    }
};
const ActivationTables& activation_tables() { static const ActivationTables tables; return tables; }
float lookup_activation(float x, float minimum, float scale, const std::array<float,4097>& table) {
    float p=std::clamp((x-minimum)*scale,0.0f,4096.0f);
    size_t i=std::min(static_cast<size_t>(p),size_t(4095));
    return table[i]+(p-i)*(table[i+1]-table[i]);
}
} // namespace

float AtomModel::sigmoid(float x) const {
    if(!table_activations_) return fast_sigmoid(x);
    return lookup_activation(x,-16,128,activation_tables().sigmoid);
}
float AtomModel::tanh(float x) const {
    if(!table_activations_) return std::tanh(x);
    return lookup_activation(x,-8,256,activation_tables().tanh);
}
void AtomModel::set_precision(Precision precision) {
    quantized_.clear(); half_weights_.clear(); precision_=precision;
    for(const auto& entry:weights_) {
        if(!heavy_matrix(entry.first) || precision==Precision::F32) continue;
        const auto& w=entry.second;
        if(precision==Precision::F16) {
            auto& h=half_weights_[entry.first]; h.resize(w.size());
            for(size_t i=0;i<w.size();++i) h[i]=vocoder_quant::cache_scale_fp16(w[i]);
        } else {
            auto& q=quantized_[entry.first];
            q.values.resize(w.size()+15); q.scales.resize(w.size()/32+4);
            quantize_blocks(w.data(),aligned(q.values),aligned(q.scales),w.size()/32);
        }
    }
}
Values AtomModel::matrix(const std::string& name,const Values& x,int in,int out) const {
    if(in<1 || x.size()%in) throw std::logic_error("invalid Atom matrix input");
    Values y((x.size()/in)*out);
    matrix_into(name,x.data(),x.size()/in,in,out,y.data());
    return y;
}
void atom_set_probe(AtomProbe probe,void* user) { g_probe=probe; g_probe_user=user; }

void AtomModel::matrix_into(const std::string& name,const float* x,size_t rows,int in,int out,float* y) const {
    if(g_probe) g_probe(("x:"+name).c_str(),x,rows*in,g_probe_user);
    const auto& w=weight(name);
    if(in<1 || out<1 || w.size()!=static_cast<size_t>(in)*out)
        throw std::logic_error("invalid Atom matrix shape: "+name);
    auto half=half_weights_.find(name);
    if(half!=half_weights_.end()) { float_matrix(x,rows,in,out,half->second,y); return; }
    auto quant=quantized_.find(name);
    if(quant==quantized_.end()) { float_matrix(x,rows,in,out,w,y); return; }
    const int8_t* qw=aligned(quant->second.values);
    const float* sw=aligned(quant->second.scales);
    const size_t blocks=in/32;
    if(precision_==Precision::Int8Weights) {
        for(size_t t=0;t<rows;++t) for(int o=0;o<out;++o) {
            float v=0;
            for(size_t b=0;b<blocks;++b) {
                float dot=0;
                for(int c=0;c<32;++c) dot+=x[t*in+b*32+c]*qw[o*in+b*32+c];
                v+=dot*sw[o*blocks+b];
            }
            y[t*out+o]=v;
        }
        return;
    }
    ScratchBuffer input(rows*in*sizeof(float)), values(rows*in), scales(rows*blocks*sizeof(float));
    std::memcpy(input.data,x,rows*in*sizeof(float));
    auto* qi=static_cast<int8_t*>(values.data);
    auto* si=static_cast<float*>(scales.data);
#if defined(INFLECT_LOW_MEMORY)
    runtime_quantize_f32_to_q8_blocks_32(static_cast<const float*>(input.data),qi,si,rows*blocks,true,nullptr,nullptr,nullptr);
#else
    quantize_blocks(static_cast<const float*>(input.data),qi,si,rows*blocks);
#endif
    const size_t stride=(rows+3)&~size_t(3);
    ScratchBuffer results(2*stride*sizeof(float));
    auto* r=static_cast<float*>(results.data);
    for(int o=0;o<out;) {
        alignas(16) float weight_scales[20]; // at most two 320-input rows
        const int count=std::min(2,out-o);
        std::copy_n(sw+o*blocks,count*blocks,weight_scales);
#if defined(INFLECT_LOW_MEMORY)
        auto pair=runtime_config().dot_s8_scaled_pair_blocks_32;
        if(count==2 && pair) pair(qw+o*in,weight_scales,qi,si,r,blocks,rows,stride,true,nullptr,nullptr);
        else for(int k=0;k<count;++k)
            runtime_dot_s8_scaled_blocks_32(qw+(o+k)*in,weight_scales+k*blocks,qi,si,r+k*stride,blocks,rows,true,nullptr,nullptr);
#else
        for(int k=0;k<count;++k) for(size_t t=0;t<rows;++t) {
            float v=0;
            for(size_t b=0;b<blocks;++b) {
                int32_t dot=0;
                for(int c=0;c<32;++c) dot+=qw[(o+k)*in+b*32+c]*qi[t*in+b*32+c];
                v+=dot*weight_scales[k*blocks+b]*si[t*blocks+b];
            }
            r[k*stride+t]=v;
        }
#endif
        for(int k=0;k<count;++k) for(size_t t=0;t<rows;++t) y[t*out+o+k]=r[k*stride+t];
        o+=count;
    }
    return;
}

const AtomFirResponse& AtomModel::fir_response() const {
    if(fir_response_ready_) return fir_response_;
    const auto& fir=weight("fir");
    double previous=0;
    constexpr double pi=3.141592653589793;
    for(int i=0;i<=512;++i) {
        std::complex<double> h=0;
        for(int k=0;k<65;++k) h+=static_cast<double>(fir[k])*std::polar(1.0,2*pi*i*(k-32)/1024);
        double arg=std::arg(h);
        if(i) arg=previous+std::remainder(arg-previous,2*pi);
        previous=arg;
        fir_response_.log_magnitude[i]=static_cast<float>(std::log(std::max(std::abs(h),1e-20)));
        fir_response_.phase[i]=static_cast<float>(arg);
        fir_response_.bins[2*i]=static_cast<float>(h.real());
        fir_response_.bins[2*i+1]=static_cast<float>(h.imag());
    }
    fir_response_ready_=true;
    return fir_response_;
}
void AtomModel::load(const std::string& path) {
    ModelLoader loader;
    if (!loader.open(path)) throw std::runtime_error("could not open Atom GGUF");
    if (loader.get_string("general.architecture") != "inflect-atom-v3" ||
        loader.get_i32("atom.layout_version") != 1 ||
        loader.get_i32("atom.parameter_count") != 157190 ||
        loader.get_string("atom.reference_revision") != kRevision ||
        loader.get_string("atom.vocab_sha256") != kVocabHash ||
        loader.get_string("atom.checkpoint_sha256") != kCheckpointHash)
        throw std::runtime_error("incompatible Atom GGUF architecture/provenance");
    const std::pair<const char*,int> fixed[] = {{"vocab_size",178},{"width",64},
        {"speaker_count",6},{"speaker_width",8},{"sample_rate",24000},
        {"hop_length",300},{"n_fft",1024},{"harmonics",80},
        {"harmonic_bands",40},{"noise_bands",24}};
    for (const auto& kv : fixed)
        if (loader.get_i32(std::string("atom.")+kv.first) != kv.second)
            throw std::runtime_error("unsupported Atom configuration");
    const auto schema = shapes();
    if (loader.n_tensors() != schema.size() ||
        loader.get_i32("atom.tensor_count") != static_cast<int>(schema.size()))
        throw std::runtime_error("Atom tensor count mismatch");
    // Lossy GGUFs (tools/quantize_atom.py) store matrices as [rows, input]
    // blocks and are dequantized here; the math stays F32. Their logical size
    // is checked after loading.
    for (const auto& entry : schema) {
        auto* tensor = ggml_get_tensor(loader.ctx(), entry.first.c_str());
        if (!tensor) throw std::runtime_error("missing Atom tensor: " + entry.first);
        if (tensor->type != GGML_TYPE_F32 && tensor->type != GGML_TYPE_F16) continue;
        for (int d = 0; d < GGML_MAX_DIMS; ++d) {
            int64_t expected = d < static_cast<int>(entry.second.size())
                ? entry.second[entry.second.size()-1-d] : 1;
            if (tensor->ne[d] != expected)
                throw std::runtime_error("Atom tensor shape mismatch: " + entry.first);
        }
    }
    if (!loader.select({})) throw std::runtime_error("could not load Atom weights");
    std::map<std::string, Values> loaded;
    for (const auto& entry : schema) {
        auto& values = loaded[entry.first];
        loader.read_f32(entry.first, "atom", values);
        int64_t count = 1;
        for (int64_t d : entry.second) count *= d;
        if (static_cast<int64_t>(values.size()) != count)
            throw std::runtime_error("Atom tensor size mismatch: " + entry.first);
        for (float v : values) if (!std::isfinite(v))
            throw std::runtime_error("non-finite Atom tensor: " + entry.first);
    }
    for (float v : loaded.at("f0_std")) if (v <= 0)
        throw std::runtime_error("invalid Atom f0_std");
    weights_.swap(loaded);
    set_precision(Precision::F32);
    table_activations_=false;
    fir_response_ready_=false;
    mem_trace_rss("Atom weights loaded");
    mem_trace_heap("Atom weights loaded");
    std::fprintf(stderr, "[Atom] loaded %zu F32 tensors, 157190 parameters\n", weights_.size());
}
void AtomModel::dump_weights() const {
    for (const auto& entry : weights_) atom_dump("weights/" + entry.first, entry.second);
}

AtomFeatures AtomModel::predict(const std::vector<int32_t>& ids, int speaker, int max_frames,
                               const std::vector<int32_t>* alignment_durations) const {
    if (weights_.empty()) throw std::runtime_error("Atom model is not loaded");
    if (ids.size() < 3 || ids.size() > 512 || ids.front() != 0 || ids.back() != 0)
        throw std::invalid_argument("Atom tokens require leading/trailing zero and 1..510 phonemes");
    for (size_t i = 1; i + 1 < ids.size(); ++i)
        if (!atom_valid_id(ids[i]) || ids[i] == 0)
            throw std::invalid_argument("unknown/interior padding Atom token ID");
    if (speaker < 0 || speaker >= 6 || max_frames < 1 || max_frames > 4096)
        throw std::invalid_argument("invalid Atom speaker/max_frames");
    const uint32_t encoder_started = runtime_now_cycles();
    const uint32_t encoder_ms = runtime_now_ms();
    Values sp(weight("speaker.weight").begin()+speaker*8,
              weight("speaker.weight").begin()+(speaker+1)*8);
    sp = affine(*this, sp, 8, "speaker_projection");
    Values x(ids.size()*64);
    const auto& embedding = weight("phoneme.weight");
    for (size_t t = 0; t < ids.size(); ++t)
        for (int c = 0; c < 64; ++c) x[t*64+c] = embedding[ids[t]*64+c]+sp[c];
    for (int i = 0; i < 4; ++i) {
        Values a = norm(*this,x,"encoder_norms."+std::to_string(i));
        a = conv(*this,a,"encoder_conv.conv",5,1,false);
        for (size_t t = 0; t < ids.size(); ++t)
            for (int c = 0; c < 64; ++c)
                x[t*64+c] += a[t*128+c]*sigmoid(a[t*128+64+c]);
        a = norm(*this,x,"encoder_ffn_norms."+std::to_string(i));
        add(x,ffn(*this,a,"encoder_ffn"));
        if (runtime_cancelled()) throw std::runtime_error("Atom cancelled");
    }
    x = affine(*this,gru(*this,x),64,"gru_projection");
    atom_dump("tokens",ids); atom_dump("encoded",x);
    Values duration = predictor(*this,x,"duration_predictor");
    Values pitch = predictor(*this,x,"pitch_predictor");
    std::vector<int32_t> durations(ids.size());
    int frames = 0;
    for (size_t i = 0; i < ids.size(); ++i) {
        duration[i] = std::clamp(duration[i],-4.0f,8.0f);
        durations[i] = round_even(std::max(1.0f,std::expm1(duration[i])));
        frames += durations[i];
    }
    if (frames > max_frames) throw std::invalid_argument("Atom duration-expanded sequence exceeds max_frames");
    atom_dump("log_duration",duration); atom_dump("token_pitch",pitch);
    atom_dump("durations",durations);
    // Accuracy probes retain predicted durations in the dump, while features
    // use reference timing so log gains and f0 can be compared frame for frame.
    if(alignment_durations) {
        if(alignment_durations->size()!=ids.size()) throw std::invalid_argument("alignment duration count mismatch");
        frames=0;
        for(int32_t n:*alignment_durations) {
            if(n<1||n>max_frames||frames>max_frames-n) throw std::invalid_argument("invalid alignment durations");
            frames+=n;
        }
        durations=*alignment_durations;
    }
    float sigma = weight("regulator_sigma")[0];
    Values expanded = regulate(x,64,durations,frames,sigma);
    Values pitch_frames = regulate(pitch,1,durations,frames,sigma);
    const uint32_t decoder_started = runtime_now_cycles();
    const uint32_t decoder_ms = runtime_now_ms();
    Values().swap(x); Values().swap(sp);
    Values scratch(expanded.size());
    mem_trace_heap("Atom encoder and regulator");
    for (int i = 0; i < 9; ++i) {
        decode_layer(*this,expanded,scratch,i);
        mem_trace_heap("Atom decoder layer");
        if (runtime_cancelled()) throw std::runtime_error("Atom cancelled");
    }
    Values().swap(scratch);
    AtomFeatures result;
    result.frames = frames; result.speaker = speaker;
    result.f0_norm = affine(*this,expanded,64,"frame_pitch");
    add(result.f0_norm,pitch_frames);
    result.voiced_logits = affine(*this,expanded,64,"frame_voiced");
    result.harmonic_log = affine(*this,expanded,64,"harmonic_head");
    result.noise_log = affine(*this,expanded,64,"noise_head");
    atom_dump("f0_norm",result.f0_norm); atom_dump("voiced_logits",result.voiced_logits);
    atom_dump("harmonic_log",result.harmonic_log); atom_dump("noise_log",result.noise_log);
    atom_dump("frame_lengths",std::vector<int32_t>{frames});
    atom_dump("speaker_ids",std::vector<int32_t>{speaker});
    std::fprintf(stderr,"[Atom] encoder_cycles=%u decoder_cycles=%u encoder_ms=%u decoder_ms=%u frames=%d\n",
                 decoder_started-encoder_started,runtime_now_cycles()-decoder_started,
                 decoder_ms-encoder_ms,runtime_now_ms()-decoder_ms,frames);
    mem_trace_rss("Atom features");
    mem_trace_heap("Atom features");
    return result;
}
} // namespace inflect
