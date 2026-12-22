#include "chotu_model.h"
#include "fast_math.h"
#include "inflect-nano.h"
#include "memory_trace.h"
#include "parallel.h"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <functional>
#include <memory>
#include <stdexcept>
#if __has_include(<esp_dsp.h>)
#include <esp_dsp.h>
#define HAS_ESP_DSP 1
#else
#define HAS_ESP_DSP 0
#endif

// Arduino builds sketches at -Os; these inner loops dominate Chotu's device
// time, so compile them for speed there (as Atom). Host builds keep their flags.
#if defined(ESP_PLATFORM)
#pragma GCC optimize("O2")
#endif
namespace inflect {
namespace {
using Values = ChotuFloats;
constexpr float kTwoPi = 6.2831854820251465f; // the export's float constant

ChotuProbe g_probe = nullptr;
void* g_probe_user = nullptr;
void probe(const char* name, const float* data, size_t count) {
    if (g_probe) g_probe(name, std::vector<float>(data, data + count), g_probe_user);
}
void probe(const char* name, const Values& values) { probe(name, values.data(), values.size()); }

float sigmoid(float x) { return fast_sigmoid(x); }
float silu(float x) { return x * sigmoid(x); }

// y = silu(a) * b (b null: silu(a)), n a multiple of 4, four lanes at a
// time (see fast_exp4) with a reciprocal in place of the division.
void silu_into(const float* __restrict a, const float* __restrict b, float* __restrict y, int n) {
    for (int c = 0; c < n; c += 4) {
        float x[4], e[4], q[4];
        FOUR_LANES x[l] = -a[c + l];
        fast_exp4(x, e);
        FOUR_LANES e[l] = 1.0f + e[l];
        fast_reciprocal4(e, q);
        FOUR_LANES y[c + l] = a[c + l] * q[l];
        if (b) FOUR_LANES y[c + l] *= b[c + l];
    }
}

float wrap(float x) { return x - std::floor(x / kTwoPi) * kTwoPi; }

// fn(r) for every row, split between the cores.
template<class Fn> void for_rows(int rows, Fn&& fn) {
    parallel_for(rows, [&](int r0, int r1) { for (int r = r0; r < r1; ++r) fn(r); });
}

// Frames per block for the wide layers. The first two fill the tiles
// chotu_matrix would use for the whole step, so blocks expand few extra
// weights; the render block's matrices are a few percent of the work.
constexpr int kUpBlock = 64, kInnerBlock = 84, kRenderBlock = 32;

// fn(first, count) over `rows` in equal blocks of at most `most`, last first.
template<class Fn> void for_blocks(int rows, int most, Fn&& fn) {
    const int blocks = (rows + most - 1) / most, size = (rows + blocks - 1) / blocks;
    for (int first = (blocks - 1) * size; first >= 0; first -= size)
        if (first < rows) fn(first, std::min(size, rows - first));
}

// Matrix input rows: `width` values of row r, rows `stride` apart.
AtomRowLoader copy_rows(const float* x, int width, int stride) {
    return [=](int r, float* row) { std::copy_n(x + static_cast<size_t>(r) * stride, width, row); };
}

void layer_norm(float* x, int width, const float* gain, const float* bias) {
    float mean = 0, var = 0;
    for (int i = 0; i < width; ++i) mean += x[i];
    mean /= width;
    for (int i = 0; i < width; ++i) var += (x[i] - mean) * (x[i] - mean);
    const float scale = 1.0f / std::sqrt(var / width + 1e-5f);
    for (int i = 0; i < width; ++i) x[i] = (x[i] - mean) * scale * gain[i] + bias[i];
}

struct Attention {
    int width, heads, head_dim, window, ahead; // head_dim: a multiple of 4
};

// RoPE cos/sin per row and frequency, shared by the four weight-tied loops.
// Positions grow without bound, so these stay libm calls.
std::vector<float> rope_table(int rows, int64_t pos0, const Values& freq) {
    std::vector<float> table(static_cast<size_t>(rows) * freq.size() * 2);
    for (int r = 0; r < rows; ++r)
        for (size_t i = 0; i < freq.size(); ++i) {
            const float angle = static_cast<float>(pos0 + r) * freq[i];
            table[(r * freq.size() + i) * 2] = std::cos(angle);
            table[(r * freq.size() + i) * 2 + 1] = std::sin(angle);
        }
    return table;
}

// Dot product for n a multiple of 4. Four partial sums: a single chain
// would wait on each multiply-add's latency. On device, esp-dsp's assembly
// version (16-byte aligned inputs).
float dot(const float* a, const float* b, int n) {
#if HAS_ESP_DSP
    float result;
    if (dsps_dotprod_f32(a, b, &result, n) == ESP_OK) return result;
#endif
    float s0 = 0, s1 = 0, s2 = 0, s3 = 0;
    for (int d = 0; d < n; d += 4) {
        s0 += a[d] * b[d]; s1 += a[d + 1] * b[d + 1];
        s2 += a[d + 2] * b[d + 2]; s3 += a[d + 3] * b[d + 3];
    }
    return (s0 + s1) + (s2 + s3);
}

// Sliding-window attention with two learned sinks, RoPE and exclusive
// self-attention (the output's component along the query token's own
// normalized value is removed). `qkv` rows are [q | k | v], each [head][dim].
// The first `commit` rows' keys/values enter the cache; only the first
// `queries` rows are attended from (the rest only serve as keys). Heads are
// split between the cores.
Values attention(const Attention& a, Values& qkv, int rows, int queries, int commit, int64_t pos0,
                 const std::vector<float>& rope, const float* sink, float* cache) {
    const int half = a.head_dim / 2, stride = 3 * a.width;
    for_rows(rows, [&](int r) {
        for (int i = 0; i < half; ++i) {
            const float c = rope[(r * half + i) * 2], s = rope[(r * half + i) * 2 + 1];
            for (int part = 0; part < 2; ++part)
                for (int h = 0; h < a.heads; ++h) {
                    float* x = qkv.data() + static_cast<size_t>(r) * stride + part * a.width + h * a.head_dim;
                    const float x0 = x[i], x1 = x[i + half];
                    x[i] = x0 * c - x1 * s;
                    x[i + half] = x0 * s + x1 * c;
                }
        }
    });
    const float scale = 1.0f / std::sqrt(static_cast<float>(a.head_dim));
    const size_t slot = a.head_dim, plane = static_cast<size_t>(a.window) * slot;
    Values out(static_cast<size_t>(queries) * a.width);
    // Queries go in blocks of 32 and keys in pieces of 16: both products
    // (queries . keys, weights . values) are esp-dsp matrix multiplies on
    // keys and values gathered into small internal buffers (14 KB per core).
    // Every key and value is read from PSRAM once per block: a head's keys
    // and values outgrow the data cache, so tall blocks save most reads.
    // Longer pieces mean fewer, larger products and fewer passes adding each
    // piece's part into the output. Scores stay in PSRAM.
    constexpr int kBlock = 32, kPiece = 16, kSlab = 8; // values: 8 queries per product
    const int span = 2 + a.window + kBlock + a.ahead; // most keys a block sees
    parallel_for(a.heads, [&](int h0, int h1) {
        const size_t floats = kBlock * slot + 2 * kPiece * slot + kBlock * kPiece + kSlab * kPiece + kSlab * slot;
        ScratchBuffer scratch(sizeof(float) * floats), scores(sizeof(float) * kBlock * span, ScratchMemoryKind::Psram);
        float* qs = static_cast<float*>(scratch.data); // [block][head_dim] queries
        float* os = qs;                                // [block][head_dim] output, once scores are done
        float* kt = qs + kBlock * slot;                // [head_dim][piece] keys, transposed
        float* vp = kt + kPiece * slot;                // [piece][head_dim] values
        float* sp = vp + kPiece * slot;                // [block][piece] scores
        float* wp = sp + kBlock * kPiece;              // [slab][piece] weights
        float* op = wp + kSlab * kPiece;               // [slab][head_dim] one piece's part
        float* score = static_cast<float*>(scores.data); // [block][span]
        std::fill_n(qs, floats, 0.0f);
        std::vector<int> list(span);
        for (int h = h0; h < h1; ++h) {
            const float* sink_k = sink + h * 2 * slot;
            const float* sink_v = sink + (a.heads + h) * 2 * slot;
            const float* cache_k = cache + h * plane;
            const float* cache_v = cache + (a.heads + h) * plane;
            auto key = [&](int j) -> const float* {
                if (j < 2) return sink_k + j * slot;
                if (j < 2 + a.window) return cache_k + (j - 2) * slot;
                return qkv.data() + static_cast<size_t>(j - 2 - a.window) * stride + a.width + h * slot;
            };
            auto value = [&](int j) -> const float* {
                if (j < 2) return sink_v + j * slot;
                if (j < 2 + a.window) return cache_v + (j - 2) * slot;
                return qkv.data() + static_cast<size_t>(j - 2 - a.window) * stride + 2 * a.width + h * slot;
            };
            for (int r0 = 0; r0 < queries; r0 += kBlock) {
                const int count = std::min(kBlock, queries - r0), m = (count + 3) & ~3;
                // Visible keys of query r, in reference order: the two sinks,
                // cached slots from position max(0, p - window + 1), and
                // current rows up to `ahead` past it. All bounds grow with r,
                // so the block's keys are those of its first and last query.
                int cached[kBlock], current[kBlock], last[kBlock];
                for (int b = 0; b < count; ++b) {
                    const int r = r0 + b;
                    cached[b] = 2 + std::max<int64_t>({0, a.window - pos0, r + 1});
                    current[b] = 2 + a.window + std::max(0, r - a.window + 1);
                    last[b] = 2 + a.window + std::min(rows - 1, r + a.ahead);
                    std::copy_n(qkv.data() + static_cast<size_t>(r) * stride + h * slot, slot, qs + b * slot);
                }
                int n = 0;
                list[n++] = 0; list[n++] = 1;
                for (int j = cached[0]; j < 2 + a.window; ++j) list[n++] = j;
                const int cached_end = n;
                for (int j = current[0]; j <= last[count - 1]; ++j) list[n++] = j;
                // Query b sees the sinks and list entries [lo, hi): a query
                // that still sees cached slots sees all current rows from 0.
                int lo[kBlock], hi[kBlock];
                for (int b = 0; b < count; ++b) {
                    lo[b] = cached[b] < 2 + a.window ? 2 + cached[b] - cached[0] : cached_end + current[b] - current[0];
                    hi[b] = cached_end + last[b] - current[0] + 1;
                }
                // fn(i) for the entries i of piece [p0, p0 + width) query b sees.
                auto for_visible = [&](int b, int p0, int width, auto&& fn) {
                    if (p0 == 0) { fn(0); fn(1); } // lo[b] >= 2
                    for (int i = std::max(lo[b] - p0, 0), end = std::min(hi[b] - p0, width); i < end; ++i) fn(i);
                };
                float best[kBlock];
                std::fill_n(best, count, -INFINITY);
                for (int p0 = 0; p0 < n; p0 += kPiece) {
                    const int width = std::min(kPiece, n - p0);
                    for (int i = 0; i < width; ++i) {
                        const float* k = key(list[p0 + i]);
                        for (int d = 0; d < a.head_dim; ++d) kt[d * kPiece + i] = k[d];
                    }
                    atom_multiply(qs, kt, sp, m, a.head_dim, kPiece);
                    for (int b = 0; b < count; ++b) {
                        const float* row = sp + b * kPiece;
                        float* sb = score + b * span + p0;
                        float top = best[b];
                        for_visible(b, p0, width, [&](int i) { const float v = row[i] * scale; sb[i] = v; top = std::max(top, v); });
                        best[b] = top;
                    }
                }
                // Softmax weights, unnormalized: 1 / total is applied as they
                // are gathered for the value products, saving a pass over the
                // scores in PSRAM. Keys more than 17 below the best weigh
                // under 4e-8 against a total of at least 1, below float
                // resolution: weight 0.
                float inverse[kBlock];
                for (int b = 0; b < count; ++b) {
                    float* __restrict sb = score + b * span;
                    const float top = best[b];
                    auto weigh = [&](int i) { const float d = sb[i] - top; sb[i] = d < -17 ? 0 : fast_exp(d); };
                    weigh(0); weigh(1);
                    float total = sb[0] + sb[1];
                    int i = lo[b];
                    for (; i + 4 <= hi[b]; i += 4) { // four lanes, as weigh()
                        float d[4], e[4];
                        FOUR_LANES d[l] = sb[i + l] - top;
                        fast_exp4(d, e);
                        FOUR_LANES sb[i + l] = d[l] < -17 ? 0 : e[l];
                        FOUR_LANES total += sb[i + l]; // in order, as a separate sum would
                    }
                    for (; i < hi[b]; ++i) { weigh(i); total += sb[i]; }
                    inverse[b] = 1.0f / total;
                }
                std::fill_n(os, m * slot, 0.0f);
                for (int p0 = 0; p0 < n; p0 += kPiece) {
                    const int width = std::min(kPiece, n - p0);
                    for (int i = 0; i < width; ++i) std::copy_n(value(list[p0 + i]), slot, vp + i * slot);
                    for (int s0 = 0; s0 < count; s0 += kSlab) {
                        const int rows_here = std::min(kSlab, count - s0), sm = (rows_here + 3) & ~3;
                        std::fill_n(wp, sm * kPiece, 0.0f);
                        for (int b = 0; b < rows_here; ++b) {
                            const float* sb = score + (s0 + b) * span + p0;
                            float* row = wp + b * kPiece;
                            const float norm = inverse[s0 + b];
                            for_visible(s0 + b, p0, width, [&](int i) { row[i] = sb[i] * norm; });
                        }
                        atom_multiply(wp, vp, op, sm, kPiece, a.head_dim);
                        float* o = os + s0 * slot;
                        for (int i = 0; i < rows_here * a.head_dim; ++i) o[i] += op[i];
                    }
                }
                for (int b = 0; b < count; ++b) {
                    const float* o = os + b * slot;
                    const float* own = value(2 + a.window + r0 + b);
                    const float norm = 1.0f / std::sqrt(std::max(dot(own, own, a.head_dim), 1e-12f));
                    float along = 0;
                    for (int d = 0; d < a.head_dim; ++d) along += o[d] * (own[d] * norm);
                    float* dst = out.data() + static_cast<size_t>(r0 + b) * a.width + h * slot;
                    for (int d = 0; d < a.head_dim; ++d) dst[d] = o[d] - along * (own[d] * norm);
                }
            }
        }
    });
    // Slide the committed keys/values into the window.
    const int keep = std::max(0, a.window - commit), take = std::min(commit, a.window);
    for (int h = 0; h < a.heads; ++h)
        for (int part = 0; part < 2; ++part) {
            float* c = cache + (part * a.heads + h) * plane;
            std::move(c + (a.window - keep) * slot, c + plane, c);
            for (int s = 0; s < take; ++s) {
                const float* src = qkv.data() + static_cast<size_t>(commit - take + s) * stride
                    + (part + 1) * a.width + h * slot;
                std::copy(src, src + slot, c + (keep + s) * slot);
            }
        }
    return out;
}

// In-place radix-2 FFT of n <= 512 interleaved complex values, exp(-i...)
// forward; tw holds cos/sin(2 pi k / 512), k < 256.
void fft(float* x, int n, bool inverse, const ChotuFloats& tw) {
    for (int i = 1, j = 0; i < n; ++i) {
        int bit = n >> 1;
        for (; j & bit; bit >>= 1) j ^= bit;
        j ^= bit;
        if (i < j) { std::swap(x[2 * i], x[2 * j]); std::swap(x[2 * i + 1], x[2 * j + 1]); }
    }
    // Twiddle-major: each twiddle is loaded once per stage.
    for (int len = 2; len <= n; len <<= 1) {
        const int step = 512 / len, half = len / 2;
        for (int k = 0; k < half; ++k) {
            const float wr = tw[2 * k * step], wi = inverse ? tw[2 * k * step + 1] : -tw[2 * k * step + 1];
            for (int i = k; i < n; i += len) {
                float* a = x + 2 * i;
                float* b = x + 2 * (i + half);
                const float br = b[0] * wr - b[1] * wi, bi = b[0] * wi + b[1] * wr;
                b[0] = a[0] - br; b[1] = a[1] - bi;
                a[0] += br; a[1] += bi;
            }
        }
    }
}

// Bins 0..256 (interleaved) of 512 real samples, from a 256-point complex FFT
// of the samples paired as (even, odd). `x` is overwritten.
void real_fft512(float* x, float* spectrum, const ChotuFloats& tw) {
    fft(x, 256, false, tw);
    for (int k = 0; k <= 256; ++k) {
        const int a = k & 255, b = (256 - k) & 255;
        // Even part (Z[k] + conj Z[256-k]) / 2, odd part (Z[k] - conj Z[256-k]) / 2i.
        const float zr = x[2 * a], zi = x[2 * a + 1], cr = x[2 * b], ci = -x[2 * b + 1];
        const float er = 0.5f * (zr + cr), ei = 0.5f * (zi + ci);
        const float odd_r = 0.5f * (zi - ci), odd_i = -0.5f * (zr - cr);
        const float wr = k < 256 ? tw[2 * k] : -1.0f, wi = k < 256 ? -tw[2 * k + 1] : 0.0f;
        spectrum[2 * k] = er + (odd_r * wr - odd_i * wi);
        spectrum[2 * k + 1] = ei + (odd_r * wi + odd_i * wr);
    }
}

// Unnormalized inverse of real_fft512: 512 real samples from Hermitian bins
// 0..256, through a 256-point complex inverse FFT.
void real_ifft512(const float* spectrum, float* x, const ChotuFloats& tw) {
    for (int k = 0; k < 256; ++k) {
        const float xr = spectrum[2 * k], xi = spectrum[2 * k + 1];
        const float cr = spectrum[2 * (256 - k)], ci = -spectrum[2 * (256 - k) + 1];
        const float dr = xr - cr, di = xi - ci, c = tw[2 * k], s = tw[2 * k + 1];
        const float odd_r = dr * c - di * s, odd_i = dr * s + di * c;
        x[2 * k] = (xr + cr) - odd_i;
        x[2 * k + 1] = (xi + ci) + odd_r;
    }
    fft(x, 256, true, tw);
}

// Chotu's own matrix kernel, tuned for its Q4_0 weights on the S3 (Atom keeps
// atom_matrix, tuned for its F32 network).
// Rows [first, first + count) of a tile, transposed and zero-padded:
// xt[stride][height].
struct TilePart { const float* xt; size_t height, count, first; };

// Outputs [o0, o1) for the tile's parts. Four outputs per pass: their weight
// rows are expanded contiguously into a small internal buffer, once for all
// parts, and multiply each part in one call, w[4][stride] . xt -> [4][height].
// Writes to cached PSRAM that scatter across lines measured ~20 cycles each
// on the S3, so all hot writes here are contiguous and internal.
void matrix_tile(const AtomMatrix& w, const TilePart* parts, int part_count, size_t stride, int o0, int o1,
                 const float* bias, bool accumulate, float* y) {
    constexpr int kChunk = 4;
    size_t height = 0;
    for (int p = 0; p < part_count; ++p) height = std::max(height, parts[p].height);
    ScratchBuffer scratch(sizeof(float) * kChunk * (stride + height));
    float* weights = static_cast<float*>(scratch.data); // [kChunk][stride]
    float* results = weights + kChunk * stride;          // [kChunk][part height]
    std::fill_n(weights, kChunk * stride, 0.0f);         // padding stays zero
    std::unique_ptr<ScratchBuffer> spill_buffer;         // types expanded through ggml
    const auto type = static_cast<ggml_type>(w.type);
    if (w.row_bytes == 0 || (type != GGML_TYPE_F32 && type != GGML_TYPE_F16 && type != GGML_TYPE_Q8_0 &&
                             type != GGML_TYPE_Q4_0))
        spill_buffer = std::make_unique<ScratchBuffer>((w.in + 512) * sizeof(float), ScratchMemoryKind::Psram);
    float* spill = spill_buffer ? static_cast<float*>(spill_buffer->data) : nullptr;
    for (int c0 = o0; c0 < o1; c0 += kChunk) {
        const int width = std::min(kChunk, o1 - c0);
        for (int j = 0; j < width; ++j) atom_matrix_row(w, c0 + j, weights + j * stride, spill);
        for (int p = 0; p < part_count; ++p) {
            const TilePart& part = parts[p];
            if (part.count == 0) continue;
            atom_multiply(weights, part.xt, results, kChunk, static_cast<int>(stride), static_cast<int>(part.height));
            for (size_t t = 0; t < part.count; ++t) {
                float* dst = y + (part.first + t) * w.out + c0;
                for (int j = 0; j < width; ++j) {
                    float v = results[j * part.height + t];
                    if (bias) v += bias[c0 + j];
                    dst[j] = accumulate ? dst[j] + v : v;
                }
            }
        }
    }
}

std::unique_ptr<ScratchBuffer> try_scratch(size_t bytes, ScratchMemoryKind kind) {
    try { return std::make_unique<ScratchBuffer>(bytes, kind); } catch (const std::bad_alloc&) { return nullptr; }
}

// Inputs are loaded in balanced tiles, transposed: every output reads the
// whole tile. Weight rows are expanded once per tile (Q4_0 ~8 cycles a value
// on the S3, against ~1.7 per multiply-add), so tiles are made tall: up to
// 20 KB in internal RAM (which coexists with audio playback) plus, for more
// rows, a second 20 KB part in PSRAM. The product reads that part about as
// fast while it stays in the data cache (one 48 KB PSRAM tile measured ~0.33
// cycles per multiply-add slower); only its transposing fill is slower.
// Within a ParallelScope both cores load half of each tile and compute half
// of its outputs. Results do not depend on tiling or the split.
void chotu_matrix(const AtomMatrix& w, int rows, const AtomRowLoader& load, const float* bias,
                 bool accumulate, float* y) {
    if (rows < 1) return;
    // kPartRows bounds each core's [4][height] result buffer.
    constexpr size_t kTileBytes = 20 * 1024, kPartRows = 128;
    const size_t stride = (w.in + 3) & ~size_t(3), total = static_cast<size_t>(rows);
    auto rows_in = [&](size_t bytes) { return std::clamp<size_t>(bytes / (sizeof(float) * stride), 1, kPartRows); };
    auto bytes_for = [&](size_t part_rows) { return ((std::min(part_rows, total) + 3) & ~size_t(3)) * stride * sizeof(float); };
    // Internal RAM, smaller parts if it is fragmented, else a single PSRAM part.
    size_t near_rows = 0, far_rows = 0;
    std::unique_ptr<ScratchBuffer> own_near;
    for (size_t bytes : {kTileBytes, kTileBytes * 3 / 4, kTileBytes / 2}) {
        near_rows = rows_in(bytes);
        if ((own_near = try_scratch(bytes_for(near_rows), ScratchMemoryKind::InternalRequired))) break;
    }
    if (own_near) {
        if (total > near_rows) far_rows = rows_in(kTileBytes);
    } else {
        near_rows = rows_in(kTileBytes);
        own_near = std::make_unique<ScratchBuffer>(bytes_for(near_rows), ScratchMemoryKind::Psram);
    }
    float* near = static_cast<float*>(own_near->data);
    const size_t tiles = (total + near_rows + far_rows - 1) / (near_rows + far_rows);
    const size_t tile = (total + tiles - 1) / tiles, near_count = std::min(tile, near_rows);
    // Extra columns are zero or left over from the previous tile, and never stored.
    const size_t near_height = (near_count + 3) & ~size_t(3), far_height = (tile - near_count + 3) & ~size_t(3);
    float* far = nullptr;
    std::unique_ptr<ScratchBuffer> own_far;
    if (far_height) {
        own_far = std::make_unique<ScratchBuffer>(far_height * stride * sizeof(float), ScratchMemoryKind::Psram);
        far = static_cast<float*>(own_far->data);
        std::fill_n(far, far_height * stride, 0.0f);
    }
    std::fill_n(near, near_height * stride, 0.0f); // padding rows stay zero
    for (size_t t = 0; t < total; t += tile) {
        const size_t count = std::min(tile, total - t), in_near = std::min(count, near_count);
        // Tile rows first + [r0, r1) into a part with `height` columns.
        auto fill_part = [&](size_t first, float* part, size_t height, int r0, int r1) {
            ScratchBuffer row_buffer(w.in * sizeof(float));
            auto* row = static_cast<float*>(row_buffer.data);
            for (int r = r0; r < r1; ++r) {
                load(static_cast<int>(t + first) + r, row);
                for (int c = 0; c < w.in; ++c) part[c * height + r] = row[c];
            }
        };
        // Each part is split between the cores on its own: far rows fill
        // slower, and an uneven split left one core waiting.
        auto fill = [&](bool split) {
            auto run = [&](size_t rows_here, const std::function<void(int, int)>& fn) {
                if (split) parallel_for(static_cast<int>(rows_here), fn);
                else fn(0, static_cast<int>(rows_here));
            };
            run(in_near, [&](int r0, int r1) { fill_part(0, near, near_height, r0, r1); });
            if (count > in_near) run(count - in_near, [&](int r0, int r1) { fill_part(in_near, far, far_height, r0, r1); });
        };
        const TilePart parts[2] = {{near, near_height, in_near, 0}, {far, far_height, count - in_near, in_near}};
        auto compute = [&](int o0, int o1) {
            matrix_tile(w, parts, far ? 2 : 1, stride, o0, o1, bias, accumulate, y + t * w.out);
        };
        if (count * w.in * w.out < 65536) { fill(false); compute(0, w.out); continue; }
        fill(true);
        parallel_for(w.out, compute);
    }
}

} // namespace

void chotu_set_probe(ChotuProbe probe_fn, void* user) { g_probe = probe_fn; g_probe_user = user; }

void ChotuModel::dense_into(const std::string& name, int rows, int in, int out, const AtomRowLoader& load,
                           float* y, bool accumulate) const {
    AtomMatrix matrix{nullptr, GGML_TYPE_F32, in, out, in * sizeof(float)};
    size_t size;
    if (auto it = matrices_.find(name); it != matrices_.end()) {
        const Packed& m = it->second;
        matrix.data = m.bytes.data(); matrix.type = m.type;
        matrix.row_bytes = m.flat ? 0 : m.bytes.size() / out;
        size = m.size;
    } else { // one-row matrices count as 1-D and are read as F32
        matrix.data = w(name).data();
        size = w(name).size();
    }
    if (size != static_cast<size_t>(in) * out) throw std::logic_error("Chotu matrix shape mismatch: " + name);
    const size_t stem = name.size() - 6;
    const bool biased = name.size() > 6 && name.compare(stem, 6, "weight") == 0;
    const float* bias = biased ? w(name.substr(0, stem) + "bias").data() : nullptr;
    if (g_probe) {
        // Calibration (tools/quant_calibrate) records each input as "x:<name>".
        Values x(static_cast<size_t>(rows) * in);
        for (int r = 0; r < rows; ++r) load(r, x.data() + static_cast<size_t>(r) * in);
        probe(("x:" + name).c_str(), x);
        chotu_matrix(matrix, rows, [&](int r, float* row) { std::copy_n(x.data() + static_cast<size_t>(r) * in, in, row); },
                    bias, accumulate, y);
    } else {
        chotu_matrix(matrix, rows, load, bias, accumulate, y);
    }
}

Values ChotuModel::dense(const Values& x, int rows, int in, int out, const std::string& name) const {
    Values y(static_cast<size_t>(rows) * out);
    dense_into(name, rows, in, out, [&](int r, float* row) { std::copy_n(x.data() + static_cast<size_t>(r) * in, in, row); },
               y.data());
    return y;
}

void ChotuState::reset() {
    enc_kv.assign(4 * 2 * 4 * 60 * 24, 0.0f);
    dec_kv.assign(4 * 2 * 4 * 122 * 40, 0.0f);
    stem.fill(0); conv.fill(0); ola_tail.fill(0);
    phase = 0; enc_pos = dec_pos = noise_pos = 0;
}

const ChotuFloats& ChotuModel::w(const std::string& name) const {
    auto it = weights_.find(name);
    if (it == weights_.end()) throw std::runtime_error("missing Chotu tensor: " + name);
    return it->second;
}
const float* ChotuModel::voice(int index) const {
    if (index < 0 || index >= kVoices) throw std::invalid_argument("invalid Chotu voice");
    return w("voices").data() + index * kVoiceWidth;
}

void ChotuModel::load(const std::string& path) {
    ModelLoader loader;
    if (!loader.open(path)) throw std::runtime_error("could not open Chotu GGUF");
    if (loader.get_string("general.architecture") != "chotu-tts-v0.3" ||
        loader.get_i32("chotu.layout_version") != 1)
        throw std::runtime_error("incompatible Chotu GGUF");
    if (!loader.select({})) throw std::runtime_error("could not load Chotu weights");
    // Matrices stay as stored (lossy GGUFs from tools/quantize_chotu.py are
    // 4-8x smaller than F32) and are expanded row by row where used: this
    // saves PSRAM and, more importantly, PSRAM bandwidth. Everything else is
    // read as F32. The math is F32 either way.
    Index<ChotuFloats> loaded;
    Index<Packed> matrices;
    for (const auto& name : loader.tensor_names()) {
        ggml_tensor* t = loader.get_tensor(name);
        const bool matrix = name == "voc.phi" || name == "voc.bap" ||
            (ggml_n_dims(t) >= 2 && name.size() > 7 && name.compare(name.size() - 7, 7, ".weight") == 0 &&
             name.find("dwconv") == std::string::npos);
        const Name key(name.data(), name.size());
        if (!matrix) { loader.read_f32(name, "chotu", loaded[key]); continue; }
        Packed& m = matrices[key];
        m.type = t->type;
        m.bytes.resize(ggml_nbytes(t));
        ggml_backend_tensor_get(t, m.bytes.data(), 0, m.bytes.size());
        const std::string flat = "chotu.flat." + name, pad = "chotu.pad." + name;
        m.flat = loader.has_key(flat);
        m.size = m.flat ? loader.get_i32(flat)
            : loader.has_key(pad) ? ggml_nelements(t) / t->ne[0] * loader.get_i32(pad) : ggml_nelements(t);
    }
    weights_.swap(loaded);
    matrices_.swap(matrices);
    if (w("voices").size() != kVoices * kVoiceWidth) throw std::runtime_error("Chotu voice table mismatch");
    // The GGUF voice names array is informational; the order is fixed by the converter.
    voices_ = {"af_heart", "af_bella", "af_nicole", "am_adam", "am_fenrir", "am_michael", "bf_emma", "bm_lewis"};
    twiddles_.resize(512);
    for (int k = 0; k < 256; ++k) {
        twiddles_[2 * k] = static_cast<float>(std::cos(2 * M_PI * k / 512));
        twiddles_[2 * k + 1] = static_cast<float>(std::sin(2 * M_PI * k / 512));
    }
    mem_trace_heap("Chotu weights loaded");
    runtime_log("[Chotu] loaded %zu matrices and %zu F32 tensors\n", matrices_.size(), weights_.size());
}

void ChotuModel::step(const std::vector<int32_t>& ids, int commit, const float* voice,
                      ChotuState& state, std::vector<float>& audio) const {
    if (ids.empty() || commit < 1 || commit > static_cast<int>(ids.size()))
        throw std::invalid_argument("invalid Chotu chunk");
    int committed = 0;
    Values head = predict(ids, commit, voice, state, committed);
    vocode(std::move(head), committed, voice, state, audio);
    state.enc_pos += commit;
    state.dec_pos += committed;
    state.noise_pos += committed;
}

ChotuFloats ChotuModel::predict(const std::vector<int32_t>& ids, int commit, const float* voice,
                                ChotuState& state, int& committed) const {
    const int rows = static_cast<int>(ids.size());

    // ── Encoder: 4 weight-tied loops over 96 channels ──
    Values x(static_cast<size_t>(rows) * 96);
    const auto& emb = w("emb");
    for (int r = 0; r < rows; ++r) {
        const int id = std::clamp<int32_t>(ids[r], 0, 178);
        for (int c = 0; c < 96; ++c) x[r * 96 + c] = emb[id * 96 + c] + voice[c];
    }
    probe("enc_x0", x);
    const Attention enc{96, 4, 24, 60, 2};
    const auto enc_rope = rope_table(rows, state.enc_pos, w("enc.rope_freq"));
    const auto& enc_loop_emb = w("enc.loop_emb");
    // Each norm and gate is applied while its matrix loads input rows, and
    // residuals are added as outputs are stored: no intermediate arrays.
    const auto &enc_norm1_gain = w("enc.norm1.weight"), &enc_norm1_bias = w("enc.norm1.bias"),
               &enc_norm2_gain = w("enc.norm2.weight"), &enc_norm2_bias = w("enc.norm2.bias");
    Values enc_qkv(static_cast<size_t>(rows) * 288), enc_u(static_cast<size_t>(rows) * 384);
    for (int loop = 0; loop < 4; ++loop) {
        const float* loop_emb = enc_loop_emb.data() + loop * 96;
        dense_into("enc.qkv.weight", rows, 96, 288, [&](int r, float* row) {
            for (int c = 0; c < 96; ++c) row[c] = x[r * 96 + c] + loop_emb[c];
            layer_norm(row, 96, enc_norm1_gain.data(), enc_norm1_bias.data());
        }, enc_qkv.data());
        const Values a = attention(enc, enc_qkv, rows, rows, commit, state.enc_pos, enc_rope,
                                   w("enc.sink").data() + loop * 2 * 4 * 2 * 24,
                                   state.enc_kv.data() + loop * 2 * 4 * 60 * 24);
        if (loop == 0) probe("enc_attn0", a);
        dense_into("enc.out.weight", rows, 96, 96, copy_rows(a.data(), 96, 96), x.data(), true);
        dense_into("enc.up.weight", rows, 96, 384, [&](int r, float* row) {
            std::copy_n(x.data() + r * 96, 96, row);
            layer_norm(row, 96, enc_norm2_gain.data(), enc_norm2_bias.data());
        }, enc_u.data());
        dense_into("enc.down.weight", rows, 192, 96, [&](int r, float* row) {
            const float* u = enc_u.data() + r * 384;
            silu_into(u, u + 192, row, 192);
        }, x.data(), true);
        probe(("enc_loop" + std::to_string(loop)).c_str(), x);
    }

    Values().swap(enc_qkv);
    Values().swap(enc_u);

    // ── Durations: exp of a clipped log, rounded half-to-even, at least 1 ──
    Values hidden = dense(x, rows, 96, 32, "dur.0.weight");
    for (float& v : hidden) v = silu(v);
    Values dur_log = dense(hidden, rows, 32, 1, "dur.2.weight");
    probe("dur_log", dur_log);
    std::vector<int> dur(rows), end(rows);
    for (int r = 0; r < rows; ++r) {
        dur[r] = std::max(1, static_cast<int>(std::nearbyint(std::exp(std::clamp(dur_log[r], 0.0f, 4.5f)))));
        end[r] = dur[r] + (r ? end[r - 1] : 0);
    }
    { Values d(dur.begin(), dur.end()); probe("dur_frames", d); }
    committed = end[commit - 1];
    // Only the committed frames and one lookahead frame are used. Decoder
    // rows see 4 frames ahead per loop, so those depend on at most 16 more
    // frames; later lookahead frames would be computed and discarded.
    const int frames = std::min(end.back(), committed + 1 + 4 * 4);

    // ── Decoder input: token state plus 6 in-token position features ──
    Values dec_in(static_cast<size_t>(frames) * 102);
    for (int f = 0, tok = 0; f < frames; ++f) {
        while (f >= end[tok]) ++tok;
        const int d = dur[tok], pos = f - (end[tok] - d);
        float* row = dec_in.data() + static_cast<size_t>(f) * 102;
        std::copy_n(x.data() + tok * 96, 96, row);
        const float rel = d > 1 ? pos / std::max(d - 1.0f, 1.0f) : 0.5f;
        row[96] = rel; row[97] = rel * rel;
        row[98] = std::min<float>(pos, 10) / 10; row[99] = std::min<float>(d - 1 - pos, 10) / 10;
        row[100] = std::log(static_cast<float>(d));
        row[101] = std::tanh((static_cast<float>(f) + static_cast<float>(state.dec_pos)) / 300);
    }
    probe("dec_in", dec_in);
    const Values spk(voice + 96, voice + kVoiceWidth);
    Values spk_proj = dense(spk, 1, 128, 160, "dec.spk.weight");
    Values film = dense(spk, 1, 128, 16, "dec.film0.weight");
    for (float& v : film) v = silu(v);
    film = dense(film, 1, 16, 1280, "dec.film2.weight"); // [loop][scale/shift][160]
    Values y = dense(dec_in, frames, 102, 160, "dec.in.weight");
    Values().swap(dec_in);
    for (int f = 0; f < frames; ++f)
        for (int c = 0; c < 160; ++c) y[f * 160 + c] += spk_proj[c];
    probe("dec_x0", y);
    const Attention dec{160, 4, 40, 122, 4};
    const auto dec_rope = rope_table(frames, state.dec_pos, w("dec.rope_freq"));
    const auto &dec_loop_emb = w("dec.loop_emb"), &norm1_gain = w("dec.norm1.weight"),
               &norm1_bias = w("dec.norm1.bias");
    // Loop L must produce the rows that later loops still read: n + 1 rows
    // after the last loop, 4 more per earlier loop (their attention keys).
    auto needed = [&](int loop) { return std::min(frames, committed + 1 + 4 * (3 - loop)); };
    const auto &norm2_gain = w("dec.norm2.weight"), &norm2_bias = w("dec.norm2.bias");
    // The feed-forward's 640-wide middle is computed a block of frames at a time.
    Values qkv(static_cast<size_t>(frames) * 480), u(static_cast<size_t>(std::min(frames, kUpBlock)) * 640);
    for (int loop = 0; loop < 4; ++loop) {
        const int keys = loop ? needed(loop - 1) : frames, rows_out = needed(loop);
        const float *loop_emb = dec_loop_emb.data() + loop * 160, *scale = film.data() + loop * 320,
                    *shift = scale + 160;
        dense_into("dec.qkv.weight", keys, 160, 480, [&](int f, float* row) {
            const float* src = y.data() + static_cast<size_t>(f) * 160;
            for (int c = 0; c < 160; ++c) row[c] = src[c] + loop_emb[c];
            layer_norm(row, 160, norm1_gain.data(), norm1_bias.data());
            for (int c = 0; c < 160; ++c) row[c] = row[c] * (1 + scale[c]) + shift[c];
        }, qkv.data());
        {
            const Values a = attention(dec, qkv, keys, rows_out, committed, state.dec_pos, dec_rope,
                                       w("dec.sink").data() + loop * 2 * 4 * 2 * 40,
                                       state.dec_kv.data() + loop * 2 * 4 * 122 * 40);
            dense_into("dec.out.weight", rows_out, 160, 160, copy_rows(a.data(), 160, 160), y.data(), true);
        }
        for_blocks(rows_out, kUpBlock, [&](int f0, int count) {
            float* rows_y = y.data() + static_cast<size_t>(f0) * 160;
            dense_into("dec.up.weight", count, 160, 640, [&](int f, float* row) {
                std::copy_n(rows_y + f * 160, 160, row);
                layer_norm(row, 160, norm2_gain.data(), norm2_bias.data());
            }, u.data());
            dense_into("dec.down.weight", count, 320, 160, [&](int f, float* row) {
                const float* src = u.data() + f * 640;
                silu_into(src, src + 320, row, 320);
            }, rows_y, true);
        });
        probe(("dec_loop" + std::to_string(loop)).c_str(), y);
        if (runtime_cancelled()) throw std::runtime_error("Chotu cancelled");
    }
    Values().swap(qkv);
    Values head = dense(y, needed(3), 160, 88, "head.weight");
    probe("head", head);
    return head;
}

void ChotuModel::vocode(Values head, int n, const float* voice, ChotuState& state,
                        std::vector<float>& audio) const {
    const int head_rows = static_cast<int>(head.size() / 88);

    // ── Vocoder features: committed frames plus one lookahead frame ──
    // [log-f0 | voicing | mcep/4 (48) | band aperiodicity (5) | latent (32) | extra]
    Values feat(static_cast<size_t>(n + 4) * 88), lf0(n), voicing(n), mcep(static_cast<size_t>(n) * 48),
        bap(static_cast<size_t>(n) * 5);
    std::copy(state.stem.begin(), state.stem.end(), feat.begin());
    const auto &mcep_std = w("mcep_std"), &mcep_mean = w("mcep_mean");
    for (int f = 0; f < n + 1 && f < head_rows; ++f) {
        const float* hr = head.data() + static_cast<size_t>(f) * 88;
        float* row = feat.data() + static_cast<size_t>(f + 3) * 88;
        const float l = std::clamp(hr[0] * 0.32925286889076233f + 4.953090667724609f, 3.85f, 6.2f);
        const float v = std::clamp(sigmoid(hr[1]), 0.0f, 1.0f);
        row[0] = (l - 5.2f) * 2.5f; row[1] = v;
        for (int c = 0; c < 48; ++c) row[2 + c] = (hr[2 + c] * mcep_std[c] + mcep_mean[c]) * 0.25f;
        for (int c = 0; c < 5; ++c) row[50 + c] = sigmoid(hr[50 + c]) * 0.97f + 0.03f;
        for (int c = 0; c < 33; ++c) row[55 + c] = hr[55 + c];
        if (f == n) break;
        lf0[f] = l; voicing[f] = v;
        for (int c = 0; c < 48; ++c) mcep[f * 48 + c] = hr[2 + c] * mcep_std[c] + mcep_mean[c];
        std::copy_n(row + 50, 5, bap.data() + f * 5);
    }
    Values().swap(head);
    probe("voc_feat", feat);
    std::copy_n(feat.data() + static_cast<size_t>(n) * 88, 3 * 88, state.stem.begin());

    // Causal stem conv (3 past frames, 1 lookahead) then channel LayerNorm.
    // The 5 taps of frame f are 440 contiguous features starting at row f,
    // so it is one matrix over overlapping input rows.
    Values z(static_cast<size_t>(n) * 120);
    dense_into("voc.stem.weight", n, 440, 120, copy_rows(feat.data(), 440, 88), z.data());
    const auto &stem_gain = w("voc.stem_norm.weight"), &stem_shift = w("voc.stem_norm.bias");
    for_rows(n, [&](int f) { layer_norm(z.data() + static_cast<size_t>(f) * 120, 120, stem_gain.data(), stem_shift.data()); });
    Values().swap(feat);
    probe("voc_stem", z);
    const Values spk(voice + 96, voice + kVoiceWidth);
    Values vfilm = dense(spk, 1, 128, 16, "voc.film0.weight");
    for (float& v : vfilm) v = silu(v);
    vfilm = dense(vfilm, 1, 16, 960, "voc.film2.weight"); // [block][scale/shift][120]

    // Four ConvNeXt blocks: causal depthwise k=7 with dilation 1, 2, 4, 8.
    // The depthwise conv, norm and FiLM run as pw1 loads its rows; SiLU as
    // pw2 loads its rows. Frames only read earlier ones, so the residual can
    // be added in place, a block of frames at a time from the last one back.
    Values inner(static_cast<size_t>(std::min(n, kInnerBlock)) * 240); // pw1 output, 240 wide
    Values carry(48 * 120);
    for (int b = 0, offset = 0; b < 4; ++b) {
        const std::string p = "voc.blocks." + std::to_string(b) + ".";
        const int dil = 1 << b, tail = 6 * dil;
        float* past = state.conv.data() + offset * 120; // the `tail` frames before z
        offset += tail;
        // This block's last `tail` input frames, for the next call.
        const int kept = std::max(0, tail - n);
        std::copy_n(past + (tail - kept) * 120, kept * 120, carry.data());
        std::copy_n(z.data() + static_cast<size_t>(n - (tail - kept)) * 120, (tail - kept) * 120, carry.data() + kept * 120);
        const auto &dw = w(p + "dwconv.weight"), &dw_bias = w(p + "dwconv.bias"),
                   &gain = w(p + "norm.weight"), &shift = w(p + "norm.bias");
        for_blocks(n, kInnerBlock, [&](int f0, int count) {
            dense_into(p + "pw1.weight", count, 120, 240, [&](int r, float* row) {
                std::copy_n(dw_bias.data(), 120, row);
                for (int k = 0; k < 7; ++k) {
                    const int i = f0 + r + k * dil;
                    const float* src = i < tail ? past + i * 120 : z.data() + static_cast<size_t>(i - tail) * 120;
                    for (int c = 0; c < 120; ++c) row[c] += dw[c * 7 + k] * src[c];
                }
                layer_norm(row, 120, gain.data(), shift.data());
                for (int c = 0; c < 120; ++c) row[c] = row[c] * (1 + vfilm[b * 240 + c]) + vfilm[b * 240 + 120 + c];
            }, inner.data());
            dense_into(p + "pw2.weight", count, 240, 120, [&](int r, float* row) {
                silu_into(inner.data() + r * 240, nullptr, row, 240);
            }, z.data() + static_cast<size_t>(f0) * 120, true);
        });
        std::copy_n(carry.data(), tail * 120, past);
        probe(("voc_block" + std::to_string(b)).c_str(), z);
    }
    const auto &out_gain = w("voc.out_norm.weight"), &out_shift = w("voc.out_norm.bias");
    for_rows(n, [&](int f) { layer_norm(z.data() + static_cast<size_t>(f) * 120, 120, out_gain.data(), out_shift.data()); });
    Values g0 = dense(z, n, 120, 48, "voc.head0.weight");
    for (float& v : g0) v = 0.5f * v * (1 + std::erf(v * 0.70710678f));
    Values creak = dense(g0, n, 48, 1, "voc.creak.weight");
    Values tilt = dense(z, n, 120, 1, "voc.tilt.weight");
    for (int f = 0; f < n; ++f) {
        creak[f] = sigmoid(creak[f]) * 0.15f * voicing[f];
        tilt[f] = sigmoid(tilt[f] + 1.5f) * 0.435f + 0.55f;
    }
    probe("voc_tilt", tilt);
    Values().swap(z);

    // ── Source-filter synthesis per frame, 512-point FFT, 300-sample OLA ──
    // Frames are independent given their starting pulse phase, so each block
    // computes its filters and is rendered on both cores; the overlap-add
    // stays in order. Probes see all frames as one block.
    const auto &window = w("voc.window"), &noise_re_table = w("voc.noise_re"), &noise_im_table = w("voc.noise_im"),
               &creak_re_table = w("voc.creak_re"), &creak_im_table = w("voc.creak_im");
    std::vector<float> phase(n + 1, state.phase);
    float sum = 0;
    for (int f = 0; f < n; ++f) {
        sum += wrap(std::exp(std::clamp(lf0[f], 3.85f, 6.2f)) * 0.0002617993741296232f * 300.0f);
        phase[f + 1] = state.phase + sum;
    }
    const bool probing = g_probe != nullptr;
    const int most = probing ? n : std::min(n, kRenderBlock);
    Values block(static_cast<size_t>(most) * 512), h2(static_cast<size_t>(most) * 771),
        env(static_cast<size_t>(most) * 514), ap(static_cast<size_t>(most) * 257);
    Values pulses, pulse_a, pulse_b, spec_a, spec_b;
    if (probing) {
        pulses.resize(static_cast<size_t>(n) * 512);
        for (Values* v : {&pulse_a, &pulse_b, &spec_a, &spec_b}) v->resize(static_cast<size_t>(n) * 257);
    }
    // Frame f, the b-th of its block. buffer: 512 samples, then 257 bins.
    auto render = [&](int f, int b, float* buffer) {
        // Restrict pointers and hoisted per-frame values let the unrolled
        // loops below overlap independent float chains.
        float *__restrict samples = buffer, *__restrict spec = buffer + 512;
        const float* __restrict win = window.data();
        // Band-limited pulse train: closed-form sum of N tilted harmonics.
        const float f0 = std::exp(std::clamp(lf0[f], 3.85f, 6.2f));
        const float omega = f0 * 0.0002617993741296232f;
        const float harmonics = std::max(1.0f, std::floor(10800.0f * (1.0f / f0)));
        const float a = tilt[f], a2 = a * a, an = std::pow(a, harmonics);
        const float gain = 1.0f / std::sqrt(a2 * 0.5f * (1 - an * an) / (1 - a2) + 1e-8f);
        const float phi = wrap(phase[f]), amplitude = gain * voicing[f];
        for (int i = 0; i < 512; i += 4) { // four lanes (see fast_exp4)
            float t[4], tn[4], s1[4], c1[4], sn[4], cn[4], num[4], den[4], q[4];
            FOUR_LANES t[l] = phi + omega * static_cast<float>(i + l);
            FOUR_LANES tn[l] = harmonics * t[l];
            // cos((N + 1) t) from the angle sum: two sincos per sample, not three cos.
            fast_sincos4(t, s1, c1);
            fast_sincos4(tn, sn, cn);
            FOUR_LANES num[l] = a * c1[l] - a2 - an * a * (cn[l] * c1[l] - sn[l] * s1[l]) + an * a2 * cn[l];
            FOUR_LANES den[l] = 1 - 2 * a * c1[l] + a2;
            fast_reciprocal4(den, q);
            FOUR_LANES samples[i + l] = num[l] * q[l] * amplitude * win[i + l];
        }
        if (probing) std::copy_n(samples, 512, pulses.data() + static_cast<size_t>(f) * 512);
        real_fft512(samples, spec, twiddles_);
        if (probing) for (int k = 0; k < 257; ++k) { pulse_a[f * 257 + k] = spec[2 * k]; pulse_b[f * 257 + k] = spec[2 * k + 1]; }

        const int64_t index = (state.noise_pos + f) * 7;
        const float* noise_re = noise_re_table.data() + (index % 64) * 257;
        const float* noise_im = noise_im_table.data() + (index % 64) * 257;
        const float* creak_re = creak_re_table.data() + (index % 32) * 257;
        const float* creak_im = creak_im_table.data() + (index % 32) * 257;
        const float* e = env.data() + static_cast<size_t>(b) * 514;
        const float* hh = h2.data() + static_cast<size_t>(b) * 771;
        const float level = sigmoid((mcep[f * 48] + 9.0f) * 1.5f), voiced = voicing[f], creaky = creak[f];
        const float* __restrict aperiodic = ap.data() + static_cast<size_t>(b) * 257;
        // Bin k's filter; bins 0..255 four lanes at a time (see fast_exp4).
        auto filter = [&](int k, float m, float s, float c, float noise_gain) {
            const float re = m * (hh[k] + 1), im = m * hh[257 + k];
            const float fr = re * c - im * s, fi = re * s + im * c;
            const float aper = 1 - voiced * (1 - std::clamp(aperiodic[k], 0.03f, 1.0f));
            const float noise = m * aper * noise_gain;
            const float pa = spec[2 * k] + creaky * creak_re[k], pb = spec[2 * k + 1] + creaky * creak_im[k];
            spec[2 * k] = pa * fr - pb * fi + noise_re[k] * noise;
            spec[2 * k + 1] = pa * fi + pb * fr + noise_im[k] * noise;
        };
        for (int k = 0; k < 256; k += 4) {
            float x[4], m[4], angle[4], s[4], c[4], y[4], gain[4];
            FOUR_LANES x[l] = std::clamp(e[k + l], -12.0f, 6.0f);
            FOUR_LANES angle[l] = e[257 + k + l] * 0.06771985441446304f;
            FOUR_LANES y[l] = std::clamp(hh[514 + k + l], -4.0f, 3.0f);
            fast_exp4(x, m);
            fast_sincos4(angle, s, c);
            fast_exp4(y, gain);
            FOUR_LANES filter(k + l, m[l] * level, s[l], c[l], gain[l]);
        }
        {
            float s, c;
            fast_sincos(e[257 + 256] * 0.06771985441446304f, s, c);
            filter(256, fast_exp(std::clamp(e[256], -12.0f, 6.0f)) * level, s, c,
                   fast_exp(std::clamp(hh[514 + 256], -4.0f, 3.0f)));
        }
        if (probing) for (int k = 0; k < 257; ++k) { spec_a[f * 257 + k] = spec[2 * k]; spec_b[f * 257 + k] = spec[2 * k + 1]; }
        // Imaginary DC/Nyquist parts do not reach the real output.
        spec[1] = spec[513] = 0;
        real_ifft512(spec, samples, twiddles_);
        float* frame_out = block.data() + static_cast<size_t>(b) * 512;
        for (int i = 0; i < 512; ++i) frame_out[i] = samples[i] * 0.001953125f * win[i];
    };
    audio.reserve(audio.size() + static_cast<size_t>(n) * kHop);
    for (int f0 = 0; f0 < n; f0 += most) {
        const int count = std::min(most, n - f0);
        dense_into("voc.head2.weight", count, 48, 771, copy_rows(g0.data() + f0 * 48, 48, 48), h2.data());
        dense_into("voc.phi", count, 48, 514, copy_rows(mcep.data() + f0 * 48, 48, 48), env.data());
        dense_into("voc.bap", count, 5, 257, copy_rows(bap.data() + f0 * 5, 5, 5), ap.data());
        parallel_for(count, [&](int b0, int b1) {
            // Internal (4 KB per core): the FFT's scattered writes are slow in cached PSRAM.
            ScratchBuffer buffer(sizeof(float) * (1024 + 4));
            for (int b = b0; b < b1; ++b) render(f0 + b, b, static_cast<float*>(buffer.data));
        });
        for (int b = 0; b < count; ++b) {
            const float* frame_out = block.data() + static_cast<size_t>(b) * 512;
            for (int i = 0; i < kHop; ++i) {
                const float s = frame_out[i] + (i < 212 ? state.ola_tail[i] : 0.0f);
                audio.push_back(std::clamp(s, -0.99f, 0.99f));
            }
            std::copy(frame_out + kHop, frame_out + 512, state.ola_tail.begin());
        }
    }
    if (probing) {
        probe("voc_head2", h2); probe("voc_pulse", pulses); probe("voc_pulse_a", pulse_a); probe("voc_pulse_b", pulse_b);
        probe("voc_spec_a", spec_a); probe("voc_spec_b", spec_b); probe("voc_frames", block);
    }
    state.phase = wrap(phase[n]);
}
} // namespace inflect
