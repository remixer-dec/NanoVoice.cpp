#include "atom_dsp_kernels.h"
#include <math.h>

// Arduino builds sketches at -Os; these inner loops dominate Atom's device
// time, so compile them for speed there. Host builds keep their own flags.
#if defined(ESP_PLATFORM)
#pragma GCC optimize("O2")
#endif
void inflect_atom_oscillator_c(const InflectAtomOscillatorBlock* b) {
    // A Q15 x Q15 product fits int32. Dropping its 7 lowest bits lets up to
    // 80 harmonics accumulate in int32 instead of an int64 memory accumulator.
    int32_t sum[60] = {0};
    const size_t samples = b->samples;
    const uint32_t* base = b->base_phases;
    const int16_t* sine = b->sine;
    for (size_t h = 0; h < b->harmonics; ++h) {
        const uint32_t order = b->orders[h], offset_step = b->offset_steps[h];
        const int32_t amplitude_step = b->amplitude_steps[h];
        uint32_t offset = b->offsets[h];
        int32_t amplitude = b->amplitudes[h];
        for (size_t s = 0; s < samples; ++s) {
            const int32_t value = sine[(order * base[s] + offset) >> 20];
            sum[s] += (value * (amplitude >> 16)) >> 7;
            amplitude += amplitude_step;
            offset += offset_step;
        }
    }
    for (size_t s = 0; s < samples; ++s) b->output[s] += (int64_t)sum[s] * 128;
}
void inflect_atom_fft1024_init(float* twiddles) {
    const double pi = 3.141592653589793;
    for (int k = 0; k < 512; ++k) {
        twiddles[2*k] = (float)cos(-2*pi*k/1024);
        twiddles[2*k+1] = (float)sin(-2*pi*k/1024);
    }
}
// In-place radix-2 complex FFT of n<=512 interleaved points. The 1024-point
// twiddle table covers every stage: exp(-2*pi*i*j/len) is entry j*1024/len.
static void fft_complex(float* w, int n, bool inverse, const float* twiddles) {
    for (int i = 1, j = 0; i < n; ++i) {
        int bit = n >> 1;
        for (; j & bit; bit >>= 1) j ^= bit;
        j ^= bit;
        if (i < j) {
            float r = w[2*i], im = w[2*i+1];
            w[2*i] = w[2*j]; w[2*i+1] = w[2*j+1];
            w[2*j] = r; w[2*j+1] = im;
        }
    }
    for (int len = 2; len <= n; len *= 2) {
        const int stride = 1024 / len;
        for (int start = 0; start < n; start += len) {
            for (int j = 0; j < len/2; ++j) {
                const int u = 2*(start+j), v = 2*(start+j+len/2), k = 2*j*stride;
                const float wr = twiddles[k], wi = inverse ? -twiddles[k+1] : twiddles[k+1];
                const float vr = w[v]*wr - w[v+1]*wi, vi = w[v]*wi + w[v+1]*wr;
                const float ur = w[u], ui = w[u+1];
                w[u] = ur + vr; w[u+1] = ui + vi;
                w[v] = ur - vr; w[v+1] = ui - vi;
            }
        }
    }
}
// Real input uses half the work: even/odd samples form one 512-point complex
// FFT, and X[k] = E[k] + W^k O[k] separates them (W = exp(-2*pi*i/1024)).
void inflect_atom_fft1024_c(const float* input,float* output,bool inverse,
                           float* work,const float* twiddles) {
    if (!inverse) {
        for (int n = 0; n < 1024; ++n) work[n] = input[n];
        fft_complex(work, 512, false, twiddles);
        for (int k = 0; k <= 512; ++k) {
            const int a = k % 512, b = (512 - k) % 512;
            const float zr = work[2*a], zi = work[2*a+1], cr = work[2*b], ci = -work[2*b+1];
            const float er = 0.5f*(zr + cr), ei = 0.5f*(zi + ci);
            // O = (Z - conj(Z'))/(2i)
            const float or_ = 0.5f*(zi - ci), oi = -0.5f*(zr - cr);
            const float wr = k < 512 ? twiddles[2*k] : -1.0f, wi = k < 512 ? twiddles[2*k+1] : 0.0f;
            output[2*k] = er + wr*or_ - wi*oi;
            output[2*k+1] = ei + wr*oi + wi*or_;
        }
        return;
    }
    // DC and Nyquist are real for a real signal; their imaginary parts are ignored.
    for (int k = 0; k < 512; ++k) {
        const int b = 512 - k;
        const float xr = input[2*k], xi = k ? input[2*k+1] : 0.0f;
        const float cr = input[2*b], ci = b < 512 ? -input[2*b+1] : 0.0f;
        // E = (X + conj(X'))/2, O = (X - conj(X')) * conj(W^k)/2, Z = E + iO.
        const float er = 0.5f*(xr + cr), ei = 0.5f*(xi + ci);
        const float dr = 0.5f*(xr - cr), di = 0.5f*(xi - ci);
        const float wr = twiddles[2*k], wi = -twiddles[2*k+1];
        const float or_ = dr*wr - di*wi, oi = dr*wi + di*wr;
        work[2*k] = er - oi;
        work[2*k+1] = ei + or_;
    }
    fft_complex(work, 512, true, twiddles);
    for (int n = 0; n < 1024; ++n) output[n] = work[n] / 512;
}
