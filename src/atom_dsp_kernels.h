#pragma once
// C-compatible, allocation-free contracts for host-supplied Atom DSP kernels.
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#ifdef __cplusplus
extern "C" {
#endif

// One block has <=60 samples and <=80 retained harmonics. Phases represent
// one turn as uint32_t, so all arithmetic intentionally wraps modulo 2^32.
// Amplitudes are nonnegative Q15.16, normalized to the renderer's block max.
// Output is ADDED to an int64 accumulator in Q30 (no intermediate saturation).
// The portable kernel sums a block in int32 after dropping each product's
// 7 lowest bits; device adapters may be exact.
// Input/output buffers must not alias; the sine table has exactly 4096 int16s.
typedef struct InflectAtomOscillatorBlock {
    const uint32_t* base_phases;
    size_t samples;
    const uint16_t* orders;
    const uint32_t* offsets;
    const uint32_t* offset_steps;
    const int32_t* amplitudes;
    const int32_t* amplitude_steps;
    size_t harmonics;
    const int16_t* sine;
    int64_t* output;
} InflectAtomOscillatorBlock;
typedef void (*InflectAtomOscillatorFn)(const InflectAtomOscillatorBlock* block);
void inflect_atom_oscillator_c(const InflectAtomOscillatorBlock* block);

// Forward: input[1024] real -> output[1026], 513 complex interleaved bins.
// Inverse: input[1026] -> output[1024] real, including the 1/1024 scale.
// Forward uses exp(-i*2*pi*k*n/N); inverse uses exp(+i*2*pi*k*n/N).
// Scratch has 2048 floats. Twiddles have 1024 floats (512 interleaved pairs).
// No buffer aliasing, allocation, windowing or additional normalization.
// An esp-dsp adapter must perform its own bit reversal and obey this layout.
typedef void (*InflectAtomFFT1024Fn)(const float* input, float* output,
                                    bool inverse, float* scratch,
                                    const float* twiddles);
void inflect_atom_fft1024_init(float* twiddles);
void inflect_atom_fft1024_c(const float* input, float* output, bool inverse,
                           float* scratch, const float* twiddles);
#ifdef __cplusplus
}
#endif
