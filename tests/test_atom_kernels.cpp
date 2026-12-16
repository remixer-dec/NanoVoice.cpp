#include "atom_dsp_kernels.h"
#include "atom_symbols.h"
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <stdexcept>

namespace {
constexpr double pi=3.141592653589793;
void require(bool ok,const char* message) {
    if(!ok) throw std::runtime_error(message);
}
void fft_test() {
    std::array<float,1024> twiddle,input,restored;
    std::array<float,1026> spectrum;
    std::array<float,2048> work;
    inflect_atom_fft1024_init(twiddle.data());
    // Known DFT: DC=256, a cosine at bin 37, and a sine at bin 113.
    for(int i=0;i<1024;++i)
        input[i]=static_cast<float>(0.25+0.5*std::cos(2*pi*37*i/1024)+0.125*std::sin(2*pi*113*i/1024));
    inflect_atom_fft1024_c(input.data(),spectrum.data(),false,work.data(),twiddle.data());
    for(int k=0;k<=512;++k) {
        double real=k==0?256:k==37?256:0;
        double imaginary=k==113?-64:0;
        require(std::abs(spectrum[2*k]-real)<1e-4,"forward real FFT layout/sign");
        require(std::abs(spectrum[2*k+1]-imaginary)<1e-4,"forward real FFT imaginary sign");
    }
    inflect_atom_fft1024_c(spectrum.data(),restored.data(),true,work.data(),twiddle.data());
    for(int i=0;i<1024;++i)
        require(std::abs(input[i]-restored[i])<5e-7,"inverse real FFT scale/roundtrip");
    // DC and Nyquist have distinct slots and may not be packed together.
    for(int i=0;i<1024;++i) input[i]=i%2?-1.0f:1.0f;
    inflect_atom_fft1024_c(input.data(),spectrum.data(),false,work.data(),twiddle.data());
    require(std::abs(spectrum[1024]-1024)<1e-5&&std::abs(spectrum[0])<1e-5,"Nyquist bin layout");
}
void oscillator_test() {
    std::array<int16_t,4096> sine;
    for(int i=0;i<4096;++i) sine[i]=static_cast<int16_t>(std::lround(32767*std::sin(2*pi*i/4096)));
    // Base phases cross uint32 wrap, and sparse harmonics share that exact phase.
    std::array<uint32_t,60> phases;
    uint32_t phase=0xfffffff0u;
    for(size_t i=0;i<phases.size();++i) { phases[i]=phase; phase+=0x01234567u; }
    uint16_t orders[]={1,7,80};
    uint32_t offsets[]={0x40000000u,0xffffffffu,0x80000000u};
    uint32_t steps[]={0u,0x01000000u,0xff000000u};
    int32_t amplitudes[]={32767*65536,16384*65536,0};
    int32_t ramps[]={-10000,12345,1000000};
    std::array<int64_t,60> output;
    output.fill(17);
    InflectAtomOscillatorBlock block={phases.data(),phases.size(),orders,offsets,steps,
        amplitudes,ramps,3,sine.data(),output.data()};
    inflect_atom_oscillator_c(&block);
    for(size_t s=0;s<output.size();++s) {
        double expected=17.0/(32767.0*32767);
        for(int h=0;h<3;++h) {
            uint32_t p=orders[h]*phases[s]+offsets[h]+static_cast<uint32_t>(s)*steps[h];
            double a=static_cast<double>(amplitudes[h]+static_cast<int32_t>(s)*ramps[h])/65536/32767;
            expected+=std::sin(p*(2*pi/4294967296.0))*a;
        }
        double actual=output[s]/(32767.0*32767);
        require(std::abs(actual-expected)<0.0047,"oscillator wrapping/offset/ramp/accumulation");
    }
    block.harmonics=0;
    auto before=output;
    inflect_atom_oscillator_c(&block);
    require(before==output,"zero-harmonic block must preserve accumulator");
}
void symbols_test() {
    auto ids=inflect::atom_phoneme_ids("həlˈO.");
    require(ids==std::vector<int32_t>({0,50,83,54,156,31,4,0}),"Atom uses native sparse IDs");
    bool rejected=false;
    try { inflect::atom_phoneme_ids("g"); } catch(const std::invalid_argument&) { rejected=true; }
    require(rejected,"unknown phoneme must be rejected");
    require(!inflect::atom_valid_id(49)&&inflect::atom_valid_id(0),"sparse ID validation");
}
}
int main() {
    try { fft_test(); oscillator_test(); symbols_test(); }
    catch(const std::exception& e) { std::fprintf(stderr,"FAIL %s\n",e.what()); return 1; }
    return 0;
}
