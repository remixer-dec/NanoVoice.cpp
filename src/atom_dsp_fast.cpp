#include "atom_dsp.h"
#include "atom_dsp_kernels.h"
#include "atom_math.h"
#include "inflect-nano.h"
#include "memory_trace.h"
#include <algorithm>
#include <array>
#include <cmath>
#include <complex>
#include <cstdio>
#include <stdexcept>


// Arduino builds sketches at -Os; these inner loops dominate Atom's device
// time, so compile them for speed there. Host builds keep their own flags.
#if defined(ESP_PLATFORM)
#pragma GCC optimize("O2")
#endif
namespace inflect {
namespace {
constexpr double pi=3.141592653589793;
constexpr double turn=4294967296.0;
struct Tables {
    std::array<int16_t,4096> sine;
    std::array<float,1024> twiddle,window;
    std::array<float,300> normalization{},inverse_normalization;
    std::array<float,2049> mel;
    std::array<int,513> noise_band;
    std::array<float,513> noise_alpha;
    Tables() {
        inflect_atom_fft1024_init(twiddle.data());
        for(int i=0;i<4096;++i) sine[i]=static_cast<int16_t>(std::lround(32767*std::sin(2*pi*i/4096)));
        for(int i=0;i<1024;++i) {
            window[i]=static_cast<float>(0.5-0.5*std::cos(2*pi*i/1024));
            normalization[i%300]+=window[i]*window[i];
        }
        for(int i=0;i<300;++i) inverse_normalization[i]=1/normalization[i];
        for(int i=0;i<=2048;++i) mel[i]=static_cast<float>(std::log1p((12000.0*i/2048)/700)/std::log1p(12000.0/700));
        for(int i=0;i<=512;++i) {
            float pos=23*mel_position(i*24000.0f/1024);
            noise_band[i]=std::min(static_cast<int>(pos),22);
            noise_alpha[i]=pos-noise_band[i];
        }
    }
    float mel_position(float frequency) const {
        float p=std::clamp(frequency*(2048.0f/12000),0.0f,2048.0f);
        int i=std::min(static_cast<int>(p),2047);
        return mel[i]+(mel[i+1]-mel[i])*(p-i);
    }
};
const Tables& tables() { static const Tables t; return t; }

float sample(const AtomFloats& x,size_t pos,int width,int b=0) {
    size_t frames=x.size()/width;
    size_t left=std::min(pos/300,frames-1),right=std::min(left+1,frames-1);
    float a=static_cast<float>(pos)/300-left;
    return x[left*width+b]*(1-a)+x[right*width+b]*a;
}
float interpolate(const float* a,int n,float p) {
    p=std::clamp(p,0.0f,static_cast<float>(n-1));
    int low=std::min(static_cast<int>(p),n-2); float alpha=p-low;
    return a[low]*(1-alpha)+a[low+1]*alpha;
}
uint32_t phase_offset(double radians) {
    double turns=std::fmod(radians/(2*pi),1.0);
    return static_cast<uint32_t>(static_cast<int64_t>(std::llround(turns*turn)));
}
// The ESP32-S3 FPU is single precision, so the 65-tap zero-padded FIR runs
// in float; the device path filters only the summed signal.
AtomFloats fir(const AtomFloats& x,const AtomFloats& coeff) {
    const int samples=static_cast<int>(x.size());
    const float* c=coeff.data();
    AtomFloats y(samples);
    for(int i=0;i<samples;++i) {
        const int first=std::max(0,32-i),last=std::min(65,samples+32-i);
        float sum=0;
        for(int k=first;k<last;++k) sum+=x[i+k-32]*c[k];
        y[i]=sum;
    }
    return y;
}
int reflect(int p,int samples) {
    while(p<0||p>=samples) p=p<0?-p:2*samples-2-p;
    return p;
}
float uniform_noise(uint32_t& state) {
    state^=state<<13; state^=state>>17; state^=state<<5;
    return ((static_cast<float>(state>>8)+0.5f)*(1.0f/16777216)-0.5f)*3.4641016151377546f;
}
struct NoiseWorkspace {
    std::array<float,1024> input,time,overlap{},history;
    std::array<float,1026> spectrum;
    std::array<float,2048> work;
    size_t generated=0;
    uint32_t state;
    explicit NoiseWorkspace(uint32_t seed) : state(seed?seed:0x6d2b79f5u) {}
    float noise(size_t index) {
        while(generated<=index) {
            history[generated%1024]=uniform_noise(state); ++generated;
        }
        if(index+1024<generated) throw std::logic_error("Atom noise history exhausted");
        return history[index%1024];
    }
};
} // namespace

std::vector<float> atom_fast_noise(size_t samples,uint32_t seed) {
    std::vector<float> result(samples);
    uint32_t state=seed?seed:0x6d2b79f5u;
    for(float& value:result) {
        // Midpoint uniform distribution has zero mean and unit variance.
        value=uniform_noise(state);
    }
    return result;
}

AtomAudio AtomDspFast::render(const AtomModel& model,const AtomFeatures& f,
                              const std::vector<float>& noise,const AtomFastOptions& options,
                              AtomFastStats* statistics) const {
    atom_validate_features(f);
    if(options.control_step!=15&&options.control_step!=30&&options.control_step!=60)
        throw std::invalid_argument("Atom control step must be 15, 30 or 60");
    if(!std::isfinite(options.prune_db)||options.prune_db<0||options.prune_db>120)
        throw std::invalid_argument("Atom pruning threshold must be 0..120 dB");
    int samples=f.frames*300;
    if(!noise.empty()&&noise.size()!=static_cast<size_t>(samples)) throw std::invalid_argument("noise length must equal frames*300");
    for(float v:noise) if(!std::isfinite(v)) throw std::invalid_argument("non-finite Atom noise");
    const auto& t=tables();
    const bool folding=options.fold_harmonic_fir||options.fold_noise_fir;
    const AtomFirResponse* response=folding?&model.fir_response():nullptr;
    auto oscillator=runtime_config().atom_oscillator?runtime_config().atom_oscillator:inflect_atom_oscillator_c;
    auto fft=runtime_config().atom_fft1024?runtime_config().atom_fft1024:inflect_atom_fft1024_c;
    AtomAudio result;
    result.harmonic.assign(samples,0); result.noise.assign(samples,0); result.sum.resize(samples);
    AtomFastStats stats;
    const float mean=model.weight("f0_mean")[f.speaker],std=model.weight("f0_std")[f.speaker];
    const auto& theta=model.weight("theta");
    auto f0=[&](int pos) { return std::clamp(atom_exp(sample(f.f0_norm,pos,1)*std+mean),20.0f,10800.0f); };
    const float prune_ratio=std::pow(10.0f,-options.prune_db/20);
    // Without FIR folding the harmonic phase offsets are constant, so the
    // double-precision conversion runs once instead of in every block.
    std::array<uint32_t,80> theta_offsets;
    for(int h=0;h<80;++h) theta_offsets[h]=phase_offset(theta[h]);
    constexpr float phase_per_hz=static_cast<float>(turn/24000);
    uint32_t phase=0;
    const uint32_t harmonic_started=runtime_now_cycles();
    const uint32_t harmonic_ms=runtime_now_ms();
    // Harmonic amplitudes and phases at one control point.
    struct Edge { std::array<float,80> amp,phase; };
    auto envelope=[&](int position,float frequency,float voicing,Edge& edge) {
        std::array<float,40> logs;
        for(int b=0;b<40;++b) logs[b]=std::clamp(sample(f.harmonic_log,position,40,b),-12.0f,6.0f);
        for(int h=0;h<80;++h) {
            const float hf=(h+1)*frequency;
            edge.phase[h]=theta[h];
            edge.amp[h]=0;
            if(hf>11400) continue;
            float log_gain=interpolate(logs.data(),40,39*t.mel_position(hf));
            if(options.fold_harmonic_fir) {
                log_gain+=interpolate(response->log_magnitude.data(),513,hf*(512.0f/12000));
                edge.phase[h]+=interpolate(response->phase.data(),513,hf*(512.0f/12000));
            }
            edge.amp[h]=atom_exp(log_gain)*voicing;
        }
    };
    Edge left,right;
    int edge_position=-1;
    for(int start=0;start<samples;start+=options.control_step) {
        int n=std::min(options.control_step,samples-start);
        float fleft=f0(start),fright=f0(start+n);
        float vleft=atom_sigmoid(sample(f.voiced_logits,start,1)),vright=atom_sigmoid(sample(f.voiced_logits,start+n,1));
        // libm rounding and float division cost hundreds of cycles on the S3.
        const float inverse_n=1.0f/n;
        std::array<uint32_t,60> phases;
        for(int s=0;s<n;++s) {
            phases[s]=phase;
            float frequency=fleft+(fright-fleft)*(s*inverse_n);
            phase+=static_cast<uint32_t>(atom_round(frequency*phase_per_hz));
        }
        ++stats.blocks;
        if(vleft<1e-3f&&vright<1e-3f) { ++stats.skipped_blocks; stats.skipped_samples+=n; continue; }
        if(edge_position!=start) envelope(start,fleft,vleft,left);
        envelope(start+n,fright,vright,right);
        const auto &left_amp=left.amp,&right_amp=right.amp,&left_phase=left.phase,&right_phase=right.phase;
        float maximum=0;
        for(int h=0;h<80;++h) maximum=std::max({maximum,left_amp[h],right_amp[h]});
        // This block's right edge is the next block's left edge.
        auto keep_right_edge=[&] { std::swap(left,right); edge_position=start+n; };
        if(maximum==0) { keep_right_edge(); continue; }
        std::array<uint16_t,80> orders;
        std::array<uint32_t,80> offsets,offset_steps;
        std::array<int32_t,80> amplitudes,amplitude_steps;
        std::array<int64_t,60> accumulated{};
        size_t count=0;
        const float amplitude_scale=32767*65536.0f/maximum;
        for(int h=0;h<80;++h) {
            if(std::max(left_amp[h],right_amp[h])<maximum*prune_ratio) continue;
            orders[count]=h+1;
            offsets[count]=options.fold_harmonic_fir?phase_offset(left_phase[h]):theta_offsets[h];
            offset_steps[count]=options.fold_harmonic_fir?phase_offset((right_phase[h]-left_phase[h])/n):0;
            const float from=left_amp[h]*amplitude_scale,to=right_amp[h]*amplitude_scale;
            amplitudes[count]=atom_round(from);
            amplitude_steps[count]=atom_round((to-from)*inverse_n);
            ++count;
        }
        stats.kept_harmonics+=count;
        InflectAtomOscillatorBlock block={phases.data(),static_cast<size_t>(n),orders.data(),
            offsets.data(),offset_steps.data(),amplitudes.data(),amplitude_steps.data(),
            count,t.sine.data(),accumulated.data()};
        oscillator(&block);
        const float scale=maximum/(32767.0f*32767.0f);
        for(int s=0;s<n;++s) result.harmonic[start+s]=static_cast<float>(accumulated[s])*scale;
        keep_right_edge();
        if(runtime_cancelled()) throw std::runtime_error("Atom cancelled");
    }
    const uint32_t noise_started=runtime_now_cycles();
    const uint32_t noise_ms=runtime_now_ms();
    mem_trace_heap("Atom fast harmonics");
    // Each shift retains exactly 1024-300=724 overlap samples. Normalization
    // uses the 300-value period only after all preceding windows are present.
    // Keep the FFT/OLA workspace off the MCU task stack. The source ring
    // retains all 724 old input samples needed by the next 300-sample hop.
    std::vector<NoiseWorkspace,AtomAllocator<NoiseWorkspace>> storage;
    storage.emplace_back(options.noise_seed);
    auto& workspace=storage.front();
    auto& input=workspace.input; auto& time=workspace.time;
    auto& overlap=workspace.overlap;
    auto& spectrum=workspace.spectrum; auto& work=workspace.work;
    for(int frame=0;frame<=f.frames;++frame) {
        int offset=frame*300-512;
        for(int i=0;i<1024;++i) {
            const int index=reflect(offset+i,samples);
            input[i]=(noise.empty()?workspace.noise(index):noise[index])*t.window[i];
        }
        fft(input.data(),spectrum.data(),false,work.data(),t.twiddle.data());
        int source=std::min(frame,f.frames-1);
        for(int b=0;b<=512;++b) {
            int band=t.noise_band[b]; float alpha=t.noise_alpha[b];
            float lo=std::clamp(f.noise_log[source*24+band],-12.0f,6.0f);
            float hi=std::clamp(f.noise_log[source*24+band+1],-12.0f,6.0f);
            float gain=atom_exp(lo*(1-alpha)+hi*alpha);
            std::complex<float> value(spectrum[2*b],spectrum[2*b+1]);
            value*=gain;
            if(options.fold_noise_fir) value*=std::complex<float>(response->bins[2*b],response->bins[2*b+1]);
            spectrum[2*b]=value.real(); spectrum[2*b+1]=value.imag();
        }
        fft(spectrum.data(),time.data(),true,work.data(),t.twiddle.data());
        for(int i=0;i<1024;++i) overlap[i]+=time[i]*t.window[i];
        const int emit=frame==f.frames?512:300;
        const bool edge=frame<3||frame==f.frames;
        for(int i=0;i<emit;++i) {
            const int pos=offset+i;
            if(pos<0||pos>=samples) continue;
            if(!edge) { result.noise[pos]=overlap[i]*t.inverse_normalization[i]; continue; }
            // Near the ends fewer windows overlap: this frame and up to three
            // earlier ones, with no later frame after the last.
            float power=0;
            for(int j=i,k=0;j<1024&&k<=frame;j+=300,++k) power+=t.window[j]*t.window[j];
            result.noise[pos]=overlap[i]/power;
        }
        std::move(overlap.begin()+300,overlap.end(),overlap.begin());
        std::fill(overlap.end()-300,overlap.end(),0);
        if(runtime_cancelled()) throw std::runtime_error("Atom cancelled");
    }
    const uint32_t fir_started=runtime_now_cycles();
    const uint32_t fir_ms=runtime_now_ms();
    mem_trace_heap("Atom fast noise");
    const auto& fir_weights=model.weight("fir");
    const bool filter_sum=!options.filter_branches&&!options.fold_harmonic_fir&&!options.fold_noise_fir;
    if(!filter_sum&&!options.fold_harmonic_fir) result.harmonic=fir(result.harmonic,fir_weights);
    if(!filter_sum&&!options.fold_noise_fir) result.noise=fir(result.noise,fir_weights);
    for(int i=0;i<samples;++i) result.sum[i]=result.harmonic[i]+result.noise[i];
    if(filter_sum) result.sum=fir(result.sum,fir_weights);
    if(statistics) *statistics=stats;
    std::fprintf(stderr,"[AtomFast] K=%d prune_db=%.0f fold=%d/%d kept=%.3f skipped=%.3f "
                 "harmonics_cycles=%u noise_cycles=%u fir_cycles=%u harmonics_ms=%u noise_ms=%u fir_ms=%u\n",
                 options.control_step,options.prune_db,options.fold_harmonic_fir,options.fold_noise_fir,
                 static_cast<double>(stats.kept_harmonics)/stats.blocks,
                 static_cast<double>(stats.skipped_samples)/samples,
                 noise_started-harmonic_started,fir_started-noise_started,runtime_now_cycles()-fir_started,
                 noise_ms-harmonic_ms,fir_ms-noise_ms,runtime_now_ms()-fir_ms);
    mem_trace_heap("Atom fast FIR and sum");
    return result;
}
} // namespace inflect
