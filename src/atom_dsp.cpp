#include "atom_dsp.h"
#include "inflect-nano.h"
#include <algorithm>
#include <array>
#include <cmath>
#include <complex>
#include <fstream>
#include <limits>
#include <stdexcept>

namespace inflect {
namespace {
constexpr double pi = 3.141592653589793;
constexpr int nfft = 1024, hop = 300, bands = 513;

struct FftDouble {
    std::array<std::complex<double>,512> twiddle;
    std::array<double,1024> window;
    FftDouble() {
        for (int i = 0; i < 512; ++i) twiddle[i] = std::polar(1.0,-2*pi*i/1024);
        for (int i = 0; i < 1024; ++i) window[i] = 0.5-0.5*std::cos(2*pi*i/1024);
    }
    void fft(std::array<std::complex<double>,1024>& a, bool inverse) const {
        for (unsigned i=1,j=0;i<1024;++i) {
            unsigned bit=512;
            for (;j&bit;bit>>=1) j^=bit;
            j^=bit;
            if(i<j) std::swap(a[i],a[j]);
        }
        for(int len=2;len<=1024;len*=2) {
            for(int start=0;start<1024;start+=len) {
                for(int j=0;j<len/2;++j) {
                    auto w=twiddle[j*(1024/len)];
                    if(inverse) w=std::conj(w);
                    auto u=a[start+j],v=a[start+j+len/2]*w;
                    a[start+j]=u+v; a[start+j+len/2]=u-v;
                }
            }
        }
        if(inverse) for(auto& v:a) v/=1024;
    }
};
const FftDouble& fft_double() { static const FftDouble fft; return fft; }

double sample(const AtomFloats& x, size_t pos, int width, int band=0) {
    size_t frames=x.size()/width;
    size_t left=std::min(pos/hop,frames-1),right=std::min(left+1,frames-1);
    double alpha=static_cast<double>(pos)/hop-left;
    return x[left*width+band]*(1-alpha)+x[right*width+band]*alpha;
}

double envelope(const std::vector<double>& values,double frequency) {
    double position=std::log1p(std::max(0.0,frequency)/700)/std::log1p(12000.0/700)*(values.size()-1);
    position=std::clamp(position,0.0,static_cast<double>(values.size()-1));
    size_t low=static_cast<size_t>(position),high=std::min(low+1,values.size()-1);
    double alpha=position-low;
    return values[low]*(1-alpha)+values[high]*alpha;
}

// torch.stft center=True uses reflect (excluding the edge sample), not zeros.
int reflect(int pos,int samples) {
    while(pos<0||pos>=samples) pos=pos<0?-pos:2*samples-2-pos;
    return pos;
}

AtomSamples fir(const AtomSamples& x,const AtomFloats& weights) {
    AtomSamples y(x.size());
    for(size_t i=0;i<x.size();++i) {
        double sum=0;
        for(int k=0;k<65;++k) {
            auto p=static_cast<int64_t>(i)+k-32;
            if(p>=0&&p<static_cast<int64_t>(x.size())) sum+=x[p]*weights[k];
        }
        y[i]=sum;
    }
    return y;
}
} // namespace

std::vector<float> atom_read_f32(const std::string& path) {
    std::ifstream f(path,std::ios::binary|std::ios::ate);
    if(!f) throw std::runtime_error("cannot open F32 file: "+path);
    auto bytes=f.tellg();
    if(bytes<=0||bytes%4!=0||bytes>static_cast<std::streamoff>(4096*300*4))
        throw std::invalid_argument("invalid F32 file size: "+path);
    std::vector<float> values(static_cast<size_t>(bytes)/4);
    f.seekg(0); f.read(reinterpret_cast<char*>(values.data()),bytes);
    if(!f) throw std::runtime_error("truncated F32 file: "+path);
    uint16_t test=1;
    if(!*reinterpret_cast<uint8_t*>(&test))
        for(float& v:values) std::reverse(reinterpret_cast<char*>(&v),reinterpret_cast<char*>(&v)+4);
    for(float v:values) if(!std::isfinite(v)) throw std::invalid_argument("non-finite F32 file: "+path);
    return values;
}
AtomFeatures atom_read_features(const std::string& dir,int speaker) {
    AtomFeatures f;
    f.speaker=speaker;
    { auto values=atom_read_f32(dir+"/f0_norm.f32"); f.f0_norm.assign(values.begin(),values.end()); }
    f.frames=static_cast<int>(f.f0_norm.size());
    { auto values=atom_read_f32(dir+"/voiced_logits.f32"); f.voiced_logits.assign(values.begin(),values.end()); }
    { auto values=atom_read_f32(dir+"/harmonic_log.f32"); f.harmonic_log.assign(values.begin(),values.end()); }
    { auto values=atom_read_f32(dir+"/noise_log.f32"); f.noise_log.assign(values.begin(),values.end()); }
    atom_validate_features(f);
    return f;
}
void atom_validate_features(const AtomFeatures& f) {
    if(f.frames<2||f.frames>4096||f.speaker<0||f.speaker>=6||
       f.f0_norm.size()!=static_cast<size_t>(f.frames)||
       f.voiced_logits.size()!=static_cast<size_t>(f.frames)||
       f.harmonic_log.size()!=static_cast<size_t>(f.frames)*40||
       f.noise_log.size()!=static_cast<size_t>(f.frames)*24)
        throw std::invalid_argument("invalid Atom feature shape (reflect STFT requires more than 512 samples)");
    for(const auto* a:{&f.f0_norm,&f.voiced_logits,&f.harmonic_log,&f.noise_log})
        for(float v:*a) if(!std::isfinite(v)) throw std::invalid_argument("non-finite Atom features");
}

AtomAudio AtomDspExact::render(const AtomModel& model,const AtomFeatures& f,
                               const std::vector<float>& noise) const {
    atom_validate_features(f);
    const int samples=f.frames*hop;
    if(noise.size()!=static_cast<size_t>(samples)) throw std::invalid_argument("noise length must equal frames*300");
    for(float v:noise) if(!std::isfinite(v)) throw std::invalid_argument("non-finite Atom noise");
    AtomSamples harmonic(samples),noise_wave(samples,0);
    const auto& theta=model.weight("theta");
    const double mean=model.weight("f0_mean")[f.speaker],std=model.weight("f0_std")[f.speaker];
    const uint32_t harmonic_started=runtime_now_cycles();
    double phase=0;
    std::vector<double> logs(40);
    for(int i=0;i<samples;++i) {
        double f0=std::clamp(std::exp(sample(f.f0_norm,i,1)*std+mean),20.0,10800.0);
        for(int b=0;b<40;++b) logs[b]=std::clamp(sample(f.harmonic_log,i,40,b),-12.0,6.0);
        double value=0;
        for(int h=1;h<=80;++h)
            if(h*f0<=11400) value+=std::sin(phase*h+theta[h-1])*std::exp(envelope(logs,h*f0));
        double voiced=1/(1+std::exp(-sample(f.voiced_logits,i,1)));
        harmonic[i]=value*voiced;
        // Exclusive double phase integral. Within the bounded utterance length
        // this preserves precision without the upstream float32 length switch.
        phase+=f0*(2*pi/24000);
        if((i%300)==0&&runtime_cancelled()) throw std::runtime_error("Atom cancelled");
    }
    const uint32_t noise_started=runtime_now_cycles();
    const auto& fft=fft_double();
    std::vector<double> normalization(samples,0);
    std::array<std::complex<double>,1024> spectrum;
    logs.resize(24);
    for(int frame=0;frame<=f.frames;++frame) {
        const int offset=frame*hop-512;
        for(int i=0;i<nfft;++i) spectrum[i]=noise[reflect(offset+i,samples)]*fft.window[i];
        fft.fft(spectrum,false);
        int source=std::min(frame,f.frames-1);
        for(int b=0;b<24;++b) logs[b]=std::clamp(static_cast<double>(f.noise_log[source*24+b]),-12.0,6.0);
        for(int b=0;b<bands;++b) {
            spectrum[b]*=std::exp(envelope(logs,b*24000.0/nfft));
            if(b>0&&b<512) spectrum[nfft-b]=std::conj(spectrum[b]);
        }
        fft.fft(spectrum,true);
        for(int i=0;i<nfft;++i) {
            int pos=offset+i;
            if(pos>=0&&pos<samples) {
                noise_wave[pos]+=spectrum[i].real()*fft.window[i];
                normalization[pos]+=fft.window[i]*fft.window[i];
            }
        }
        if(runtime_cancelled()) throw std::runtime_error("Atom cancelled");
    }
    for(int i=0;i<samples;++i) noise_wave[i]/=normalization[i];
    harmonic=fir(harmonic,model.weight("fir"));
    noise_wave=fir(noise_wave,model.weight("fir"));
    AtomAudio result;
    result.harmonic.resize(samples); result.noise.resize(samples); result.sum.resize(samples);
    for(int i=0;i<samples;++i) {
        result.harmonic[i]=static_cast<float>(harmonic[i]);
        result.noise[i]=static_cast<float>(noise_wave[i]);
        result.sum[i]=static_cast<float>(harmonic[i]+noise_wave[i]);
    }
    std::fprintf(stderr,"[Atom] harmonics_cycles=%u noise_fir_cycles=%u\n",
                 noise_started-harmonic_started,runtime_now_cycles()-noise_started);
    return result;
}
} // namespace inflect
