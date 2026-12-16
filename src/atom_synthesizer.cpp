#include "atom_synthesizer.h"
#include "memory_trace.h"
#include "utils.h"
#include <algorithm>
#include <array>
#include <cctype>
#include <cmath>
#include <cstdio>
#include <stdexcept>

namespace inflect {
bool AtomSynthesizer::load(const std::string& model_path,const std::string& lexicon_path) {
    loaded_=false;
    try {
        const uint32_t started=runtime_now_ms();
        model_.load(model_path);
        const uint32_t model_loaded=runtime_now_ms();
        frontend_.load(lexicon_path); loaded_=true;
        std::fprintf(stderr,"[Atom] load model_ms=%u lexicon_ms=%u\n",
            model_loaded-started,runtime_now_ms()-model_loaded);
    } catch(const std::exception& error) {
        std::fprintf(stderr,"[Atom] load failed: %s\n",error.what());
    }
    return loaded_;
}

bool AtomSynthesizer::synthesize(const std::string& text,const AtomSynthParams& params,AudioCallback callback) {
    if(!loaded_||!callback) return false;
    try {
        model_.set_precision(params.precision);
        model_.set_table_activations(params.table_activations);
        size_t cursor=0,sentences=0,total_samples=0;
        const uint32_t total_started=runtime_now_ms();
        while(cursor<text.size()) {
            while(cursor<text.size()&&std::isspace(static_cast<unsigned char>(text[cursor]))) ++cursor;
            if(cursor==text.size()) break;
            if(runtime_cancelled()) return false;
#if defined(INFLECT_LOW_MEMORY)
            runtime_cooperate();
#endif
            // Same punctuation boundary and closing-quote policy as Sano.
            size_t end=cursor;
            do {
                end=text.find_first_of(".!?;",end);
                if(end==std::string::npos) break;
                // A decimal point or an internal dotted initial is not a
                // sentence boundary (3.14, U.S.A.).
                if(text[end]=='.'&&end+1<text.size()&&std::isalnum(static_cast<unsigned char>(text[end+1]))) ++end;
                else break;
            } while(end<text.size());
            if(end==std::string::npos) end=text.size();
            else {
                end=text.find_first_not_of(".!?;\"')]}",end+1);
                if(end==std::string::npos) end=text.size();
            }
            const std::string sentence=text.substr(cursor,end-cursor);
            cursor=end;
            const uint32_t started=runtime_now_ms(),frontend_cycles=runtime_now_cycles();
            auto front=frontend_.process(sentence);
            std::fprintf(stderr,"[AtomStage] sentence=%zu tokens=%zu frontend_ms=%u frontend_cycles=%u\n",
                ++sentences,front.tokens.size(),runtime_now_ms()-started,runtime_now_cycles()-frontend_cycles);
            for(const auto& word:front.spelled_words) std::fprintf(stderr,"[AtomFrontend] spelling fallback: %s\n",word.c_str());
            auto features=model_.predict(front.tokens,params.speaker,params.max_frames);
            std::vector<float> noise;
            AtomFastOptions fast=params.fast; fast.noise_seed=params.seed+static_cast<uint32_t>(sentences-1);
            fast.filter_branches=atom_dump_enabled();
            if(params.exact_dsp) {
                DeterministicRNG rng(static_cast<uint64_t>(fast.noise_seed)+1);
                noise.resize(features.frames*300); for(float& v:noise) v=rng.randn();
            }
            const AtomAudio audio=params.exact_dsp?AtomDspExact().render(model_,features,noise)
                :AtomDspFast().render(model_,features,noise,fast);
            if(!noise.empty()) atom_dump("noise",noise);
            atom_dump("harmonic",audio.harmonic); atom_dump("noise_wave",audio.noise); atom_dump("audio",audio.sum);
            size_t clipped=0;
            for(float v:audio.sum) {
                if(!std::isfinite(v)) throw std::runtime_error("non-finite Atom audio");
                if(std::abs(v)>=1) ++clipped;
            }
            if(clipped) {
                std::fprintf(stderr,"[Atom] clipping: %zu samples reach +/-1; audio refused\n",clipped);
                return false;
            }
            std::array<float,512> chunk;
            for(size_t offset=0;offset<audio.sum.size();offset+=chunk.size()) {
                if(runtime_cancelled()) return false;
                const size_t count=std::min(chunk.size(),audio.sum.size()-offset);
                std::copy_n(audio.sum.data()+offset,count,chunk.data());
                callback(chunk.data(),count);
#if defined(INFLECT_LOW_MEMORY)
                runtime_cooperate();
#endif
            }
            total_samples+=audio.sum.size();
            const auto memory=atom_memory_stats();
            std::fprintf(stderr,"[AtomStage] sentence=%zu samples=%zu elapsed_ms=%u tracked_scratch_bytes=%zu tracked_scratch_peak_bytes=%zu\n",
                sentences,audio.sum.size(),runtime_now_ms()-started,memory.current_bytes,memory.peak_bytes);
            mem_trace_heap("Atom sentence complete");
        }
        const uint32_t elapsed=runtime_now_ms()-total_started;
        std::fprintf(stderr,"[AtomStage] total_samples=%zu elapsed_ms=%u RTF=%.5f\n",
            total_samples,elapsed,total_samples?elapsed*24.0/total_samples:0);
        return total_samples!=0&&!runtime_cancelled();
    } catch(const std::exception& error) {
        std::fprintf(stderr,"[Atom] synthesis failed: %s\n",error.what()); return false;
    }
}
} // namespace inflect
