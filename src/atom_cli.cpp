#include "atom_cli.h"
#include "atom_model.h"
#include "atom_dsp.h"
#include "atom_symbols.h"
#include "atom_frontend.h"
#include "atom_synthesizer.h"
#include "inflect-nano.h"
#include "utils.h"
#include <algorithm>
#include <array>
#include <cerrno>
#include <climits>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <stdexcept>
#include <sstream>
#include <string>

namespace inflect {
namespace {
int integer(const std::string& value,int minimum,int maximum) {
    char* end=nullptr; errno=0;
    long n=std::strtol(value.c_str(),&end,10);
    if(errno||end==value.c_str()||*end||n<minimum||n>maximum)
        throw std::invalid_argument("invalid integer: "+value);
    return static_cast<int>(n);
}
std::vector<int32_t> tokens(const std::string& path) {
    std::ifstream input(path);
    if(!input) throw std::runtime_error("cannot open token file: "+path);
    std::string text((std::istreambuf_iterator<char>(input)),{});
    std::replace(text.begin(),text.end(),',',' ');
    std::istringstream fields(text); std::string field;
    std::vector<int32_t> ids;
    while(fields>>field) {
        ids.push_back(integer(field,0,177));
        if(ids.size()>512) throw std::invalid_argument("Atom token file exceeds 512 framed IDs");
    }
    return ids;
}
} // namespace
int atom_main(int argc,char** argv) {
    try {
        std::string model_path,phonemes,token_file,noise_file,feature_dir,text,lexicon_path;
        std::string output="output.wav",dsp="exact",voice="hope";
        std::string precision="f32",activations="exact",alignment_file;
        int max_frames=4096,seed=7717;
        AtomFastOptions fast_options;
        bool predict_only=false,dump_weights=false,frontend_only=false;
        for(int i=1;i<argc;++i) {
            std::string option=argv[i];
            auto value=[&]() -> std::string {
                if(i+1>=argc) throw std::invalid_argument("missing value for "+option);
                return argv[++i];
            };
            if(option=="--model-family") { if(value()!="atom") throw std::invalid_argument("expected --model-family atom"); }
            else if(option=="--atom-model") model_path=value();
            else if(option=="--phonemes") phonemes=value();
            else if(option=="-t") text=value();
            else if(option=="--atom-lexicon") lexicon_path=value();
            else if(option=="--atom-frontend-only") frontend_only=true;
            else if(option=="--token-file") token_file=value();
            else if(option=="--noise-file") noise_file=value();
            else if(option=="--atom-features-dir") feature_dir=value();
            else if(option=="--atom-dsp") dsp=value();
            else if(option=="--atom-precision") precision=value();
            else if(option=="--atom-activations") activations=value();
            else if(option=="--atom-alignment-durations") alignment_file=value();
            else if(option=="--atom-control-step") fast_options.control_step=integer(value(),15,60);
            else if(option=="--atom-prune-db") fast_options.prune_db=static_cast<float>(integer(value(),0,120));
            else if(option=="--atom-fold-fir") {
                std::string fold=value();
                if(fold!="none"&&fold!="both"&&fold!="harmonic"&&fold!="noise")
                    throw std::invalid_argument("--atom-fold-fir expects none, both, harmonic or noise");
                fast_options.fold_harmonic_fir=fold=="both"||fold=="harmonic";
                fast_options.fold_noise_fir=fold=="both"||fold=="noise";
            }
            else if(option=="--voice") voice=value();
            else if(option=="--atom-max-frames") max_frames=integer(value(),1,4096);
            else if(option=="--seed") seed=integer(value(),0,INT_MAX);
            else if(option=="-o") output=value();
            else if(option=="--atom-predict-only") predict_only=true;
            else if(option=="--atom-dump-weights") dump_weights=true;
            else if(option=="-j"||option=="--threads") integer(value(),1,256);
            else if(option=="--help"||option=="-h") {
                std::puts("--atom-model MODEL.gguf (--phonemes PHONES | --token-file IDS | --atom-features-dir DIR)\n"
                          "  or: --atom-lexicon words.alx -t TEXT [--atom-frontend-only]\n"
                          "  --voice hope|sophia|cassidy|james|jasper|mark --atom-dsp exact|fast\n"
                          "  --atom-control-step 15|30|60 --atom-prune-db 60 --atom-fold-fir none|both|harmonic|noise\n"
                          "  --noise-file noise.f32 --atom-predict-only --atom-dump-weights -o audio.wav\n"
                          "  Experimental host probes: --atom-precision f32|int8|int8-weights|f16 --atom-activations exact|table\n"
                          "Token files contain native IDs with one leading and trailing zero.\n"
                          "INFLECT_DUMP_DIR selects lossless debug dumps. Exact output refuses clipping.");
                return 0;
            } else throw std::invalid_argument("unknown Atom option: "+option);
        }
        if(dsp!="exact"&&dsp!="fast") throw std::invalid_argument("--atom-dsp expects exact or fast");
        if(precision!="f32"&&precision!="int8"&&precision!="int8-weights"&&precision!="f16")
            throw std::invalid_argument("--atom-precision expects f32, int8, int8-weights or f16");
        if(activations!="exact"&&activations!="table") throw std::invalid_argument("--atom-activations expects exact or table");
        if(static_cast<int>(!phonemes.empty())+!token_file.empty()+!feature_dir.empty()+!text.empty()!=1)
            throw std::invalid_argument("choose exactly one of -t, --phonemes, --token-file, --atom-features-dir");
        std::vector<int32_t> text_tokens;
        const bool sentence_render=!text.empty()&&!frontend_only&&!predict_only&&noise_file.empty()&&alignment_file.empty()&&!dump_weights;
        if(!text.empty()) {
            if(lexicon_path.empty()) throw std::invalid_argument("text requires --atom-lexicon");
            if(!sentence_render) {
                AtomFrontend frontend; frontend.load(lexicon_path);
                auto front=frontend.process(text); text_tokens=std::move(front.tokens);
                atom_dump("tokens",text_tokens);
                std::fprintf(stderr,"[AtomFrontend] normalized=%s spelled=%zu\n",front.normalized_text.c_str(),front.spelled_words.size());
                if(frontend_only) {
                    for(size_t i=0;i<text_tokens.size();++i) std::printf("%s%d",i?" ":"",text_tokens[i]);
                    std::puts(""); return 0;
                }
            }
        } else if(frontend_only) throw std::invalid_argument("--atom-frontend-only requires -t");
        if(model_path.empty()) throw std::invalid_argument("--atom-model is required");
        const std::array<std::string,6> voices={"hope","sophia","cassidy","james","jasper","mark"};
        auto it=std::find(voices.begin(),voices.end(),voice);
        if(it==voices.end()) throw std::invalid_argument("unknown Atom voice: "+voice);
        int speaker=static_cast<int>(it-voices.begin());
        const uint32_t start=runtime_now_ms();
        atom_reset_peak_memory();
        if(sentence_render) {
            AtomSynthesizer synth;
            if(!synth.load(model_path,lexicon_path)) return 1;
            AtomSynthParams params;
            params.speaker=speaker; params.seed=static_cast<uint32_t>(seed);
            params.max_frames=max_frames; params.exact_dsp=dsp=="exact";
            params.table_activations=activations=="table";
            params.precision=precision=="int8"?AtomModel::Precision::Int8:precision=="int8-weights"
                ?AtomModel::Precision::Int8Weights:precision=="f16"?AtomModel::Precision::F16:AtomModel::Precision::F32;
            params.fast=fast_options;
            std::vector<float> wave;
            if(!synth.synthesize(text,params,[&](const float* samples,size_t count) {
                wave.insert(wave.end(),samples,samples+count);
            })) return 1;
            if(!write_wav(output,wave,24000)) throw std::runtime_error("cannot write WAV: "+output);
            const auto memory=atom_memory_stats();
            const uint32_t elapsed=runtime_now_ms()-start;
            std::fprintf(stderr,"[Atom] wrote %s samples=%zu elapsed_ms=%u RTF=%.4f tracked_scratch_peak_bytes=%zu\n",
                output.c_str(),wave.size(),elapsed,elapsed*24.0/wave.size(),memory.peak_bytes);
            return 0;
        }
        AtomModel model; model.load(model_path);
        model.set_precision(precision=="int8"?AtomModel::Precision::Int8:precision=="int8-weights"
            ?AtomModel::Precision::Int8Weights:precision=="f16"?AtomModel::Precision::F16:AtomModel::Precision::F32);
        model.set_table_activations(activations=="table");
        if(dump_weights) model.dump_weights();
        std::vector<int32_t> alignment;
        if(!alignment_file.empty()) {
            std::ifstream input(alignment_file,std::ios::binary);
            if(!input) throw std::runtime_error("cannot open alignment durations");
            std::vector<unsigned char> bytes((std::istreambuf_iterator<char>(input)),{});
            if(bytes.empty()||bytes.size()%4||bytes.size()>512*4) throw std::invalid_argument("invalid alignment durations file");
            for(size_t i=0;i<bytes.size();i+=4) {
                uint32_t n=uint32_t(bytes[i])|(uint32_t(bytes[i+1])<<8)|(uint32_t(bytes[i+2])<<16)|(uint32_t(bytes[i+3])<<24);
                if(n>4096) throw std::invalid_argument("invalid alignment duration");
                alignment.push_back(static_cast<int32_t>(n));
            }
        }
        AtomFeatures features=feature_dir.empty()
            ? model.predict(!text_tokens.empty()?text_tokens:token_file.empty()?atom_phoneme_ids(phonemes):tokens(token_file),speaker,max_frames,
                            alignment.empty()?nullptr:&alignment)
            : atom_read_features(feature_dir,speaker);
        if(predict_only) return 0;
        std::vector<float> noise;
        if(!noise_file.empty()) noise=atom_read_f32(noise_file);
        else if(dsp=="fast") fast_options.noise_seed=static_cast<uint32_t>(seed);
        else {
            DeterministicRNG rng(static_cast<uint64_t>(seed)+1);
            noise.resize(features.frames*300);
            for(float& v:noise) v=rng.randn();
        }
        if(!noise.empty()) atom_dump("noise",noise);
        AtomFastStats fast_stats;
        fast_options.filter_branches=atom_dump_enabled();
        AtomAudio audio=dsp=="exact"?AtomDspExact().render(model,features,noise)
            :AtomDspFast().render(model,features,noise,fast_options,&fast_stats);
        if(dsp=="fast") atom_dump("fast_stats",std::vector<double>{
            static_cast<double>(fast_stats.blocks),static_cast<double>(fast_stats.skipped_blocks),
            static_cast<double>(fast_stats.kept_harmonics),static_cast<double>(fast_stats.skipped_samples)});
        atom_dump("harmonic",audio.harmonic); atom_dump("noise_wave",audio.noise);
        atom_dump("audio",audio.sum);
        std::vector<float> wave(audio.sum.size());
        size_t clipped=0;
        for(size_t i=0;i<wave.size();++i) {
            double value=audio.sum[i];
            if(!std::isfinite(value)) throw std::runtime_error("Atom produced non-finite audio");
            if(std::abs(value)>=1.0) ++clipped;
            wave[i]=static_cast<float>(value);
        }
        if(clipped) {
            std::fprintf(stderr,"[Atom] clipping: %zu samples reach +/-1; WAV refused\n",clipped);
            return 1;
        }
        if(!write_wav(output,wave,24000)) throw std::runtime_error("cannot write WAV: "+output);
        const uint32_t elapsed=runtime_now_ms()-start;
        std::fprintf(stderr,"[Atom] wrote %s samples=%zu elapsed_ms=%u RTF=%.4f\n",
                     output.c_str(),wave.size(),elapsed,elapsed*24.0/wave.size());
        return 0;
    } catch(const std::exception& error) {
        std::fprintf(stderr,"[Atom] %s\n",error.what()); return 1;
    }
}
} // namespace inflect
