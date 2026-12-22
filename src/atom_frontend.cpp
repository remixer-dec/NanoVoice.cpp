#include "atom_frontend.h"
#include "atom_symbols.h"
#include "v2_frontend.h"
#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstring>
#include <fstream>
#include <limits>
#include <stdexcept>
#include <tuple>

namespace inflect {
namespace {
using Ids=std::vector<uint8_t>;
uint32_t le(const uint8_t* p,int n) { uint32_t v=0; for(int i=0;i<n;++i) v|=static_cast<uint32_t>(p[i])<<(8*i); return v; }
void read_at(std::FILE* f,uint32_t offset,void* dest,size_t n) {
    if(std::fseek(f,offset,SEEK_SET)||std::fread(dest,1,n,f)!=n) throw std::runtime_error("truncated ALX2 lexicon");
}
std::string lower(std::string s) { for(char& c:s) if(c>='A'&&c<='Z') c+=32; return s; }
std::string upper(std::string s) { for(char& c:s) if(c>='a'&&c<='z') c-=32; return s; }
bool ends(const std::string& s,std::string_view tail) { return s.size()>=tail.size()&&s.compare(s.size()-tail.size(),tail.size(),tail)==0; }
bool dotted_name(std::string_view s) {
    while(!s.empty()&&s.front()=='.') s.remove_prefix(1);
    while(!s.empty()&&s.back()=='.') s.remove_suffix(1);
    if(s.find('.')==std::string_view::npos) return false;
    size_t length=0;
    for(unsigned char c:s) {
        if(c=='.') length=0;
        else if(c<128&&std::isalpha(c)) { if(++length>2) return false; }
        else return false;
    }
    return true;
}
bool vowel(uint8_t id) {
    for(int v:{24,25,31,33,39,41,43,51,63,69,71,72,76,83,86,87,102,135,138,177}) if(id==v) return true;
    return false;
}
bool consonant(uint8_t id) {
    // misaki.en.CONSONANTS (raw lexicon phones, before final T/t replacement).
    for(int v:{44,46,48,50,52,53,54,55,56,58,61,62,64,65,68,81,112,92,123,125,131,147,82,133,119})
        if(id==v) return true;
    return false;
}
int future_context(const Ids& ids,int future) {
    for(uint8_t id:ids) {
        if((id>=1&&id<=6)||id==9||id==10) return -1;
        if(vowel(id)) return 1;
        if(consonant(id)) return 0;
    }
    return future;
}
Ids stress(Ids ids,float value) {
    bool primary=std::find(ids.begin(),ids.end(),156)!=ids.end();
    bool secondary=std::find(ids.begin(),ids.end(),157)!=ids.end();
    if(std::isnan(value)) return ids;
    if(value<-1) ids.erase(std::remove_if(ids.begin(),ids.end(),[](uint8_t c){return c==156||c==157;}),ids.end());
    else if(value==-1||((value==0||value==-0.5f)&&primary)) {
        ids.erase(std::remove(ids.begin(),ids.end(),157),ids.end());
        std::replace(ids.begin(),ids.end(),uint8_t(156),uint8_t(157));
    } else if((value==0||value==0.5f||value==1)&&!primary&&!secondary) {
        auto i=std::find_if(ids.begin(),ids.end(),vowel); if(i!=ids.end()) ids.insert(i,157);
    } else if(value>=1&&!primary&&secondary) std::replace(ids.begin(),ids.end(),uint8_t(157),uint8_t(156));
    else if(value>1&&!primary&&!secondary) {
        auto i=std::find_if(ids.begin(),ids.end(),vowel); if(i!=ids.end()) ids.insert(i,156);
    }
    return ids;
}
float capitalization(const std::string& word) {
    return word==lower(word)?std::numeric_limits<float>::quiet_NaN():(word==upper(word)?2.0f:0.5f);
}
Ids phones(const char* text) {
    auto ids=atom_phoneme_ids(text); return Ids(ids.begin()+1,ids.end()-1);
}
void replace_all(std::string& s,std::string_view from,std::string_view to) {
    size_t pos=0;
    while((pos=s.find(from,pos))!=std::string::npos) { s.replace(pos,from.size(),to); pos+=to.size(); }
}
} // namespace

AtomFrontend::~AtomFrontend() { if(file_) std::fclose(file_); }
void AtomFrontend::load(const std::string& path) {
    if(file_) { std::fclose(file_); file_=nullptr; }
    recent_={};
    ruleset_=RulesetLexicon();
    file_=std::fopen(path.c_str(),"rb");
    if(!file_) throw std::runtime_error("cannot open Atom ALX2 lexicon: "+path);
    try {
        std::array<uint8_t,88> h{};
        read_at(file_,0,h.data(),4);
        if(!std::memcmp(h.data(),"SNLR",4)) {
            const long size=std::fseek(file_,0,SEEK_END)==0?std::ftell(file_):-1;
            if(size<0||!ruleset_.load(file_,size)||ruleset_.source()!="ALX2"||ruleset_.language()!="en")
                throw std::invalid_argument("invalid Atom ruleset (requires SNLR from ALX2)");
            return;
        }
        read_at(file_,0,h.data(),h.size());
        if(std::memcmp(h.data(),"ALX2",4)||le(h.data()+4,2)!=1||le(h.data()+6,2)!=88||le(h.data()+8,4))
            throw std::invalid_argument("incompatible Atom lexicon (requires ALX2)");
        constexpr char hash[]="8d65b0188b77eafc60751dac42bbac7ab5f5685074af44db91d1877b42dc1d7c";
        const char* hex="0123456789abcdef";
        for(int i=0;i<32;++i)
            if(hex[h[12+i]>>4]!=hash[2*i]||hex[h[12+i]&15]!=hash[2*i+1])
                throw std::invalid_argument("Atom lexicon vocabulary hash mismatch");
        for(int i=0;i<8;++i) layout_[i]=le(h.data()+44+4*i,4);
        const auto& a=layout_;
        if(!a[0]||a[0]>0xffffff||!a[1]||a[1]>0xffffff||a[2]!=(a[0]+15)/16||
           a[3]!=88||uint64_t(a[3])+3*(uint64_t(a[1])+1)!=a[4]||
           uint64_t(a[4])+5*uint64_t(a[0])!=a[5]||
           uint64_t(a[5])+3*(uint64_t(a[2])+1)!=a[6]||a[7]<a[6]||
           std::memcmp(h.data()+76,"en\0\0\0\0\0\0",8)||h[84]!=16||h[85]!=16||le(h.data()+86,2))
            throw std::invalid_argument("invalid Atom lexicon layout");
        if(std::fseek(file_,0,SEEK_END)||std::ftell(file_)!=a[7]) throw std::invalid_argument("Atom lexicon size mismatch");
    } catch(...) { std::fclose(file_); file_=nullptr; throw; }
}
bool AtomFrontend::lookup(std::string_view key,Ids& ids) const {
    for(const auto& r:recent_) if(!r.key.empty()&&r.key==key) { ids=r.ids; return r.found; }
    const bool found=read_entry(key,ids);
    auto& slot=recent_[recent_next_++%recent_.size()];
    slot.key.assign(key); slot.found=found; slot.ids=ids;
    return found;
}
bool AtomFrontend::read_entry(std::string_view key,Ids& ids) const {
    ids.clear(); if(!file_) throw std::runtime_error("Atom lexicon is not loaded");
    if(key.empty()||key.size()>255) return false;
    if(ruleset_.loaded()) {
        if(!ruleset_.lookup(key,ids)) return false;
        for(uint8_t id:ids) if(!id||!atom_valid_id(id)) throw std::invalid_argument("invalid ruleset phoneme ID");
        return true;
    }
    uint64_t hash=14695981039346656037ULL;
    for(unsigned char c:key) { hash^=c; hash*=1099511628211ULL; }
    uint8_t pair[6]; const auto& a=layout_;
    read_at(file_,a[3]+3*(hash%a[1]),pair,6);
    uint32_t first=le(pair,3),last=le(pair+3,3);
    if(first>last||last>a[0]||last-first>16) throw std::invalid_argument("invalid ALX2 bucket");
    if(first==last) return false;
    std::array<uint8_t,80> records;
    read_at(file_,a[4]+first*5,records.data(),(last-first)*5);
    for(uint32_t r=0;r<last-first;++r) {
        const auto* record=records.data()+5*r;
        if(le(record,2)!=(hash>>48)) continue;
        uint32_t locator=le(record+2,3),block=locator>>4,ordinal=locator&15;
        if(block>=a[2]||locator>=a[0]) throw std::invalid_argument("invalid ALX2 locator");
        read_at(file_,a[5]+block*3,pair,6);
        uint32_t lo=le(pair,3),hi=le(pair+3,3);
        if(lo>hi||hi-lo>16*(3+255+255)||uint64_t(a[6])+hi>a[7]) throw std::invalid_argument("invalid ALX2 block");
        std::vector<uint8_t> bytes(hi-lo);
        read_at(file_,a[6]+lo,bytes.data(),bytes.size());
        std::string word; size_t pos=0;
        for(uint32_t i=0;i<=ordinal;++i) {
            if(pos+3>bytes.size()) throw std::invalid_argument("truncated ALX2 entry");
            size_t prefix=bytes[pos++],suffix=bytes[pos++],count=bytes[pos++];
            if(prefix>word.size()||pos+suffix+count>bytes.size()) throw std::invalid_argument("invalid ALX2 entry");
            word.resize(prefix); word.append(reinterpret_cast<const char*>(bytes.data()+pos),suffix); pos+=suffix;
            if(i==ordinal&&word==key) {
                ids.assign(bytes.begin()+pos,bytes.begin()+pos+count);
                for(uint8_t id:ids) if(!id||!atom_valid_id(id)) throw std::invalid_argument("invalid ALX2 phoneme ID");
                return !ids.empty();
            }
            pos+=count;
        }
    }
    return false;
}
Ids AtomFrontend::spell(std::string_view value) const {
    Ids result,letter;
    for(unsigned char c:value) {
        if(!std::isalpha(c)) continue;
        std::string key="g:"; key.push_back(static_cast<char>(std::toupper(c)));
        if(!lookup(key,letter)) return {};
        result.insert(result.end(),letter.begin(),letter.end());
    }
    result=stress(result,0);
    auto last=std::find(result.rbegin(),result.rend(),157);
    if(last!=result.rend()) *last=156;
    return result;
}
Ids AtomFrontend::lexicon(std::string value,float s,int future) const {
    Ids result;
    if(value==upper(value)&&!lookup("g:"+value,result)) value=lower(value);
    if(future<0&&lookup("n:"+value,result)) return stress(result,s);
    if(!lookup("g:"+value,result)&&!lookup("s:"+value,result)) return spell(value);
    return stress(result,s);
}
Ids AtomFrontend::morphology(std::string w,float s,int future) const {
    auto known=[&](const std::string& v) { Ids p; return lookup("g:"+v,p)||lookup("s:"+v,p); };
    std::string stem; int kind=0;
    if(w.size()>=3&&ends(w,"s")) {
        if(!ends(w,"ss")&&known(w.substr(0,w.size()-1))) stem=w.substr(0,w.size()-1);
        else if((ends(w,"'s")||(w.size()>4&&ends(w,"es")&&!ends(w,"ies")))&&known(w.substr(0,w.size()-2))) stem=w.substr(0,w.size()-2);
        else if(w.size()>4&&ends(w,"ies")&&known(w.substr(0,w.size()-3)+"y")) stem=w.substr(0,w.size()-3)+"y";
        kind=1;
    }
    if(stem.empty()&&w.size()>=4&&ends(w,"d")) {
        if(!ends(w,"dd")&&known(w.substr(0,w.size()-1))) stem=w.substr(0,w.size()-1);
        else if(w.size()>4&&ends(w,"ed")&&!ends(w,"eed")&&known(w.substr(0,w.size()-2))) stem=w.substr(0,w.size()-2);
        kind=2;
    }
    if(stem.empty()&&w.size()>=5&&ends(w,"ing")) {
        if(w.size()>5&&known(w.substr(0,w.size()-3))) stem=w.substr(0,w.size()-3);
        else if(known(w.substr(0,w.size()-3)+"e")) stem=w.substr(0,w.size()-3)+"e";
        else if(w.size()>5&&((w[w.size()-4]==w[w.size()-5]&&std::string("bcdgklmnprstvxz").find(w[w.size()-4])!=std::string::npos)||ends(w,"cking"))&&known(w.substr(0,w.size()-4))) stem=w.substr(0,w.size()-4);
        kind=3;
        if(std::isnan(s)) s=0.5f;
    }
    if(stem.empty()) return {};
    Ids p=lexicon(stem,s,future);
    if(p.empty()) return {};
    uint8_t last=p.back();
    auto one_of=[](uint8_t id,std::initializer_list<int> values) { for(int v:values) if(id==v) return true; return false; };
    if(kind==1) {
        if(one_of(last,{58,62,53,48,119})) p.push_back(61);
        else { if(one_of(last,{61,68,131,147,133,82})) p.push_back(177); p.push_back(68); }
    } else if(kind==2) {
        if(one_of(last,{58,53,48,119,131,61,133})) p.push_back(62);
        else if(last==46) { p.push_back(177); p.push_back(46); }
        else if(last!=62) p.push_back(46);
        else {
            if(p.size()>1&&one_of(p[p.size()-2],{24,25,31,39,41,51,63,72,69,83,86,102,123,135,138})) p.back()=125;
            if(p.size()==1) p.push_back(102); else p.push_back(177);
            p.push_back(46);
        }
    } else {
        if(p.size()>1&&last==62&&one_of(p[p.size()-2],{24,25,31,39,41,51,63,72,69,83,86,102,123,135,138})) p.back()=125;
        p.push_back(102); p.push_back(112);
    }
    return p;
}
Ids AtomFrontend::word(std::string value,int future,bool* spelled) const {
    if(spelled) *spelled=false;
    const float s=capitalization(value);
    const std::string lo=lower(value);
    // Literal blank POS tag, matching upstream --frontend rule-misaki.
    if(dotted_name(value)) return spell(value);
    if(value=="a"||value=="A") return phones("ˈA"); // the letter; process() guesses the article
    if(value=="an"||value=="An"||value=="AN") return phones("ɐn");
    if(value=="am"||value=="Am"||value=="AM") {
        if(value=="am"&&future>=0) return phones("ɐm");
        Ids p; if(lookup("g:am",p)) return p;
    }
    if(value=="to"||value=="To") {
        if(future>=0) return phones(future?"tʊ":"tə");
        Ids p; if(lookup("g:to",p)) return p;
    }
    if(value=="in"||value=="In"||value=="IN") return phones("ˈɪn");
    if(value=="the"||value=="The") return phones(future==1?"ði":"ðə");
    if(value=="%") return lexicon("percent",NAN,future);
    if(value=="&") return lexicon("and",NAN,future);
    if(value=="+") return lexicon("plus",NAN,future);
    if(value=="@") return lexicon("at",NAN,future);
    Ids p;
    auto known=[&](const std::string& v) { Ids a; return lookup("g:"+v,a)||lookup("s:"+v,a); };
    if(value.size()>1&&value!=lo&&!known(value)&&
       (value==upper(value)||value.substr(1)==lower(value.substr(1)))&&
       (known(lo)||!morphology(lo,s,future).empty())) value=lo;
    if(known(value)) return lexicon(value,s,future);
    if(ends(value,"s'")&&known(value.substr(0,value.size()-2)+"'s")) return lexicon(value.substr(0,value.size()-2)+"'s",s,future);
    if(ends(value,"'")&&known(value.substr(0,value.size()-1))) return lexicon(value.substr(0,value.size()-1),s,future);
    p=morphology(value,s,future);
    if(!p.empty()) return p;
    if(value.find('-')!=std::string::npos) {
        // G2P.retokenize/resolve_tokens: an unknown hyphenated word is resolved
        // from right to left, then joined without spaces and with weaker stress
        // on the lighter half of its components. Known compounds took the
        // dictionary path above, preserving their supplied stress.
        struct Part { std::string text; Ids ids; };
        std::vector<Part> parts;
        for(size_t begin=0;begin<value.size();) {
            size_t end=value.find('-',begin);
            if(end==std::string::npos) end=value.size();
            if(end>begin) parts.push_back({value.substr(begin,end-begin),{}});
            begin=end+1;
        }
        bool any_spelled=false;
        for(size_t i=parts.size();i-->0;) {
            bool part_spelled=false;
            parts[i].ids=word(parts[i].text,future,&part_spelled);
            any_spelled|=part_spelled;
            future=future_context(parts[i].ids,future);
        }
        std::vector<std::tuple<bool,size_t,size_t>> indices;
        size_t primary_count=0;
        for(size_t i=0;i<parts.size();++i) {
            if(parts[i].ids.empty()) continue;
            bool primary=std::find(parts[i].ids.begin(),parts[i].ids.end(),156)!=parts[i].ids.end();
            size_t weight=0;
            for(uint8_t id:parts[i].ids) {
                bool double_weight=false;
                for(int d:{24,25,31,33,39,41,82,133}) double_weight|=id==d;
                weight+=double_weight?2:1;
            }
            indices.emplace_back(primary,weight,i);
            primary_count+=primary;
        }
        if(indices.size()==2&&parts[std::get<2>(indices[0])].text.size()==1) {
            auto& ids=parts[std::get<2>(indices[1])].ids;
            ids=stress(ids,-0.5f);
        } else if(indices.size()>=2&&primary_count>(indices.size()+1)/2) {
            std::sort(indices.begin(),indices.end());
            for(size_t i=0;i<indices.size()/2;++i) {
                auto& ids=parts[std::get<2>(indices[i])].ids;
                ids=stress(ids,-0.5f);
            }
        }
        for(const auto& part:parts) p.insert(p.end(),part.ids.begin(),part.ids.end());
        if(spelled) *spelled=any_spelled;
        return p;
    }
    p=spell(value);
    if(spelled) *spelled=true;
    return p;
}
std::string AtomFrontend::normalize(const std::string& input) const {
    if(input.empty()||input.size()>20000) throw std::invalid_argument("expected nonempty text <=20000 bytes");
    std::string text=input;
    replace_all(text,"‘","'"); replace_all(text,"’","'");
    // Reuse the existing number/date/ordinal normalizer only on numeric units.
    // Applying it to all text would expand contractions and erase Misaki case.
    std::string result,unit;
    auto flush=[&]() {
        if(unit.empty()) return;
        bool numeric=std::any_of(unit.begin(),unit.end(),[](unsigned char c){return c>='0'&&c<='9';});
        if(numeric) {
            bool negative=unit.size()>1&&unit[0]=='-'&&unit[1]>='0'&&unit[1]<='9';
            std::string expanded=V2Frontend().normalize(negative?unit.substr(1):unit);
            // Lexicon.get_number drops num2words' "and" for ordinary numbers;
            // the conjunction between currency units remains explicit.
            if(unit.find('$')==std::string::npos&&unit.find("£")==std::string::npos&&unit.find("€")==std::string::npos)
                replace_all(expanded," and "," ");
            // resolve_tokens prespaces mixed numeric/symbol groups.
            replace_all(expanded,"%"," %");
            if(negative) result+="minus ";
            result+=expanded;
        } else result+=unit;
        unit.clear();
    };
    for(unsigned char c:text) {
        if(std::isspace(c)) { flush(); if(!result.empty()&&result.back()!=' ') result+=' '; }
        else unit.push_back(c);
    }
    flush(); if(!result.empty()&&result.back()==' ') result.pop_back();
    return result;
}
AtomFrontendResult AtomFrontend::process(const std::string& text) const {
    struct Token { std::string text; bool space=false; Ids ids; };
    AtomFrontendResult result; result.normalized_text=normalize(text);
    std::vector<Token> tokens;
    const auto& input=result.normalized_text;
    for(size_t i=0;i<input.size();) {
        unsigned char c=input[i];
        if(std::isspace(c)) { if(!tokens.empty()) tokens.back().space=true; ++i; continue; }
        size_t begin=i;
        size_t dotted_end=i;
        while(dotted_end<input.size()) {
            unsigned char d=input[dotted_end];
            if(d!='.'&&!(d<128&&std::isalpha(d))) break;
            ++dotted_end;
        }
        bool dotted=dotted_name(std::string_view(input).substr(i,dotted_end-i));
        bool unicode_punctuation=false;
        for(const std::string mark:{"—","…","“","”"})
            if(input.compare(i,mark.size(),mark)==0) {
                i+=mark.size(); unicode_punctuation=true; break;
            }
        // Preserve case and contractions; apostrophes/dashes stay within words.
        if(dotted) i=dotted_end;
        else if(unicode_punctuation) {}
        else if(std::isalpha(c)||c>=128) {
            for(++i;i<input.size();++i) {
                unsigned char d=input[i];
                if(!(std::isalpha(d)||d>=128||d=='\''||(d=='-'&&i+1<input.size()&&std::isalpha(static_cast<unsigned char>(input[i+1]))))) break;
                if(input.compare(i,3,"—")==0||input.compare(i,3,"…")==0||
                   input.compare(i,3,"“")==0||input.compare(i,3,"”")==0) break;
            }
            if(i<input.size()&&input[i]=='.'&&abbreviation(std::string_view(input).substr(begin,i-begin))) ++i;
        } else ++i;
        tokens.push_back({input.substr(begin,i-begin),false,{}});
    }
    auto is_word=[&](size_t n) {
        return n<tokens.size()&&std::isalnum(static_cast<unsigned char>(tokens[n].text[0]));
    };
    int future=-1;
    for(size_t n=tokens.size();n-->0;) {
        auto& t=tokens[n];
        // Upstream's default POS Misaki keeps tagged punctuation, so the model
        // sees comma pauses and sentence-final marks. Other junk-only tokens
        // are removed by G2P.resolve_tokens without changing context.
        const std::string punctuation=";:,.!?()\"";
        if(t.text.size()==1&&punctuation.find(t.text[0])!=std::string::npos) t.ids=phones(t.text.c_str());
        else if(t.text.find_first_not_of("',-._/")==std::string::npos) continue;
        else if(t.text=="—"||t.text=="…"||t.text=="“"||t.text=="”") t.ids=phones(t.text.c_str());
        else if((t.text=="a"||t.text=="A")&&is_word(n+1)&&(t.text=="a"||!is_word(n-1))) {
            // Misaki reads "a" as ɐ only with a determiner POS tag, else as
            // the letter ˈA. Without a tagger, guess the determiner: "a"
            // before a word, but not a capital A after one ("plan A works").
            t.ids=phones("ɐ");
        } else {
            bool spelled=false;
            t.ids=word(t.text,future,&spelled);
            if(t.ids.empty()) throw std::invalid_argument("cannot pronounce Atom word: "+t.text);
            if(spelled) result.spelled_words.push_back(t.text);
        }
        future=future_context(t.ids,future);
    }
    result.tokens.push_back(0);
    for(auto& t:tokens) {
        // en.G2P(version=None) final phone replacements.
        for(uint8_t& id:t.ids) { if(id==125) id=36; if(id==148) id=62; }
        result.tokens.insert(result.tokens.end(),t.ids.begin(),t.ids.end());
        if(t.space) result.tokens.push_back(16);
    }
    if(result.tokens.size()>511) throw std::invalid_argument("Atom text exceeds 510 phonemes; split at sentence punctuation");
    if(result.tokens.size()<2) throw std::invalid_argument("Atom text has no phonemes");
    result.tokens.push_back(0);
    std::reverse(result.spelled_words.begin(),result.spelled_words.end());
    return result;
}
bool AtomFrontend::abbreviation(std::string_view word) const {
    if(word.empty()) return false;
    const std::string key=std::string(word)+".";
    Ids ids; return lookup("g:"+key,ids)||lookup("s:"+key,ids);
}
std::string AtomFrontend::next_sentence(const std::string& text,size_t& cursor) const {
    // Same punctuation boundary and closing-quote policy as Sano.
    size_t end=cursor;
    do {
        end=text.find_first_of(".!?;",end);
        if(end==std::string::npos) break;
        if(text[end]!='.') break;
        // A decimal point or an internal dotted initial is not a sentence
        // boundary (3.14, U.S.A.), nor is a period followed by more text in
        // lower case (U.S.A. is) or ending an abbreviation (Dr. Smith).
        size_t word=end;
        while(word>cursor&&std::isalpha(static_cast<unsigned char>(text[word-1]))) --word;
        const size_t next=text.find_first_not_of(" \t\r\n",end+1);
        if(end+1<text.size()&&std::isalnum(static_cast<unsigned char>(text[end+1]))) ++end;
        else if(next!=std::string::npos&&(std::islower(static_cast<unsigned char>(text[next]))||
                                         abbreviation(std::string_view(text).substr(word,end-word)))) ++end;
        else break;
    } while(end<text.size());
    if(end==std::string::npos) end=text.size();
    else {
        end=text.find_first_not_of(".!?;\"')]}",end+1);
        if(end==std::string::npos) end=text.size();
    }
    std::string sentence=text.substr(cursor,end-cursor);
    cursor=end;
    return sentence;
}
} // namespace inflect
