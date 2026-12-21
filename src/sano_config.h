#pragma once

#include "model_loader.h"

#include <array>
#include <cstdint>
#include <cmath>
#include <cstdio>
#include <string>

namespace inflect {

inline int32_t sano_round_half_even(float value) {
    const float lower = std::floor(value);
    const float fraction = value - lower;
    if (fraction < 0.5f) return static_cast<int32_t>(lower);
    if (fraction > 0.5f) return static_cast<int32_t>(lower + 1.0f);
    const int32_t lower_int = static_cast<int32_t>(lower);
    return (lower_int & 1) == 0 ? lower_int : lower_int + 1;
}

// Sano voices share the text frontend and metadata; the graph selects how
// phoneme ids become audio. Piperlite: duration and acoustic front, neural
// decoder. Nano: the same front (local features, mel output), then a
// harmonic-plus-noise control network and synthesizer. Tiny: one network
// predicts durations and synth controls from the ids.
enum class SanoGraph { Piperlite, Nano, Tiny };

struct SanoConfig {
    static constexpr int32_t kPadId = 0;
    static constexpr int32_t kBosId = 1;
    static constexpr int32_t kEosId = 2;
    static constexpr int32_t kSchwaFallbackId = 59;
    static constexpr int32_t kHopLength = 256;

    SanoGraph graph = SanoGraph::Piperlite;
    std::string voice;
    std::string language;
    std::string espeak_voice;
    std::string frontend_hash;

    int32_t sample_rate = 22050;
    int32_t hop_length = kHopLength;
    float duration_length_scale = 1.0f;

    int32_t duration_vocab = 0;
    int32_t duration_hidden = 0;
    int32_t duration_depth = 0;
    int32_t duration_kernel = 5;
    int32_t duration_max_tokens = 0;
    int32_t duration_max_duration = 0;

    int32_t acoustic_vocab = 0;
    int32_t acoustic_hidden = 0;
    int32_t acoustic_token_depth = 0;
    int32_t acoustic_depth = 0;
    int32_t acoustic_kernel = 5;
    int32_t acoustic_out_channels = 0;
    // Nano fronts were trained without utterance-wide position features.
    bool local_features = false;

    std::array<int32_t, 4> decoder_channels{{0, 0, 0, 0}};
    std::array<int32_t, 3> decoder_up_kernels{{16, 16, 8}};
    std::array<int32_t, 3> decoder_up_strides{{8, 8, 4}};
    std::array<int32_t, 3> decoder_up_paddings{{4, 4, 2}};
    int32_t decoder_pre_kernel = 7;
    int32_t decoder_post_kernel = 7;

    // bit 0/1/2 -> residual-bank branches using kernels 3/5/7.
    std::array<uint8_t, 3> decoder_branch_masks{{7, 7, 7}};

    int32_t post_filter_channels = 0;
    int32_t post_filter_layers = 0;
    int32_t post_filter_kernel = 9;
    float post_filter_scale = 0.0f;

    // Voice-specific punctuation ids copied from phoneme_id_map by the
    // converter.  Keeping these scalar avoids a heap map in the embedded
    // runtime; the full mapping is only needed offline when building SNL1.
    int32_t space_id = -1;
    int32_t apostrophe_id = -1;
    int32_t bang_id = -1;
    int32_t lparen_id = -1;
    int32_t rparen_id = -1;
    int32_t comma_id = -1;
    int32_t dash_id = -1;
    int32_t period_id = -1;
    int32_t colon_id = -1;
    int32_t semicolon_id = -1;
    int32_t question_id = -1;
    int32_t quote_id = -1;

    // Piper >= 1.5 vowel clusters, (first << 16) | (second << 8) | merged id.
    std::array<uint32_t, 8> clusters{};
    int32_t cluster_count = 0;

    // Piperlite frames ids as [BOS, PAD, (id, PAD)*, EOS]; nano and tiny
    // voices as [BOS, id*, EOS].
    bool pad_tokens() const { return graph == SanoGraph::Piperlite; }
    bool has_front() const { return graph != SanoGraph::Tiny; }

    int32_t punctuation_id(char value) const {
        switch (value) {
            case '\'': return apostrophe_id;
            case '!': return bang_id;
            case '(': return lparen_id;
            case ')': return rparen_id;
            case ',': return comma_id;
            case '-': return dash_id;
            case '.': return period_id;
            case ':': return colon_id;
            case ';': return semicolon_id;
            case '?': return question_id;
            case '"': return quote_id;
            default: return -1;
        }
    }

    int32_t clamp_id(int32_t id, int32_t vocab) const {
        if (id >= 0 && id < vocab) return id;
        return kSchwaFallbackId < vocab ? kSchwaFallbackId : kPadId;
    }

    bool branch_enabled(int stage, int branch) const {
        return stage >= 0 && stage < 3 && branch >= 0 && branch < 3 &&
               (decoder_branch_masks[stage] & (1u << branch)) != 0;
    }

    int branch_count(int stage) const {
        if (stage < 0 || stage >= 3) return 0;
        uint8_t mask = decoder_branch_masks[stage];
        return static_cast<int>(mask & 1u) +
               static_cast<int>((mask >> 1) & 1u) +
               static_cast<int>((mask >> 2) & 1u);
    }

    bool load(const ModelLoader& loader) {
        const std::string architecture =
            loader.get_string("general.architecture", "");
        // Files converted before the graph key name the architecture
        // "sanotts-piperlite".
        const std::string graph_name = architecture == "sanotts-piperlite" ? "piperlite"
            : architecture == "sanotts" ? loader.get_string("sanotts.graph", "") : "";
        if (graph_name == "piperlite") graph = SanoGraph::Piperlite;
        else if (graph_name == "nano") graph = SanoGraph::Nano;
        else if (graph_name == "tiny") graph = SanoGraph::Tiny;
        else {
            std::fprintf(stderr,
                         "[SanoConfig] incompatible architecture: %s graph=%s\n",
                         architecture.c_str(), graph_name.c_str());
            return false;
        }
        local_features = graph == SanoGraph::Nano;
        const int32_t layout_version =
            loader.get_i32("sanotts.layout_version", 0);
        if (layout_version != 1) {
            std::fprintf(stderr,
                         "[SanoConfig] unsupported layout version: %d\n",
                         layout_version);
            return false;
        }

        voice = loader.get_string("sanotts.voice", "");
        language = loader.get_string("sanotts.language", "");
        espeak_voice = loader.get_string("sanotts.espeak_voice", "");
        frontend_hash = loader.get_string("sanotts.frontend.map_hash", "");
        sample_rate = loader.get_i32("sanotts.sample_rate", 22050);
        hop_length = loader.get_i32("sanotts.hop_length", 0);
        duration_length_scale =
            loader.get_f32("sanotts.duration_length_scale", 1.0f);

        duration_vocab = loader.get_i32("sanotts.duration.vocab_size", 0);
        duration_hidden = loader.get_i32("sanotts.duration.hidden", 0);
        duration_depth = loader.get_i32("sanotts.duration.depth", 0);
        duration_kernel = loader.get_i32("sanotts.duration.kernel", 0);
        duration_max_tokens =
            loader.get_i32("sanotts.duration.max_tokens", 0);
        duration_max_duration =
            loader.get_i32("sanotts.duration.max_duration", 0);

        acoustic_vocab = loader.get_i32("sanotts.acoustic.vocab_size", 0);
        acoustic_hidden = loader.get_i32("sanotts.acoustic.hidden", 0);
        acoustic_token_depth =
            loader.get_i32("sanotts.acoustic.token_depth", 0);
        acoustic_depth = loader.get_i32("sanotts.acoustic.depth", 0);
        acoustic_kernel = loader.get_i32("sanotts.acoustic.kernel", 0);
        acoustic_out_channels =
            loader.get_i32("sanotts.acoustic.out_channels", 0);

        for (int index = 0; index < 4; ++index) {
            decoder_channels[index] = loader.get_i32(
                "sanotts.decoder.channel" + std::to_string(index), 0);
        }
        decoder_pre_kernel =
            loader.get_i32("sanotts.decoder.pre_kernel", 7);
        decoder_post_kernel =
            loader.get_i32("sanotts.decoder.post_kernel", 7);
        for (int stage = 0; stage < 3; ++stage) {
            decoder_up_kernels[stage] = loader.get_i32(
                "sanotts.decoder.up" + std::to_string(stage) + "_kernel",
                decoder_up_kernels[stage]);
            decoder_up_strides[stage] = loader.get_i32(
                "sanotts.decoder.up" + std::to_string(stage) + "_stride",
                decoder_up_strides[stage]);
            decoder_up_paddings[stage] = loader.get_i32(
                "sanotts.decoder.up" + std::to_string(stage) + "_padding",
                decoder_up_paddings[stage]);
            decoder_branch_masks[stage] = static_cast<uint8_t>(loader.get_i32(
                "sanotts.decoder.stage" + std::to_string(stage) +
                    "_branch_mask",
                0));
        }

        post_filter_channels =
            loader.get_i32("sanotts.decoder.post_filter_channels", 0);
        post_filter_layers =
            loader.get_i32("sanotts.decoder.post_filter_layers", 0);
        post_filter_kernel =
            loader.get_i32("sanotts.decoder.post_filter_kernel", 9);
        post_filter_scale =
            loader.get_f32("sanotts.decoder.post_filter_scale", 0.0f);

        space_id = loader.get_i32("sanotts.frontend.space_id", -1);
        apostrophe_id =
            loader.get_i32("sanotts.frontend.punc.apostrophe", -1);
        bang_id = loader.get_i32("sanotts.frontend.punc.bang", -1);
        lparen_id = loader.get_i32("sanotts.frontend.punc.lparen", -1);
        rparen_id = loader.get_i32("sanotts.frontend.punc.rparen", -1);
        comma_id = loader.get_i32("sanotts.frontend.punc.comma", -1);
        dash_id = loader.get_i32("sanotts.frontend.punc.dash", -1);
        period_id = loader.get_i32("sanotts.frontend.punc.period", -1);
        colon_id = loader.get_i32("sanotts.frontend.punc.colon", -1);
        semicolon_id =
            loader.get_i32("sanotts.frontend.punc.semicolon", -1);
        question_id = loader.get_i32("sanotts.frontend.punc.question", -1);
        quote_id = loader.get_i32("sanotts.frontend.punc.quote", -1);
        cluster_count = loader.get_i32("sanotts.frontend.cluster_count", 0);
        if (cluster_count < 0 || cluster_count > static_cast<int32_t>(clusters.size())) {
            std::fprintf(stderr, "[SanoConfig] too many vowel clusters: %d\n", cluster_count);
            return false;
        }
        for (int index = 0; index < cluster_count; ++index)
            clusters[index] = static_cast<uint32_t>(
                loader.get_i32("sanotts.frontend.cluster" + std::to_string(index), 0));

        return validate();
    }

    bool validate() const {
        if (sample_rate <= 0 || hop_length != kHopLength ||
            !(duration_length_scale > 0.0f) || !std::isfinite(duration_length_scale) ||
            duration_vocab <= 0 || duration_max_tokens <= 0) {
            std::fprintf(stderr, "[SanoConfig] invalid audio or token geometry\n");
            return false;
        }
        if (frontend_hash.size() != 64 || voice.empty() || language.empty()) {
            std::fprintf(stderr, "[SanoConfig] invalid frontend metadata\n");
            return false;
        }
        if (!has_front()) return true;
        if (duration_hidden <= 0 || duration_depth <= 0 ||
            duration_kernel <= 0 || (duration_kernel & 1) == 0 ||
            duration_max_duration <= 0 || acoustic_vocab <= 0 || acoustic_hidden <= 0 ||
            acoustic_token_depth <= 0 || acoustic_depth <= 0 ||
            acoustic_kernel <= 0 || (acoustic_kernel & 1) == 0 ||
            acoustic_out_channels <= 0) {
            std::fprintf(stderr, "[SanoConfig] invalid front geometry\n");
            return false;
        }
        if (graph != SanoGraph::Piperlite) return true;
        for (int32_t channel : decoder_channels) {
            if (channel <= 0) {
                std::fprintf(stderr, "[SanoConfig] invalid decoder channels\n");
                return false;
            }
        }
        for (int stage = 0; stage < 3; ++stage) {
            const uint8_t mask = decoder_branch_masks[stage];
            if ((mask & 0x07u) == 0 || (mask & ~0x07u) != 0 ||
                decoder_up_kernels[stage] <= 0 ||
                decoder_up_strides[stage] <= 0 ||
                decoder_up_paddings[stage] < 0) {
                std::fprintf(stderr, "[SanoConfig] invalid decoder stage geometry\n");
                return false;
            }
            if (static_cast<int64_t>(decoder_up_kernels[stage]) -
                    2LL * decoder_up_paddings[stage] != decoder_up_strides[stage]) {
                std::fprintf(stderr, "[SanoConfig] upsample must preserve stride phase\n");
                return false;
            }
        }
        if (static_cast<int64_t>(decoder_up_strides[0]) *
                decoder_up_strides[1] * decoder_up_strides[2] != kHopLength) return false;
        if (decoder_pre_kernel <= 0 || (decoder_pre_kernel & 1) == 0 ||
            decoder_post_kernel <= 0 || (decoder_post_kernel & 1) == 0) {
            std::fprintf(stderr, "[SanoConfig] invalid decoder edge kernels\n");
            return false;
        }
        if ((post_filter_channels == 0) != (post_filter_layers == 0) ||
            post_filter_channels < 0 || post_filter_layers < 0 ||
            (post_filter_channels > 0 &&
             (post_filter_kernel <= 0 || (post_filter_kernel & 1) == 0))) {
            std::fprintf(stderr, "[SanoConfig] invalid post-filter geometry\n");
            return false;
        }
        return true;
    }
};

} // namespace inflect
