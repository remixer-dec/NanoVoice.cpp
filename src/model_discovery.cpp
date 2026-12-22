#include "model_discovery.h"

#include "../ggml/include/gguf.h"

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <dirent.h>
#include <strings.h>
#include <sys/stat.h>
#include <tuple>

namespace inflect {
namespace {

constexpr int kMaxDepth = 3;

// Files a model needs besides itself.
enum Kind { kSnl, kAlx, kIvl2, kCmudict, kVocoder, kKinds };

struct Walk {
    std::vector<FoundModel> models; // family, model, graph and parameters set
    std::vector<std::string> files[kKinds];
};

bool has_extension(const std::string& name, const char* extension) {
    const size_t length = std::strlen(extension);
    return name.size() > length && strcasecmp(name.c_str() + name.size() - length, extension) == 0;
}

// Reads the architecture, and a Sano model's graph and size, from path.
std::string describe(const std::string& path, FoundModel& model) {
    gguf_init_params params{};
    params.no_alloc = true;
    gguf_context* ctx = gguf_init_from_file(path.c_str(), params);
    if (ctx == nullptr) return "";
    const auto text = [&](const char* name) -> std::string {
        const int64_t key = gguf_find_key(ctx, name);
        return key >= 0 && gguf_get_kv_type(ctx, key) == GGUF_TYPE_STRING ? gguf_get_val_str(ctx, key) : "";
    };
    const std::string architecture = text("general.architecture");
    model.graph = architecture == "sanotts-piperlite" ? "piperlite" : text("sanotts.graph");
    const int64_t count = gguf_find_key(ctx, "sanotts.parameter_count");
    if (count >= 0 && gguf_get_kv_type(ctx, count) == GGUF_TYPE_UINT64) {
        model.parameters = static_cast<uint32_t>(gguf_get_val_u64(ctx, count));
    }
    gguf_free(ctx);
    return architecture;
}

std::string magic_of(const std::string& path, long offset = 0) {
    char magic[4] = {};
    if (std::FILE* file = std::fopen(path.c_str(), "rb")) {
        const size_t read = std::fseek(file, offset, SEEK_SET) == 0 ? std::fread(magic, 1, sizeof(magic), file) : 0;
        std::fclose(file);
        if (read == sizeof(magic)) return std::string(magic, sizeof(magic));
    }
    return "";
}

void add_gguf(const std::string& path, Walk& walk) {
    static const std::pair<const char*, ModelFamily> kFamilies[] = {
        {"inflect-acoustic", ModelFamily::V1},  {"inflect-v2", ModelFamily::V2},
        {"sanotts", ModelFamily::Sano},         {"sanotts-piperlite", ModelFamily::Sano},
        {"inflect-atom-v3", ModelFamily::Atom}, {"chotu-tts-v0.3", ModelFamily::Chotu},
    };
    FoundModel model{};
    model.model = path;
    const std::string architecture = describe(path, model);
    if (architecture == "inflect-vocoder") walk.files[kVocoder].push_back(path);
    for (const auto& family : kFamilies) {
        if (architecture != family.first) continue;
        model.family = family.second;
        walk.models.push_back(model);
    }
}

void scan(const std::string& folder, int depth, Walk& walk) {
    DIR* dir = opendir(folder.c_str());
    if (dir == nullptr) return;
    std::vector<std::string> names;
    while (const dirent* entry = readdir(dir)) {
        if (entry->d_name[0] != '.') names.push_back(entry->d_name);
    }
    closedir(dir); // before descending: FAT allows few open directories
    std::sort(names.begin(), names.end());
    for (const std::string& name : names) {
        const std::string path = folder + "/" + name;
        struct stat info;
        if (stat(path.c_str(), &info) != 0) continue;
        if (S_ISDIR(info.st_mode)) {
            if (depth < kMaxDepth) scan(path, depth + 1, walk);
        } else if (has_extension(name, ".gguf")) {
            add_gguf(path, walk);
        } else if (has_extension(name, ".nvl") || has_extension(name, ".snl") ||
                   has_extension(name, ".alx")) {
            // Told apart by magic; a ruleset (SNLR) names the format it
            // replaces at byte 8. .snl and .alx are the older names.
            const std::string magic = magic_of(path);
            const bool atom = magic == "ALX2" || (magic == "SNLR" && magic_of(path, 8) == "ALX2");
            walk.files[atom ? kAlx : kSnl].push_back(path);
        } else if (has_extension(name, ".bin")) {
            const std::string magic = magic_of(path);
            if (magic == "IVL2") walk.files[kIvl2].push_back(path);
            if (magic == "CMD2") walk.files[kCmudict].push_back(path);
        }
    }
}

std::string folder_of(const std::string& path) { return path.substr(0, path.rfind('/')); }

std::string nearest(const std::string& model, const std::vector<std::string>& candidates) {
    const std::string home = folder_of(model) + "/";
    const std::string* best = nullptr;
    std::tuple<long, long, long> best_rank;
    for (const std::string& candidate : candidates) {
        const std::string folder = folder_of(candidate) + "/";
        size_t shared = 0;
        for (size_t i = 0; i < std::min(home.size(), folder.size()) && home[i] == folder[i]; ++i) {
            if (home[i] == '/') shared = i;
        }
        const long depth = std::count(folder.begin(), folder.end(), '/');
        // In one folder, a .nvl lexicon wins over one left with an older name.
        const long older = !has_extension(candidate, ".nvl");
        const std::tuple<long, long, long> rank{-static_cast<long>(shared), depth, older};
        if (best == nullptr || rank < best_rank) best = &candidate, best_rank = rank;
    }
    return best != nullptr ? *best : "";
}

Kind lexicon_kind(ModelFamily family) {
    switch (family) {
    case ModelFamily::V1: return kCmudict;
    case ModelFamily::V2: return kIvl2;
    case ModelFamily::Sano: return kSnl;
    case ModelFamily::Atom:
    case ModelFamily::Chotu: return kAlx;
    }
    return kSnl;
}

} // namespace

std::vector<FoundModel> find_models(const std::string& root) {
    Walk walk;
    scan(root, 0, walk);
    std::vector<FoundModel> found;
    for (FoundModel model : walk.models) {
        const std::string& path = model.model;
        const std::string folder = folder_of(path);
        const bool alone = folder != root &&
            std::count_if(walk.models.begin(), walk.models.end(),
                          [&](const auto& other) { return folder_of(other.model) == folder; }) == 1;
        const std::string file = path.substr(folder.size() + 1);
        model.id = alone ? folder.substr(folder.rfind('/') + 1) : file.substr(0, file.size() - 5);
        model.lexicon = nearest(path, walk.files[lexicon_kind(model.family)]);
        if (model.family == ModelFamily::V1) model.vocoder = nearest(path, walk.files[kVocoder]);
        found.push_back(std::move(model));
    }
    // Paths were walked in order, so the stable sort keeps the first of an id.
    std::stable_sort(found.begin(), found.end(), [](const FoundModel& a, const FoundModel& b) {
        return std::tie(a.family, a.id) < std::tie(b.family, b.id);
    });
    found.erase(std::unique(found.begin(), found.end(),
                            [](const FoundModel& a, const FoundModel& b) {
                                return a.family == b.family && a.id == b.id;
                            }),
                found.end());
    return found;
}

} // namespace inflect
