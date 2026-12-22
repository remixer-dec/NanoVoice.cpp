#pragma once

#include <cstdint>
#include <string>
#include <vector>

namespace inflect {

enum class ModelFamily { V1, V2, Sano, Atom, Chotu };

// A model found on disk with the files it needs (empty when missing). id
// names it among its family: its folder when it is the only model there,
// otherwise its file name without the extension.
struct FoundModel {
    ModelFamily family;
    std::string id, model, lexicon, vocoder; // vocoder: V1 only
    std::string graph;                       // Sano only: piperlite, nano or tiny
    uint32_t parameters = 0;                 // Sano only
};

// Walks root and up to three folders below it, so file and folder names are
// free. GGUFs are told apart by general.architecture, lexicons by magic:
// .nvl (or the older .snl, .alx) SNL1/SNL2 for Sano, ALX2 for Atom and Chotu,
// SNLR for whichever its source was; .bin IVL2 for V2, CMD2 for V1's cmudict.
// Each model takes the nearest lexicon of its kind, and V1 the nearest
// vocoder: the one sharing the deepest folder with it, then the shallowest,
// then a .nvl lexicon, then the first by path. Sorted by family, then id; ids
// are unique within a family.
std::vector<FoundModel> find_models(const std::string& root);

} // namespace inflect
