#pragma once

#include "../ggml/include/ggml.h"
#include "../ggml/include/ggml-backend.h"
#include "../ggml/include/ggml-alloc.h"
#include "../ggml/include/gguf.h"
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace inflect {

class ModelLoader {
public:
    ModelLoader() = default;
    ~ModelLoader();

    ModelLoader(const ModelLoader&) = delete;
    ModelLoader& operator=(const ModelLoader&) = delete;

    // Load GGUF file, allocate backend buffer for weights
    bool load(const std::string& path);
    bool load_selected(const std::string& path, const std::vector<std::string>& prefixes);
    bool open(const std::string& path);
    bool select(const std::vector<std::string>& prefixes);
    void release_selected();
    // Optional bounded cache for small models; larger models stay stage-loaded.
    bool cache_weights(size_t max_bytes);

    // ── Tensor access ──────────────────────────────────────────────
    ggml_tensor* get_tensor(const std::string& name) const;
    bool has_tensor(const std::string& name) const;

    // Logical F32 values of a selected tensor of any GGML type. Lossy
    // converters may pad rows ("<family>.pad.<name>" = logical width) or run
    // Q2_K blocks across rows ("<family>.flat.<name>" = logical size).
    template<class Vector> void read_f32(const std::string& name, const std::string& family, Vector& out) const;

    // Rebuild a tensor stored as a flat run of blocks as `rows` rows of `type`
    // (each padded to whole blocks) whenever it is selected, so GGML can
    // multiply it. Call after open() and before selecting it.
    bool unpack_rows(const std::string& name, int64_t count, int64_t rows, ggml_type type);

    // Frees the GGUF metadata (key/value store and tensor catalog) once the
    // model is configured; metadata reads then return their defaults.
    // Tensors stay selectable.
    void drop_metadata();

    // ── Metadata access ────────────────────────────────────────────
    int32_t     get_i32(const std::string& key, int32_t default_val = 0) const;
    float       get_f32(const std::string& key, float default_val = 0.0f) const;
    std::string get_string(const std::string& key, const std::string& default_val = "") const;
    bool has_key(const std::string& key) const;

    // ── Contexts ───────────────────────────────────────────────────
    ggml_context*         ctx()     const { return ctx_; }
    ggml_backend_buffer_t buffer()  const { return buffer_; }

    // Debug
    std::vector<std::string> tensor_names() const;
    size_t n_tensors() const;

private:
    void release_weights();

    gguf_context*         gguf_   = nullptr;
    ggml_context*         ctx_    = nullptr;
    ggml_backend_buffer_t buffer_ = nullptr;
    std::FILE*            file_   = nullptr;
    std::string           path_;
    std::vector<ggml_tensor*> selected_tensors_;
    // File order, with absolute file offsets: all select() needs from the GGUF.
    std::vector<std::pair<ggml_tensor*, size_t>> tensors_;
    struct Unpacked {
        ggml_type type;     // as stored in the file
        size_t bytes;       // in the file
        int64_t count;      // logical values
    };
    std::vector<std::pair<const ggml_tensor*, Unpacked>> unpacked_;
    const Unpacked* unpacked(const ggml_tensor* tensor) const;
    bool read_unpacked(ggml_tensor* tensor, const Unpacked& packed);
    bool cached_weights_ = false;
};

template<class Vector>
void ModelLoader::read_f32(const std::string& name, const std::string& family, Vector& out) const {
    auto* tensor = get_tensor(name);
    if (!tensor) throw std::runtime_error("missing tensor: " + name);
    out.resize(ggml_nelements(tensor));
    if (tensor->type == GGML_TYPE_F32) {
        ggml_backend_tensor_get(tensor, out.data(), 0, out.size() * sizeof(float));
    } else {
        const auto* traits = ggml_get_type_traits(tensor->type);
        if (!traits->to_float) throw std::runtime_error("unsupported tensor type: " + name);
        std::vector<uint8_t> raw(ggml_nbytes(tensor));
        ggml_backend_tensor_get(tensor, raw.data(), 0, raw.size());
        traits->to_float(raw.data(), out.data(), static_cast<int64_t>(out.size()));
    }
    const std::string flat = family + ".flat." + name, pad = family + ".pad." + name;
    if (has_key(flat)) {
        const int64_t count = get_i32(flat);
        if (count < 1 || count > static_cast<int64_t>(out.size()))
            throw std::runtime_error("invalid flat size: " + name);
        out.resize(count);
    }
    if (has_key(pad)) {
        const int64_t width = get_i32(pad), stride = tensor->ne[0];
        if (width < 1 || width > stride) throw std::runtime_error("invalid padding: " + name);
        const int64_t rows = static_cast<int64_t>(out.size()) / stride;
        for (int64_t r = 0; r < rows; ++r)
            std::copy_n(out.begin() + r * stride, width, out.begin() + r * width);
        out.resize(rows * width);
    }
}

} // namespace inflect
