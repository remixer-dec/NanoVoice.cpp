#pragma once

#include "../ggml/include/ggml-cpu.h"

namespace inflect {

// Reuse workers across all graphs/windows in an utterance. In particular, a
// staged decoder must not create and join a new set of workers for each tile.
class InferenceThreadpoolScope {
public:
    InferenceThreadpoolScope(ggml_backend_t backend, int threads) : backend_(backend) {
        if (!backend_ || !ggml_backend_is_cpu(backend_)) return;
        auto params = ggml_threadpool_params_default(threads);
        params.poll = 0;
        params.paused = true;
        pool_ = ggml_threadpool_new(&params);
        if (pool_) ggml_backend_cpu_set_threadpool(backend_, pool_);
    }
    ~InferenceThreadpoolScope() {
        if (!pool_) return;
        ggml_backend_cpu_set_threadpool(backend_, nullptr);
        ggml_threadpool_free(pool_);
    }
    InferenceThreadpoolScope(const InferenceThreadpoolScope&) = delete;
    InferenceThreadpoolScope& operator=(const InferenceThreadpoolScope&) = delete;
private:
    ggml_backend_t backend_;
    ggml_threadpool_t pool_ = nullptr;
};

} // namespace inflect
