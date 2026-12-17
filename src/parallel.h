#pragma once
#include <condition_variable>
#include <exception>
#include <functional>
#include <memory>
#include <mutex>
#include <system_error>
#include <thread>

namespace inflect {
namespace parallel_detail {
// One helper thread that runs the upper half of each parallel_for range.
struct Helper {
    std::mutex mutex;
    std::condition_variable wake, done;
    const std::function<void(int, int)>* job = nullptr;
    int begin = 0, end = 0;
    bool stop = false;
    std::exception_ptr error;
    std::thread thread; // last: starts after the members above exist
    Helper() : thread([this] { run(); }) {}
    void run();
};
inline Helper*& helper() { static Helper* active = nullptr; return active; }
inline bool& inside() { thread_local bool flag = false; return flag; }
inline void Helper::run() {
    inside() = true;
    std::unique_lock<std::mutex> lock(mutex);
    for (;;) {
        wake.wait(lock, [&] { return job || stop; });
        if (stop) return;
        lock.unlock();
        try { (*job)(begin, end); } catch (...) { error = std::current_exception(); }
        lock.lock();
        job = nullptr;
        done.notify_one();
    }
}
} // namespace parallel_detail

// While alive, parallel_for splits its work with a helper thread. On the
// ESP32-S3 the caller's esp_pthread config pins that thread to the other core.
// Nested scopes share the outermost helper; without one, work runs inline.
class ParallelScope {
public:
    ParallelScope() {
        if (parallel_detail::helper()) return;
        try {
            owned_ = std::make_unique<parallel_detail::Helper>();
            parallel_detail::helper() = owned_.get();
        } catch (const std::system_error&) {} // no thread: stay single-core
    }
    ~ParallelScope() {
        if (!owned_) return;
        { std::lock_guard<std::mutex> lock(owned_->mutex); owned_->stop = true; }
        owned_->wake.notify_one();
        owned_->thread.join();
        parallel_detail::helper() = nullptr;
    }
    ParallelScope(const ParallelScope&) = delete;
    ParallelScope& operator=(const ParallelScope&) = delete;
private:
    std::unique_ptr<parallel_detail::Helper> owned_;
};

// fn(begin, end) over [0, count): the caller takes [0, count/2), the helper
// the rest. fn must write disjoint outputs, so results never depend on the
// split. Calls from inside fn run inline.
inline void parallel_for(int count, const std::function<void(int, int)>& fn) {
    auto* helper = parallel_detail::helper();
    if (!helper || count < 2 || parallel_detail::inside()) { fn(0, count); return; }
    const int split = count / 2;
    {
        std::lock_guard<std::mutex> lock(helper->mutex);
        helper->job = &fn; helper->begin = split; helper->end = count; helper->error = nullptr;
    }
    helper->wake.notify_one();
    std::exception_ptr error;
    parallel_detail::inside() = true;
    try { fn(0, split); } catch (...) { error = std::current_exception(); }
    parallel_detail::inside() = false;
    std::unique_lock<std::mutex> lock(helper->mutex);
    helper->done.wait(lock, [&] { return !helper->job; });
    if (!error) error = helper->error;
    if (error) std::rethrow_exception(error);
}
} // namespace inflect
