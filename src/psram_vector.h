#pragma once

#include <cstddef>
#include <cstdlib>
#include <new>
#include <vector>

#if defined(ESP_PLATFORM)
#include <esp_heap_caps.h>
#endif

namespace inflect {

// Vectors for tables that stay loaded. The device's malloc puts blocks under
// 4 KB in internal RAM, which the matrix kernels need for their tiles; these
// always go to PSRAM.
template <typename T> struct PsramAllocator {
    using value_type = T;
    PsramAllocator() = default;
    template <typename U> PsramAllocator(const PsramAllocator<U>&) {}
    T* allocate(size_t count) {
        const size_t bytes = count * sizeof(T);
#if defined(ESP_PLATFORM)
        void* memory = heap_caps_malloc(bytes, MALLOC_CAP_SPIRAM | MALLOC_CAP_8BIT);
#else
        void* memory = std::malloc(bytes);
#endif
        if (!memory) throw std::bad_alloc();
        return static_cast<T*>(memory);
    }
    void deallocate(T* memory, size_t) {
#if defined(ESP_PLATFORM)
        heap_caps_free(memory);
#else
        std::free(memory);
#endif
    }
};
template <typename T, typename U>
bool operator==(const PsramAllocator<T>&, const PsramAllocator<U>&) { return true; }
template <typename T, typename U>
bool operator!=(const PsramAllocator<T>&, const PsramAllocator<U>&) { return false; }

template <typename T> using PsramVector = std::vector<T, PsramAllocator<T>>;

} // namespace inflect
