#include "resize-algo-benchmark.hpp"
#include "clip-model.h" // resize_algo enum
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>

// All benchmark state lives in g_state in this single TU so the scaffolding can
// be removed in one git rm. With BUILD_SHARED_LIBS=OFF these symbols link
// directly into the server. If ever built shared, export a single accessor
// returning &g_state instead of exporting each function.

namespace {
    struct benchmark_state {
        std::atomic<int64_t> resize_ns{0};      // accumulated resize time
        std::atomic<int64_t> start_ns{0};       // preprocessing start, steady_clock
        std::atomic<int>     override_algo{-1}; // -1 = no override
        std::atomic<int>     src_x{0};          // source image width
        std::atomic<int>     src_y{0};          // source image height
        std::atomic<int>     dst_x{0};          // resized image width
        std::atomic<int>     dst_y{0};          // resized image height
    };

    benchmark_state g_state;

    int64_t now_ns() {
        return std::chrono::duration_cast<std::chrono::nanoseconds>(
            std::chrono::steady_clock::now().time_since_epoch()).count();
    }

    int parse_override(const char * s) {
        if (std::strcmp(s, "RESIZE_ALGO_BILINEAR")       == 0) return RESIZE_ALGO_BILINEAR;
        if (std::strcmp(s, "RESIZE_ALGO_BICUBIC")        == 0) return RESIZE_ALGO_BICUBIC;
        if (std::strcmp(s, "RESIZE_ALGO_BICUBIC_PILLOW") == 0) return RESIZE_ALGO_BICUBIC_PILLOW;
        if (std::strcmp(s, "RESIZE_ALGO_BILINEAR_SIMD")  == 0) return RESIZE_ALGO_BILINEAR_SIMD;
        if (std::strcmp(s, "RESIZE_ALGO_BICUBIC_SIMD")   == 0) return RESIZE_ALGO_BICUBIC_SIMD;
        GGML_ABORT("unrecognized LLAMACPP_RESIZE_ALGO_OVERRIDE value: %s", s);
    }

    const char * algo_name(int a) {
        switch (a) {
            case RESIZE_ALGO_BILINEAR:       return "RESIZE_ALGO_BILINEAR";
            case RESIZE_ALGO_BICUBIC:        return "RESIZE_ALGO_BICUBIC";
            case RESIZE_ALGO_BICUBIC_PILLOW: return "RESIZE_ALGO_BICUBIC_PILLOW";
            case RESIZE_ALGO_BILINEAR_SIMD:  return "RESIZE_ALGO_BILINEAR_SIMD";
            case RESIZE_ALGO_BICUBIC_SIMD:   return "RESIZE_ALGO_BICUBIC_SIMD";
            default: GGML_ABORT("resize algo not known: %d", a);
        }
    }
}

void set_preprocessing_start_time() {
    const char * s = getenv("LLAMACPP_RESIZE_ALGO_OVERRIDE");
    if (!s) {
        GGML_ABORT("LLAMACPP_RESIZE_ALGO_OVERRIDE is not set");
    }
    g_state.override_algo.store(parse_override(s));
    g_state.resize_ns.store(0);
    g_state.start_ns.store(now_ns());
}

int resize_override_algo() {
    return g_state.override_algo.load();
}

void add_image_resize_time(int64_t ns) {
    g_state.resize_ns.fetch_add(ns);
}

void record_resize_image_dims(int src_x, int src_y, int dst_x, int dst_y) {
    if (g_state.src_x.load() == 0) {
        // first resize: record the dimensions
        g_state.src_x.store(src_x);
        g_state.src_y.store(src_y);
        g_state.dst_x.store(dst_x);
        g_state.dst_y.store(dst_y);
    } else {
        // every image must be resized the same way for the benchmark to be valid
        GGML_ASSERT(g_state.src_x.load() == src_x);
        GGML_ASSERT(g_state.src_y.load() == src_y);
        GGML_ASSERT(g_state.dst_x.load() == dst_x);
        GGML_ASSERT(g_state.dst_y.load() == dst_y);
    }
}

void print_preprocessing_time_stats() {
    const int64_t start            = g_state.start_ns.load();
    const int64_t preprocessing_ns = start ? now_ns() - start : -1;
    const int64_t resize_ns        = g_state.resize_ns.load();
    printf("{\"preprocessing_time_ns\": %lld, \"image_resizing_time_ns\": %lld, \"algo\": \"%s\", "
           "\"src_x\": %d, \"src_y\": %d, \"dst_x\": %d, \"dst_y\": %d}\n",
           (long long) preprocessing_ns, (long long) resize_ns, algo_name(resize_override_algo()),
           g_state.src_x.load(), g_state.src_y.load(), g_state.dst_x.load(), g_state.dst_y.load());
    fflush(stdout);
    std::exit(0);
}
