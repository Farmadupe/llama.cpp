#pragma once

#include "mtmd.h"

#include <cstdint>

// Benchmark scaffolding Measures image preprocessing and
// resize timing, and selects the resize implementation via the
// LLAMACPP_RESIZE_ALGO_OVERRIDE

// Arm a new measurement
MTMD_API void set_preprocessing_start_time();

// Get a copy of resize_algo override
MTMD_API int resize_override_algo();

// Accumulate the time spent in a single resize call.
MTMD_API void add_image_resize_time(int64_t ns);

// Record the source and destination image dimensions. The first call writes
// them; later calls assert the supplied values match (verifying the benchmark
// resizes every image the same way).
MTMD_API void record_resize_image_dims(int src_x, int src_y, int dst_x, int dst_y);

// Print stats and exit().
MTMD_API void print_preprocessing_time_stats();
