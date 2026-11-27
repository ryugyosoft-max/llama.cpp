#pragma once

#include "common.hpp"

// [a770] Inkling 2 graph fusions, see ink-fuse.cpp. Returns the index of the last node consumed, or -1.
int ggml_sycl_ink_fuse(ggml_backend_sycl_context & ctx, ggml_cgraph * g, int i,
                       bool (*compute)(ggml_backend_sycl_context &, ggml_tensor *));

// the last node of the fused chain starting at node i that stays a kernel of its own next to the decode megakernel
// (the whole loop control: megabytes of weights), or -1
int ggml_sycl_ink_fuse_span(const ggml_cgraph * g, int i);
