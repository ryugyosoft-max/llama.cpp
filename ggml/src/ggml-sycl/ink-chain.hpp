#pragma once

#include "common.hpp"

// [a770] Inkling 2 decode chain kernels: the small ops of a whole gap between heavy kernels as one multi-work-group
// ESIMD kernel, run at the last node of the gap. See ink-chain.cpp.

// call once at the start of a graph compute (decode-sized MoE graphs only; not next to the megakernel)
void ggml_sycl_chain_prepare(ggml_backend_sycl_context & ctx, const ggml_cgraph * g, bool vm_active);

// call when the graph compute is over (the data pointers the plan changed go back)
void ggml_sycl_chain_finish();

// node i: 0 not a chain's, 1 a chain node that is skipped, 2 the chain runs here (ggml_sycl_chain_run)
int ggml_sycl_chain_role(const ggml_cgraph * g, int i);

// the timeline label of the chain that runs at node i
const char * ggml_sycl_chain_label(int i);

// compute: the regular kernel of a node (GGML_SYCL_CHAIN_CHECK compares against it)
void ggml_sycl_chain_run(ggml_backend_sycl_context & ctx, const ggml_cgraph * g, int i,
                         bool (*compute)(ggml_backend_sycl_context &, ggml_tensor *));
