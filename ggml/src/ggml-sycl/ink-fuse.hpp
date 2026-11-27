#pragma once

#include "common.hpp"

// [a770] Inkling 2 graph fusions, see ink-fuse.cpp. Returns the index of the last node consumed, or -1.
int ggml_sycl_ink_fuse(ggml_backend_sycl_context & ctx, ggml_cgraph * g, int i,
                       bool (*compute)(ggml_backend_sycl_context &, ggml_tensor *));

// the last node of the fused chain starting at node i that stays a kernel of its own next to the decode megakernel
// (the whole loop control: megabytes of weights), or -1
int ggml_sycl_ink_fuse_span(const ggml_cgraph * g, int i);

// [a770] Loop controls of a decode step as a group (ink-chain.cpp): the controls of the Q, K and V inputs of a looped
// layer do not depend on each other, and three small kernels in a row each pay their launch. One kernel for all
// rank products, one for all results, one for the norms that follow.
struct ggml_sycl_ink_control {
    const float * cur = nullptr, * msg = nullptr;                // [E]
    const float * wd = nullptr, * wf = nullptr, * wg = nullptr;  // [2 E, R], [R, E], [R, E]
    float *       g   = nullptr;                                 // [R] scratch
    float *       out = nullptr;                                 // [E] cur - tanh(wf g) cur + tanh(wg g) msg
    const float * nw  = nullptr;                                 // norm weight [E], or null: no norm
    float *       dst = nullptr;                                 // [E] out / sqrt(mean(out^2) + neps) * nw
    float         eps = 0.0f, neps = 0.0f;
};
// node i starts a loop control of one token: its 11 compute nodes in idx, tensors t = { cur, msg, Wd, Wf, Wg, the rms
// norm of the gate, the result }
bool ggml_sycl_ink_control_match(const ggml_cgraph * g, int i, int * idx, const ggml_tensor ** t);
void ggml_sycl_ink_control_multi(sycl::queue & q, const ggml_sycl_ink_control * c, int n, int E, int R);
