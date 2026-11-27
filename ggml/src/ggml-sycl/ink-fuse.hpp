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

// [a770] expert scale + SITU left to the next expert mat-vec (the NVFP4 down projection computes it while it loads
// x): what the fused kernel would compute, or active = false. The mat-vec either takes it (sets active = false) or
// calls ggml_sycl_ink_situ_flush first, which runs the kernel into out.
struct ggml_sycl_ink_situ {
    bool                active = false;
    const ggml_tensor * out    = nullptr;  // the SITU result the mat-vec reads as src1 [ne0, ne1, ne2]
    const float *       gate = nullptr, * up = nullptr;  // [ne0] per (slot, token), strides s1 / s2 floats
    int64_t             s1 = 0, s2 = 0;
    const float *       scale = nullptr;  // [n_expert]
    const char *        ids   = nullptr;
    int64_t             in0 = 0, in1 = 0;
    float               ib = 0, b = 0, il = 0, l = 0;  // beta*tanh(g*ib)... : b * tanh(g * ib) * sigmoid(g) * l * tanh(u * il)
    int64_t             ne0 = 0, ne1 = 0, ne2 = 0;
    // mat-vec results moved off the gate_up output (restored by ggml_sycl_ink_situ_end at the end of the compute)
    std::vector<std::pair<ggml_tensor *, void *>> undo;
    size_t                                        n_moved = 0;
};
extern ggml_sycl_ink_situ g_ink_situ;
void ggml_sycl_ink_situ_flush(ggml_backend_sycl_context & ctx);
void ggml_sycl_ink_situ_end();

// node i (a REPEAT) starts the expert scale + expert sum of one MoE layer: its compute nodes in idx (n_idx of them),
// tensors t = { the down mat-vec result [C, n_used, T], the routing weights [1, n_used, T], scale, ids, the sum }
bool ggml_sycl_ink_scale_sum_match(const ggml_cgraph * g, int i, int * idx, int * n_idx, const ggml_tensor ** t);
