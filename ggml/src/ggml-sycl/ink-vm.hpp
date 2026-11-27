#pragma once

#include "common.hpp"

// [a770] Decode "megakernel": the small ops between the heavy kernels (quantized mat-muls, MUL_MAT_ID, flash
// attention) of a decode graph run as one persistent kernel per stretch: a single work-group that steps through a
// list of op instructions, with a work-group barrier only where an instruction depends on (or overwrites) what
// another thread did since the last one. On DG2 a dependent tiny kernel costs 3-5 us even in a SYCL graph; an
// instruction here a memory round trip (~0.2-0.5 us). GGML_SYCL_VM=1 enables it (decode-sized MoE graphs only).
// See ink-vm.cpp.

// call once at the start of a graph compute: plans the stretches and uploads their instructions
void ggml_sycl_vm_prepare(ggml_backend_sycl_context & ctx, const ggml_cgraph * g);

// at compute node i: -1 the node is not the VM's; 0 it belongs to a stretch already run; 1 its stretch ran now
// compute: the regular kernel of a node (GGML_SYCL_VM_CHECK compares against it)
int ggml_sycl_vm_node(ggml_backend_sycl_context & ctx, const ggml_cgraph * g, int i,
                      bool (*compute)(ggml_backend_sycl_context &, ggml_tensor *));

// whether the graph being computed has VM stretches
bool ggml_sycl_vm_active();

// -1 node i is not the VM's, 1 it starts a stretch, 0 it is inside one
int ggml_sycl_vm_first(const ggml_cgraph * g, int i);

// GGML_SYCL_VM_PROF=1: call after every graph compute (reads the per-instruction clocks of the last one)
void ggml_sycl_vm_prof_collect(ggml_backend_sycl_context & ctx);
