#pragma once

#include "common.hpp"

// [a770] Decode "megakernel": the small ops between the heavy kernels (quantized mat-muls, MUL_MAT_ID, flash
// attention) of a decode graph run as one persistent kernel per stretch. Its work-groups step through a list of
// op instructions together, with a grid barrier only where an op depends on (or overwrites) an earlier one of the
// same stretch. On DG2 a dependent tiny kernel costs ~1.6-4 us even in a SYCL graph; a barrier step ~0.8 us.
// GGML_SYCL_VM=1 enables it (decode-sized graphs only). See ink-vm.cpp.

// call once at the start of a graph compute: plans the stretches and uploads their instructions
void ggml_sycl_vm_prepare(ggml_backend_sycl_context & ctx, const ggml_cgraph * g);

// at compute node i: -1 the node is not the VM's; 0 it belongs to a stretch already run; 1 its stretch ran now
int ggml_sycl_vm_node(ggml_backend_sycl_context & ctx, const ggml_cgraph * g, int i);
