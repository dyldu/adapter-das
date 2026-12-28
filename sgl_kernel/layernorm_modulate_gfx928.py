# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""gfx928 reciprocal for SGLang's fused LayerNorm+modulate kernel.

DTK's gfx928 LLVM backend rejects the ``=f,f`` inline-asm constraint used by
the upstream ``_rcp4`` helper.  The kernel only needs the same reciprocal
refinement, which Triton expresses directly with ordinary arithmetic here.
"""

import triton
import triton.language as tl


@triton.jit
def rcp4_gfx928(x):
    return 1.0 / x
