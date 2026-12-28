# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

import logging
from functools import wraps
from importlib import import_module

_LIBRARY = None


def install():
    global _LIBRARY
    import torch

    if torch.version.hip is None or _LIBRARY is not None:
        return
    # The upstream implementations are custom ops. Importing this module first
    # creates their schemas before we attach the HCU CUDA dispatch entries.
    import_module("sglang.kernels.ops.diffusion.norm.scale_residual_norm_cutedsl")
    from sgl_kernel.norm_scale_shift_triton import fused_norm_scale_shift

    from sgl_kernel.residual_norm_scale_shift_triton import fused_scale_residual_norm_scale_shift

    library = torch.library.Library("sglang", "IMPL", "CUDA")
    library.impl("fused_norm_scale_shift", fused_norm_scale_shift)
    library.impl("fused_scale_residual_norm_scale_shift", fused_scale_residual_norm_scale_shift)
    _LIBRARY = library
    _install_layernorm_modulate(library)
    logging.getLogger("hcu.adapter").info(
        "HCU adapter: diffusion norm-scale-shift CUDA dispatch registered"
    )


def _install_layernorm_modulate(library):
    from sgl_kernel.norm_scale_shift_triton import fused_layernorm_modulate

    upstream = "sglang.kernels.kda_kernels.layernorm_modulate_triton"
    try:
        module = import_module(upstream)
    except ModuleNotFoundError as exc:
        if exc.name and (exc.name == upstream or upstream.startswith(exc.name + ".")):
            return
        raise

    op_name = "triton_fused_layernorm_modulate"
    library.impl(op_name, fused_layernorm_modulate, allow_override=True)
    original = getattr(module, "fused_layernorm_modulate_raw", None)
    if original is None:
        return

    from sglang.srt.plugins.hook_registry import _propagate_patch

    @wraps(original)
    def direct(x, scale, shift, eps):
        if x.is_cuda:
            return fused_layernorm_modulate(x, scale, shift, eps)
        return original(x, scale, shift, eps)

    module.fused_layernorm_modulate_raw = direct
    _propagate_patch(original, direct, module)
