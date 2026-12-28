"""Installed-stack overlay for HYV4 Flash on Cambricon MLU.

Activated only when a real MLU device is available so CPU reference containers
stay on the stock transformers path.
"""
from __future__ import annotations


def _apply():
    try:
        import torch
        import torch_mlu  # noqa: F401 - registers the MLU device backend.
    except Exception:
        return
    try:
        if not torch.mlu.is_available():
            return
    except Exception:
        return
    for target, attr in (
        (getattr(torch.backends, "mlu", None), "matmul"),
        (getattr(torch.backends, "cnnl", None), None),
    ):
        try:
            if attr is None:
                target.allow_tf32 = False
            else:
                getattr(target, attr).allow_tf32 = False
        except Exception:
            pass
    try:
        import hy4_mlu_patches
        patched = hy4_mlu_patches.apply()
        print(f"[hy4-overlay] MLU patches applied: {patched}", flush=True)
    except Exception as error:
        print(f"[hy4-overlay] patch apply failed: {type(error).__name__}: {error}", flush=True)


_apply()
