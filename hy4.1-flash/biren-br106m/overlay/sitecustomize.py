"""Hy4.1-Flash compatibility overlay entry for the Biren installed stack."""

import os
import sys
import typing

if not hasattr(typing, "Unpack"):
    import typing_extensions as _te

    typing.Unpack = _te.Unpack

if not os.environ.get("USE_HUB_KERNELS"):
    os.environ["USE_HUB_KERNELS"] = "NO"
os.environ.setdefault("VLLM_NO_USAGE_STATS", "1")

try:
    import hy41_vllm

    hy41_vllm.install()
except Exception as _exc:  # keep framework diagnostics visible
    print(f"[hy41-overlay] install failed: {type(_exc).__name__}: {_exc}", file=sys.stderr)
