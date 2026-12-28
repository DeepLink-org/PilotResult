"""Hy4.1-Flash vLLM overlay entry for the MetaX vendor vllm-metax image."""

import os
import sys

os.environ.setdefault("USE_HUB_KERNELS", "NO")
os.environ.setdefault("VLLM_MLA_DISABLE", "1")
os.environ.setdefault("VLLM_WORKER_MULTIPROC_METHOD", "spawn")

import hy41_register

if not getattr(hy41_register, "_installed", False):
    finder = hy41_register.RegistrationFinder()
    sys.meta_path.insert(0, finder)
    for name, hook in finder.hooks.items():
        if name in sys.modules:
            hook(sys.modules[name])
    hy41_register._installed = True
