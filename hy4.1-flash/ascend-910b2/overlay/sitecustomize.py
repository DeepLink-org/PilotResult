"""Ascend 910B2 (A2) compatibility for HY4-Flash IndexPool E4M3 encoding.

The vendor vLLM-Ascend 0.35 HY4-Flash path encodes IndexPool keys with
``vllm.models.hy_v4_flash.amd.indexpool_ops.fwht_quantize``, whose
``.to(torch.float8_e4m3fn)`` copy is implemented for A5/950 but fails on
Ascend 910B2 with ``aclnnInplaceCopy`` error 561103. Decode already uses the
Ascend Triton fused kernel; the eager/prefill fallback needs the same
mathematics without an NPU float8 tensor cast.

This overlay replaces only the FP8 encode helpers with an FP32
Sylvester-Hadamard transform and an explicit round-to-nearest-even E4M3 grid
rounding (exactly the float8_e4m3fn finite-value mapping: max 448, min
subnormal step 2^-9, three mantissa bits). All operations stay on the target
NPU tensor; no host computation or fallback is introduced.
"""

import torch


def _e4m3_round_float32(x):
    fp8_max = 448.0
    y = x.clamp(-fp8_max, fp8_max)
    a = y.abs()
    min_subnormal = 2.0 ** -9
    # Normal E4M3 rows have step 2^(floor(log2(a)) - 3); subnormals use 2^-9.
    e = torch.floor(torch.log2(a.clamp_min(min_subnormal)))
    step = torch.where(
        a < 2.0 ** -6,
        torch.full_like(a, min_subnormal),
        torch.exp2(e - 3.0),
    )
    rounded = torch.round(a / step) * step
    rounded = torch.minimum(rounded, torch.full_like(rounded, fp8_max))
    return torch.where(y < 0, -rounded, rounded)


def _indexpool_fp8(vectors):
    if not vectors.numel():
        return vectors.float()
    original_shape = vectors.shape
    x = vectors.reshape(-1, 128).float()
    stride = 1
    while stride < 128:
        pairs = x.reshape(-1, 2, stride)
        left = pairs[:, 0]
        right = pairs[:, 1]
        x = torch.stack((left + right, left - right), dim=1).reshape(x.shape)
        stride *= 2
    x = x * (128 ** -0.5)
    fp8_max = 448.0
    amax = x.abs().amax(-1).clamp_min(1e-4)
    scale = torch.exp2(torch.ceil(torch.log2(amax / fp8_max)))
    quantized = _e4m3_round_float32(x / scale[:, None])
    return (quantized * scale[:, None]).reshape(original_shape)


def _install():
    try:
        from vllm_ascend.ops.triton.hy_v4_flash import encode_indexpool_fp8 as mod
    except Exception:
        return
    mod.indexpool_fp8 = _indexpool_fp8
    mod.encode_prefill_pool_fp8 = _indexpool_fp8
    mod.encode_indexpool_fp8_fused = lambda vectors: _indexpool_fp8(vectors).float()
    try:
        from vllm_ascend.ops.triton.hy_v4_flash import attention_ops as ops
    except Exception:
        return
    ops.encode_indexpool_fp8 = _indexpool_fp8


def _install_dfly_skip():
    """Skip the checkpoint's DFly logit-correction auxiliary weights when DFly is off.

    Upstream 0.35 skips ``model.dfly_layers.*`` auxiliary weights for a full
    checkpoint served without speculative decoding, but its allowlist omits the
    ``logit_correction.`` submodule present in the Hy4.1-Flash checkpoint.
    Only that declared auxiliary prefix is filtered when the config declares
    DFly layers; all other unknown weights still reach the original audit.
    """
    try:
        from vllm.models.hy_v4_flash.common.model import HYV4FlashForCausalLMMixin
    except Exception:
        return
    if getattr(HYV4FlashForCausalLMMixin, "_hy41_dfly_skip", False):
        return
    original = HYV4FlashForCausalLMMixin._target_weights

    def _target_weights(self, weights):
        declared = getattr(self.config, "dfly_num_hidden_layers", 0) > 0

        def _filtered():
            for name, value in weights:
                if (
                    declared
                    and isinstance(name, str)
                    and name.startswith("model.dfly_layers.logit_correction.")
                ):
                    continue
                yield name, value

        yield from original(self, _filtered())

    HYV4FlashForCausalLMMixin._target_weights = _target_weights
    HYV4FlashForCausalLMMixin._hy41_dfly_skip = True


_install()
_install_dfly_skip()
