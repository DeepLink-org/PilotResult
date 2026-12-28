"""Device-only operator patches for HYV4 Flash on Cambricon MLU."""
from __future__ import annotations

import torch
import torch.nn.functional as F


def remainder_int64(x: torch.Tensor, m: torch.Tensor) -> torch.Tensor:
    """Exact floor remainder for int64 x and positive m < 2**24 on MLU."""
    mm = m.to(torch.int32)
    neg = (x < 0).to(torch.int32)
    r = ((x >> 63) & 1).to(torch.int32)
    for shift in range(56, -1, -7):
        limb = ((x >> shift) & 0x7F).to(torch.int32)
        r = torch.remainder(r * 128 + limb, mm)
    power = torch.remainder(torch.ones_like(mm), mm)
    for _ in range(16):
        power = torch.remainder(power * 16, mm)
    r = torch.remainder(r - neg * power + mm, mm)
    return r.to(torch.int64)


def searchsorted_right(boundaries: torch.Tensor, values: torch.Tensor) -> torch.Tensor:
    b = boundaries.to(torch.int64)
    v = values.to(torch.int64)
    if b.ndim == 1:
        counts = (b.unsqueeze(0) <= v.unsqueeze(-1)).to(torch.int32).sum(dim=-1)
        return counts.to(torch.int64)
    counts = (b.unsqueeze(-2) <= v.unsqueeze(-1)).to(torch.int32).sum(dim=-1)
    return counts.to(torch.int64)


def _select_compression_indices(scores, attention_mask, budget, group_size, **kwargs):
    import transformers.models.hy_v4_flash.modeling_hy_v4_flash as m
    attention_mask = torch.atleast_2d(attention_mask)
    counts = attention_mask[:, -(scores.shape[-2] + 1) :, None]
    increments = counts.diff(dim=1)
    query_counts = counts[:, 1:].masked_fill(increments == 0, 0)
    sequence_starts = torch.where(increments > 1, query_counts - 1, 0).cummax(dim=1)[0]
    first_group = sequence_starts // group_size
    own_group = (query_counts - 1).clamp_min(0) // group_size
    candidates = torch.arange(scores.shape[-1], device=scores.device)
    invalid = (candidates < first_group) | (candidates >= own_group)
    scores = scores.masked_fill(invalid, float("-inf"))
    prior_budget = budget - group_size
    groups = m.select_topk_indices(scores, prior_budget // group_size)
    offsets = torch.arange(group_size, device=scores.device)
    prior_tokens = (groups[..., None] * group_size + offsets).flatten(-2).clamp_min(-1)
    if prior_tokens.shape[-1] < prior_budget:
        prior_tokens = F.pad(prior_tokens, (0, prior_budget - prior_tokens.shape[-1]), value=-1)
    own_tokens = own_group * group_size + offsets
    own_tokens = own_tokens.masked_fill((query_counts == 0) | (own_tokens >= query_counts), -1)
    indices = torch.cat((prior_tokens, own_tokens), dim=-1)
    return (
        searchsorted_right(attention_mask, indices.flatten(1)).reshape_as(indices)
        - 1
        + attention_mask[0, 0]
    )


def _hash_ngrams(self, ple_input_ids: torch.Tensor) -> torch.Tensor:
    table_size = self.lookup_table.shape[0]
    compressed = self.lookup_table[ple_input_ids.clamp_max(table_size - 1)]
    compressed = torch.where(ple_input_ids < table_size, compressed, self.lookup_table[self.pad_id])
    mixed = compressed.long() * self.hash_multipliers
    hash_ids = []
    for order in range(2, self.ngram_size + 1):
        mix = mixed[..., 0]
        for offset in range(1, order):
            mix = torch.bitwise_xor(mix, mixed[..., offset])
        order_start = (order - 2) * self.heads_per_ngram
        moduli = self.head_vocab_sizes[order_start : order_start + self.heads_per_ngram]
        hash_ids.append(remainder_int64(mix.unsqueeze(-1), moduli))
    return torch.cat(hash_ids, dim=-1)


def _experts_forward(self, hidden_states, top_k_index, top_k_weights):
    """Device-only dense batched expert evaluation (no host readback/control flow)."""
    x = hidden_states
    tokens = x.shape[0]
    experts = self.num_experts
    xb = x.unsqueeze(0).expand(experts, tokens, -1).contiguous()
    gate_up = torch.bmm(xb, self.gate_up_proj.transpose(1, 2))
    gate, up = gate_up.chunk(2, dim=-1)
    gate = gate.clamp(max=self.swiglu_limit)
    up = up.clamp(min=-self.swiglu_limit, max=self.swiglu_limit)
    act = torch.nn.functional.silu(gate) * up
    out = torch.bmm(act, self.down_proj.transpose(1, 2))
    weights = torch.zeros(
        (experts, tokens), dtype=top_k_weights.dtype, device=hidden_states.device
    )
    weights.scatter_(0, top_k_index.transpose(0, 1), top_k_weights.transpose(0, 1))
    return (out.to(torch.float32) * weights.unsqueeze(-1)).sum(dim=0).to(hidden_states.dtype)


def apply():
    try:
        import transformers.models.hy_v4_flash.modeling_hy_v4_flash as m
    except Exception as e:  # noqa: BLE001
        print(f"[hy4-patches] modeling import failed: {type(e).__name__}: {e}", flush=True)
        return []
    patched = []
    m.select_compression_indices = _select_compression_indices
    patched.append("select_compression_indices")
    m.HYV4FlashEngramLayer.hash_ngrams = _hash_ngrams
    patched.append("hash_ngrams")
    m._fp8_round_trip = _fp8_round_trip
    patched.append("_fp8_round_trip")
    m.HYV4FlashExperts.forward = _experts_forward
    patched.append("experts_forward")
    return patched


def e4m3fn_round(t: torch.Tensor) -> torch.Tensor:
    """Exact float8_e4m3fn round-trip cast on device for bf16 tensor clamped to [-448, 448]."""
    dtype = t.dtype
    f = t.to(torch.float32)
    sign = f.view(torch.int32) < 0
    a = f.abs()
    bits = a.view(torch.int32)
    exp_raw = (bits >> 23) & 0xFF
    mant = bits & 0x7FFFFF
    kept = mant >> 20
    rem = mant & 0xFFFFF
    half = 1 << 19
    inc = (rem > half) | ((rem == half) & ((kept & 1) == 1))
    kept2 = kept + inc.to(torch.int32)
    carry = kept2 >= 8
    kept3 = torch.where(carry, torch.zeros_like(kept2), kept2)
    exp2 = exp_raw + carry.to(torch.int32)
    normal_bits = (exp2 << 23) | (kept3 << 20)
    normal_val = normal_bits.view(torch.float32)
    scaled = a * 512.0
    r = torch.floor(scaled)
    frac = scaled - r
    odd = torch.remainder(r, 2.0) != 0
    q = r + ((frac > 0.5) | ((frac == 0.5) & odd)).to(torch.float32)
    q = q.clamp(0.0, 8.0)
    sub_val = q * (2.0 ** -9)
    val = torch.where(exp_raw < 121, sub_val, normal_val)
    out = torch.where(sign, -val, val)
    return out.to(dtype)


def _fp8_round_trip(x: torch.Tensor) -> torch.Tensor:
    info_max = 448.0
    scale = x.detach().abs().amax(dim=-1, keepdim=True).clamp(min=1e-12) / info_max
    quantized = e4m3fn_round((x / scale).clamp(-info_max, info_max)).to(x.dtype) * scale
    return x + (quantized - x).detach()
