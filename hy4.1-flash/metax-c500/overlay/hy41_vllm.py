"""HY4.1-Flash model sharding helpers for the vLLM Transformers backend."""

import torch
import torch.nn as nn
import torch.nn.functional as F


def tp_size_rank():
    from vllm.distributed import (
        get_tensor_model_parallel_rank,
        get_tensor_model_parallel_world_size,
    )

    return get_tensor_model_parallel_world_size(), get_tensor_model_parallel_rank()


def all_reduce(x):
    from vllm.distributed import tensor_model_parallel_all_reduce

    return tensor_model_parallel_all_reduce(x)


class ShardedEngramEmbedding(nn.Module):
    """Row-sharded frozen Engram lookup table across TP ranks."""

    def __init__(self, total_rows, dim, dtype, device):
        super().__init__()
        tp_size, tp_rank = tp_size_rank()
        self.tp_size = tp_size
        self.tp_rank = tp_rank
        self.total_rows = int(total_rows)
        self.rows_per_rank = (self.total_rows + tp_size - 1) // tp_size
        self.start_row = tp_rank * self.rows_per_rank
        self.end_row = min(self.total_rows, self.start_row + self.rows_per_rank)
        self.weight = nn.Parameter(
            torch.zeros(self.rows_per_rank, dim, dtype=dtype, device=device)
        )
        self.weight.weight_loader = self._weight_loader

    def _weight_loader(self, param, loaded_weight):
        if loaded_weight.shape[1:] != param.shape[1:]:
            raise ValueError(
                f"Engram table shape mismatch: {loaded_weight.shape} vs {param.shape}"
            )
        chunk = loaded_weight[self.start_row : self.end_row]
        rows = min(chunk.shape[0], self.rows_per_rank)
        if rows:
            param.data[:rows].copy_(chunk[:rows], non_blocking=False)
        if rows < self.rows_per_rank:
            param.data[rows:].zero_()

    def forward(self, indices):
        valid = (indices >= self.start_row) & (indices < self.end_row)
        local = (indices - self.start_row).clamp(0, self.rows_per_rank - 1)
        out = F.embedding(local, self.weight)
        out = out * valid.unsqueeze(-1).to(out.dtype)
        if self.tp_size > 1:
            out = all_reduce(out)
        return out


class ShardedLatentExperts(nn.Module):
    """Expert-id sharded LatentMoE routed experts with device-only dense eval."""

    def __init__(self, config, dtype, device):
        super().__init__()
        tp_size, tp_rank = tp_size_rank()
        num_experts = int(config.n_routed_experts)
        if num_experts % tp_size != 0:
            raise ValueError(
                f"n_routed_experts={num_experts} not divisible by TP={tp_size}"
            )
        self.tp_size = tp_size
        self.tp_rank = tp_rank
        self.num_experts = num_experts
        self.local_num_experts = num_experts // tp_size
        self.start_expert = tp_rank * self.local_num_experts
        self.end_expert = self.start_expert + self.local_num_experts
        hidden = int(
            getattr(config, "moe_hidden_size", None)
            or getattr(config, "routed_expert_hidden_size", None)
            or config.hidden_size
        )
        inter = int(config.moe_intermediate_size)
        self.hidden_size = hidden
        self.swiglu_limit = float(getattr(config, "swiglu_limit", 0.0) or 0.0)
        self.top_k = int(config.num_experts_per_tok)
        self.gate_up_proj = nn.Parameter(
            torch.zeros(
                self.local_num_experts, 2 * inter, hidden, dtype=dtype, device=device
            )
        )
        self.gate_up_proj.weight_loader = self._slice_loader
        self.down_proj = nn.Parameter(
            torch.zeros(
                self.local_num_experts, hidden, inter, dtype=dtype, device=device
            )
        )
        self.down_proj.weight_loader = self._slice_loader

    def _slice_loader(self, param, loaded_weight):
        if loaded_weight.shape[0] != self.num_experts:
            raise ValueError(
                f"Expected {self.num_experts} experts, got {loaded_weight.shape}"
            )
        if loaded_weight.shape[1:] != param.shape[1:]:
            raise ValueError(
                f"Expert tensor shape mismatch: {loaded_weight.shape} vs {param.shape}"
            )
        param.data.copy_(
            loaded_weight[self.start_expert : self.end_expert], non_blocking=False
        )

    def forward(self, hidden_states, top_k_index, top_k_weights):
        if hidden_states.shape[-1] != self.hidden_size:
            raise ValueError(
                f"Latent expert input width {hidden_states.shape[-1]} != {self.hidden_size}"
            )
        shape = hidden_states.shape
        x = hidden_states.reshape(-1, self.hidden_size)
        tokens = x.shape[0]
        if self.local_num_experts == 0:
            out = torch.zeros_like(x)
        else:
            xb = x.unsqueeze(0).expand(self.local_num_experts, tokens, -1).contiguous()
            gate_up = torch.bmm(xb, self.gate_up_proj.transpose(1, 2))
            gate, up = gate_up.chunk(2, dim=-1)
            if self.swiglu_limit > 0:
                gate = gate.clamp(max=self.swiglu_limit)
                up = up.clamp(min=-self.swiglu_limit, max=self.swiglu_limit)
            act = F.silu(gate) * up
            y = torch.bmm(act, self.down_proj.transpose(1, 2))
            rel = top_k_index.to(torch.long) - self.start_expert
            valid = (rel >= 0) & (rel < self.local_num_experts)
            local_idx = rel.clamp(0, self.local_num_experts - 1)
            token_idx = (
                torch.arange(tokens, device=x.device)
                .unsqueeze(1)
                .expand_as(local_idx)
            )
            gathered = y[local_idx, token_idx]
            weights = top_k_weights.to(torch.float32).unsqueeze(-1)
            weights = weights * valid.unsqueeze(-1).to(torch.float32)
            out = (gathered.to(torch.float32) * weights).sum(dim=1)
            out = out.to(hidden_states.dtype)
        if self.tp_size > 1:
            out = all_reduce(out)
        return out.view(shape)


def prepare_model(model, dtype, device):
    """Install TP-sharded Engram/expert modules and dense short-context mode."""
    for module in model.modules():
        name = type(module).__name__
        if name == "RMSNorm" and getattr(module, "eps", None) is None:
            # torch F.rms_norm defaults eps=None to float32 epsilon (cast to
            # fp32 internally); vLLM's RMSNorm fuser otherwise falls back to
            # the model dtype epsilon.
            module.eps = 1.1920928955078125e-07
        elif name == "HYV4FlashEngramEmbedding":
            old = getattr(module, "embedding", None)
            if old is not None and not isinstance(old, ShardedEngramEmbedding):
                total_rows, dim = old.weight.shape
                module.embedding = ShardedEngramEmbedding(total_rows, dim, dtype, device)
        elif name == "HYV4FlashMoE":
            old = getattr(module, "experts", None)
            if old is not None and not isinstance(old, ShardedLatentExperts):
                module.experts = ShardedLatentExperts(module.config, dtype, device)
    return model


def convert_tp_plan(text_config, prefix=""):
    base = getattr(text_config, "base_model_tp_plan", None) or {}
    supported = {
        "colwise",
        "rowwise",
        "replicate",
        "colwise_gather_output",
        "rowwise_split_input",
    }
    plan = {}
    for pattern, style in base.items():
        plan[prefix + pattern] = style if style in supported else "replicate"
    return plan


def engram_inputs_kwargs(base, input_ids, positions):
    """Build PLE n-gram inputs from persistent per-position token history on device."""
    config = base.text_config
    if input_ids is None:
        return {}
    positions = positions.to(torch.long)
    if positions.ndim == 3:
        text_pos = positions[0, 0]
    elif positions.ndim == 2:
        text_pos = positions[0] if positions.shape[0] == 1 else positions[0]
    else:
        text_pos = positions
    ids = input_ids.reshape(-1).to(torch.long)
    if text_pos.numel() != ids.numel():
        text_pos = torch.arange(ids.numel(), device=ids.device, dtype=torch.long)
    ngram = int(config.ngram_size)
    pad_id = int(config.ple_pad_id)
    device = ids.device
    max_len = int(getattr(base.model_config, "max_model_len", 4096)) + ngram + 8
    history = getattr(base, "_hy41_history", None)
    if history is None or history.device != device or history.numel() < max_len:
        history = torch.full((max_len,), pad_id, dtype=torch.long, device=device)
        base._hy41_history = history
    history.scatter_(0, text_pos, ids)
    offsets = torch.arange(ngram, device=device, dtype=torch.long)
    src = text_pos.unsqueeze(1) - offsets.unsqueeze(0)
    valid = src >= 0
    gathered = history[src.clamp_min(0)]
    rows = torch.where(valid, gathered, torch.full_like(gathered, pad_id))
    ple_input_ids = rows.unsqueeze(0)
    ple_mask = (ids != pad_id).unsqueeze(0)
    return {"ple_input_ids": ple_input_ids, "ple_mask": ple_mask}
