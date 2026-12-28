"""HY4.1-Flash (Tencent Hunyuan) compatibility helpers for vLLM-Kunlun."""

import torch
import torch.nn as nn
import torch.nn.functional as F


def _tp_size_rank():
    from vllm.distributed import (
        get_tensor_model_parallel_rank,
        get_tensor_model_parallel_world_size,
    )

    return get_tensor_model_parallel_world_size(), get_tensor_model_parallel_rank()


class ShardedEngramEmbedding(nn.Module):
    """Row-sharded Engram lookup table (rows split across TP ranks)."""

    def __init__(self, total_rows, dim, dtype, device):
        super().__init__()
        tp_size, tp_rank = _tp_size_rank()
        self.tp_size = tp_size
        self.tp_rank = tp_rank
        self.total_rows = int(total_rows)
        self.rows_per_rank = (self.total_rows + tp_size - 1) // tp_size
        self.start_row = tp_rank * self.rows_per_rank
        self.end_row = min(self.total_rows, self.start_row + self.rows_per_rank)
        weight = nn.Parameter(
            torch.zeros(self.rows_per_rank, dim, dtype=dtype, device=device)
        )
        weight.weight_loader = self._weight_loader
        self.weight = weight

    def _weight_loader(self, param, loaded_weight):
        if loaded_weight.shape[1:] != param.shape[1:]:
            raise ValueError(
                f"Engram embedding shape mismatch: {loaded_weight.shape} vs {param.shape}"
            )
        chunk = loaded_weight[self.start_row : self.end_row].to(
            device=param.device, dtype=param.dtype
        )
        if chunk.shape[0] < self.rows_per_rank:
            pad = torch.zeros(
                self.rows_per_rank - chunk.shape[0],
                chunk.shape[1],
                dtype=param.dtype,
                device=param.device,
            )
            chunk = torch.cat((chunk, pad), dim=0)
        param.data.copy_(chunk)

    def forward(self, indices):
        valid = (indices >= self.start_row) & (indices < self.end_row)
        local = (indices - self.start_row).clamp(0, self.rows_per_rank - 1)
        out = F.embedding(local, self.weight)
        out = out * valid.unsqueeze(-1).to(out.dtype)
        if self.tp_size > 1:
            from vllm.distributed import tensor_model_parallel_all_reduce

            out = tensor_model_parallel_all_reduce(out)
        return out


class ShardedLatentExperts(nn.Module):
    """Expert-parallel (expert-id sharded) latent MoE expert container."""

    def __init__(self, config, dtype, device):
        super().__init__()
        tp_size, tp_rank = _tp_size_rank()
        num_experts = int(config.n_routed_experts)
        if num_experts % tp_size != 0:
            raise ValueError(
                f"n_routed_experts={num_experts} is not divisible by TP={tp_size}"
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

        gate_up = nn.Parameter(
            torch.zeros(
                self.local_num_experts,
                2 * inter,
                hidden,
                dtype=dtype,
                device=device,
            )
        )
        gate_up.weight_loader = self._gate_up_loader
        self.gate_up_proj = gate_up
        down = nn.Parameter(
            torch.zeros(
                self.local_num_experts,
                hidden,
                inter,
                dtype=dtype,
                device=device,
            )
        )
        down.weight_loader = self._down_loader
        self.down_proj = down

    def _slice_experts(self, param, loaded_weight):
        if loaded_weight.shape[0] != self.num_experts:
            raise ValueError(
                f"Expected {self.num_experts} experts, got {loaded_weight.shape}"
            )
        if loaded_weight.shape[1:] != param.shape[1:]:
            raise ValueError(
                f"Expert tensor shape mismatch: {loaded_weight.shape} vs {param.shape}"
            )
        chunk = loaded_weight[self.start_expert : self.end_expert].to(
            device=param.device, dtype=param.dtype
        )
        param.data.copy_(chunk)

    def _gate_up_loader(self, param, loaded_weight):
        self._slice_experts(param, loaded_weight)

    def _down_loader(self, param, loaded_weight):
        self._slice_experts(param, loaded_weight)

    def forward(self, hidden_states, top_k_index, top_k_weights):
        if hidden_states.shape[-1] != self.hidden_size:
            raise ValueError(
                f"Latent expert input width {hidden_states.shape[-1]} != {self.hidden_size}"
            )
        shape = hidden_states.shape
        x = hidden_states.reshape(-1, self.hidden_size)
        tokens = x.shape[0]
        flat_ids = top_k_index.reshape(-1)
        flat_w = top_k_weights.reshape(-1).float()
        rel = flat_ids - self.start_expert
        local_mask = (rel >= 0) & (rel < self.local_num_experts)
        out = torch.zeros_like(x)
        if local_mask.any():
            pair_pos = local_mask.nonzero(as_tuple=False).reshape(-1)
            local_ids = rel[pair_pos]
            token_ids = pair_pos // self.top_k
            weights = flat_w[pair_pos]
            uniq, inverse = torch.unique(local_ids, return_inverse=True)
            for idx in range(uniq.numel()):
                expert_local = int(uniq[idx].item())
                sel = inverse == idx
                tok = token_ids[sel]
                cur = x[tok]
                gate_up = F.linear(cur, self.gate_up_proj[expert_local])
                gate, up = gate_up.chunk(2, dim=-1)
                if self.swiglu_limit > 0:
                    gate = gate.clamp(max=self.swiglu_limit)
                    up = up.clamp(min=-self.swiglu_limit, max=self.swiglu_limit)
                act = F.silu(gate) * up
                y = F.linear(act, self.down_proj[expert_local])
                y = (y.float() * weights[sel].unsqueeze(-1)).to(out.dtype)
                out.index_add_(0, tok, y)
        if self.tp_size > 1:
            from vllm.distributed import tensor_model_parallel_all_reduce

            out = tensor_model_parallel_all_reduce(out)
        return out.view(shape)


def prepare_model(model, dtype, device):
    """Replace Engram tables and latent expert modules for vLLM target execution."""
    for module in model.modules():
        if type(module).__name__ == "HYV4FlashEngramEmbedding":
            old = getattr(module, "embedding", None)
            if old is not None and not isinstance(old, ShardedEngramEmbedding):
                total_rows, dim = old.weight.shape
                module.embedding = ShardedEngramEmbedding(
                    total_rows, dim, dtype, device
                )
        elif type(module).__name__ == "HYV4FlashMoE":
            old = getattr(module, "experts", None)
            if old is not None and not isinstance(old, ShardedLatentExperts):
                module.experts = ShardedLatentExperts(module.config, dtype, device)
    return model


def convert_tp_plan(text_config):
    plan = {}
    base = getattr(text_config, "base_model_tp_plan", None) or {}
    for pattern, style in base.items():
        if style == "embedding_rowwise":
            continue
        if style in ("mla_kv_a_proj", "local_params"):
            style = "replicate"
        if style not in (
            "colwise",
            "rowwise",
            "replicate",
            "colwise_gather_output",
            "rowwise_split_input",
        ):
            style = "replicate"
        plan[pattern] = style
    return plan


def create_attention_instances(base):
    from vllm.distributed.utils import get_pp_indices
    from vllm.model_executor.layers.attention import Attention
    from vllm.v1.attention.backend import AttentionType

    text_config = base.text_config
    tp_size = base.parallel_config.tensor_parallel_size
    pp_rank = base.pp_group.rank_in_group
    pp_size = base.pp_group.world_size
    start, end = get_pp_indices(text_config.num_hidden_layers, pp_rank, pp_size)
    layer_types = list(text_config.layer_types)
    instances = {}
    for i in range(start, end):
        per_layer = text_config.per_layer_config[i]
        num_heads = int(per_layer.num_attention_heads) // tp_size
        qk_head_dim = int(per_layer.qk_nope_head_dim) + int(per_layer.qk_rope_head_dim)
        v_head_dim = int(per_layer.v_head_dim)
        sliding = (
            int(text_config.sliding_window)
            if layer_types[i] == "sliding_attention"
            else None
        )
        placeholder_sinks = torch.zeros(num_heads, dtype=torch.float32)
        instances[i] = Attention(
            num_heads=num_heads,
            head_size=qk_head_dim,
            head_size_v=v_head_dim,
            scale=qk_head_dim**-0.5,
            num_kv_heads=num_heads,
            cache_config=base.cache_config,
            quant_config=base.quant_config,
            logits_soft_cap=None,
            per_layer_sliding_window=sliding,
            prefix=f"{i}.attn",
            attn_type=AttentionType.DECODER,
            sinks=placeholder_sinks,
        )
    return instances


def engram_inputs_kwargs(base, input_ids, positions):
    from vllm.distributed import get_tensor_model_parallel_world_size

    config = base.text_config
    ngram_size = int(config.ngram_size)
    pad_id = int(config.ple_pad_id)
    if input_ids is None:
        return {}
    ids = input_ids.reshape(-1).detach().cpu().tolist()
    pos_t = positions
    if pos_t.ndim == 3:
        p = pos_t[0, 0].detach().cpu().tolist()
    elif pos_t.ndim == 2:
        p = pos_t[0].detach().cpu().tolist()
    else:
        p = pos_t.detach().cpu().tolist()
    if len(p) != len(ids):
        p = list(range(len(ids)))
    history = getattr(base, "_hy41_token_history", None)
    if history is None:
        history = {}
        base._hy41_token_history = history
    if p and int(p[0]) == 0:
        history.clear()
    for pi, tok in zip(p, ids):
        history[int(pi)] = int(tok)
    rows = []
    for pi in p:
        rows.append(
            [
                history.get(int(pi) - off, pad_id) if int(pi) - off >= 0 else pad_id
                for off in range(ngram_size)
            ]
        )
    device = input_ids.device
    ple_input_ids = torch.tensor([rows], dtype=torch.long, device=device)
    ple_mask = (input_ids.reshape(1, -1) != pad_id).to(device)
    return {"ple_input_ids": ple_input_ids, "ple_mask": ple_mask}


def sync_sinks(base):
    from vllm.distributed import get_tensor_model_parallel_rank

    if not getattr(base, "_hy41", False):
        return
    rank = get_tensor_model_parallel_rank()
    model = base.model
    layers = getattr(model, "layers", None)
    if layers is None:
        return
    for idx, attn in base.attention_instances.items():
        layer = layers[int(idx)].self_attn
        sinks = getattr(layer, "sinks", None)
        if sinks is None:
            continue
        local = int(attn.num_heads)
        sl = sinks.detach()[rank * local : (rank + 1) * local]
        impl = attn.impl
        impl.sinks = sl.to(dtype=torch.float32).contiguous()
        impl._sinks_fp32 = None
