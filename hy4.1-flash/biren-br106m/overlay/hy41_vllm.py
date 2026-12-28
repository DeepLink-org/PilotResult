"""vLLM 0.16 model adapter for Hy4.1-Flash (installed-stack overlay)."""

from __future__ import annotations

import json
import os
import re

import torch
from torch import nn

from hy41_flash_config import HYV4FlashConfig, HYV4FlashTextConfig
from hy41_flash_model import (
    HYV4FlashAttention,
    HYV4FlashForConditionalGeneration,
    HYV4FlashPreTrainedModel,
    HYV4FlashTextModel,
    _VllmIndexerCache,
)

_CONVERT_RULES = [
    (r"\.self_attn\.learnable_sink_param", ".self_attn.sinks"),
    (r"\.self_attn\.linear_gate\.weight", ".self_attn.gate_proj.weight"),
    (r"\.self_attn\.post_proj_norm\.weight", ".post_self_attn_layernorm.weight"),
    (r"\.mlp\.post_fc2_norm\.weight", ".post_mlp_layernorm.weight"),
    (r"\.mlp\.routed_expert_down_proj\.weight", ".mlp.pre_expert_proj.weight"),
    (r"\.mlp\.routed_expert_up_proj\.weight", ".mlp.post_expert_proj.weight"),
    (r"\.mlp\.combine_output_norm\.weight", ".mlp.post_experts_norm.weight"),
    (r"\.self_attn\.compressed_indexer\.query_projection\.weight",
     ".self_attn.indexer.wq_b.weight"),
    (r"\.self_attn\.compressed_indexer\.head_weight_projection\.weight",
     ".self_attn.indexer.selector.weights_proj.weight"),
    (r"\.self_attn\.compressed_indexer\.token_key_projection\.weight",
     ".self_attn.indexer.wk.weight"),
    (r"\.self_attn\.compressed_indexer\.token_key_norm\.weight",
     ".self_attn.indexer.k_norm.weight"),
    (r"\.self_attn\.compressed_indexer\.intra_group_ape",
     ".self_attn.indexer.key_compressor.position_bias"),
    (r"\.self_attn\.compressed_indexer\.key_gate_projection\.weight",
     ".self_attn.indexer.key_compressor.gate_proj.weight"),
    (r"\.self_attn\.compressed_indexer\.key_value_projection\.weight",
     ".self_attn.indexer.key_compressor.value_proj.weight"),
    (r"\.self_attn\.compressed_indexer\.key_norm\.weight",
     ".self_attn.indexer.key_compressor.norm.weight"),
    (r"\.hc_attn_layer\.hc_pre\.hc_fn", ".attn_hc.fn"),
    (r"\.hc_attn_layer\.hc_pre\.hc_base", ".attn_hc.base"),
    (r"\.hc_attn_layer\.hc_pre\.hc_scale", ".attn_hc.scale"),
    (r"\.hc_mlp_layer\.hc_pre\.hc_fn", ".ffn_hc.fn"),
    (r"\.hc_mlp_layer\.hc_pre\.hc_base", ".ffn_hc.base"),
    (r"\.hc_mlp_layer\.hc_pre\.hc_scale", ".ffn_hc.scale"),
    (r"\.hc_head\.hc_head_fn", ".hc_head.hc_fn"),
    (r"\.hc_head\.hc_head_base", ".hc_head.hc_base"),
    (r"\.hc_head\.hc_head_scale", ".hc_head.hc_scale"),
]


def convert_weight_name(name: str) -> str:
    for pattern, replacement in _CONVERT_RULES:
        name = re.sub(pattern, replacement, name, count=1)
    return name


def _engram_vocab_sizes(config, layer_id: int) -> list[int]:
    groups = config.ple_layer_head_vocab_sizes[str(layer_id)]
    return [size for order in groups for size in order]


class HYV4FlashVllmModel(HYV4FlashTextModel):
    """Text-only HF model body consumed by vLLM's Transformers modeling backend."""

    config_class = HYV4FlashConfig
    supports_pp_plan = False

    def __init__(self, config, **kwargs):
        if not isinstance(config, HYV4FlashTextConfig) and hasattr(config, "get_text_config"):
            config = config.get_text_config()
        config._attn_implementation = "vllm"
        super().__init__(config)
        self.start_layer = 0
        self.end_layer = config.num_hidden_layers
        self._token_history = []

    tp_plan = {
        "layers.*.self_attn.q_a_proj": "replicate",
        "layers.*.self_attn.kv_a_proj_with_mqa": "replicate",
        "layers.*.self_attn.q_b_proj": "colwise",
        "layers.*.self_attn.kv_b_proj": "colwise",
        "layers.*.self_attn.gate_proj": "colwise",
        "layers.*.self_attn.o_proj": "rowwise",
        "layers.*.self_attn.indexer.wq_b": "replicate",
        "layers.*.self_attn.indexer.wk": "replicate",
        "layers.*.self_attn.indexer.selector.weights_proj": "replicate",
        "layers.*.mlp.gate_proj": "colwise",
        "layers.*.mlp.up_proj": "colwise",
        "layers.*.mlp.down_proj": "rowwise",
        "layers.*.mlp.pre_expert_proj": "replicate",
        "layers.*.mlp.post_expert_proj": "replicate",
        "layers.*.mlp.shared_experts.gate_proj": "colwise",
        "layers.*.mlp.shared_experts.up_proj": "colwise",
        "layers.*.mlp.shared_experts.down_proj": "rowwise",
        "layers.*.engram_layer.value_proj": "replicate",
        "layers.*.engram_layer.key_projs": "replicate",
    }

    def get_input_embeddings(self):
        return self.embed_tokens

    def set_input_embeddings(self, module):
        self.embed_tokens = module

    def build_ple_inputs(self, input_ids, positions):
        tcfg = self.config
        ids_cpu = input_ids.detach().to("cpu").reshape(-1).tolist()
        pos_cpu = positions.reshape(-1).detach().to("cpu").tolist()
        if not pos_cpu:
            return None, None
        if int(pos_cpu[0]) == 0:
            self._token_history = list(ids_cpu)
        else:
            expected = int(pos_cpu[0])
            if len(self._token_history) < expected + len(ids_cpu):
                self._token_history = self._token_history[:expected] + list(ids_cpu)
        n = tcfg.ngram_size
        pad = int(tcfg.ple_pad_id)
        seq = len(pos_cpu)
        rows = []
        for idx in range(seq):
            pos = int(pos_cpu[idx])
            row = []
            for offset in range(n):
                j = pos - offset
                row.append(
                    int(self._token_history[j])
                    if 0 <= j < len(self._token_history) else pad
                )
            rows.append(row)
        ids_t = torch.tensor([rows], dtype=torch.long)
        mask_t = torch.ones((1, seq), dtype=torch.bool)
        return ids_t, mask_t

    def forward(self, input_ids=None, inputs_embeds=None, **kwargs):
        return super().forward(input_ids=input_ids, inputs_embeds=inputs_embeds, **kwargs)


def _make_vllm_attention_forward():
    from vllm.model_executor.models.transformers.base import ALL_ATTENTION_FUNCTIONS

    def vllm_hy41_attention_forward(
        module,
        query,
        key,
        value,
        attention_mask,
        scaling=None,
        attention_instances=None,
        indices=None,
        s_aux=None,
        **kwargs,
    ):
        self_attn = attention_instances[module.layer_idx]
        if scaling is not None:
            try:
                self_attn.impl.scale = float(scaling)
            except Exception:
                pass
        batch, heads, seq, _ = query.shape
        q = query.transpose(1, 2).reshape(batch * seq, heads, -1).contiguous()
        k = key.transpose(1, 2).reshape(batch * seq, key.shape[1], -1).contiguous()
        v = value.transpose(1, 2).reshape(batch * seq, value.shape[1], -1).contiguous()
        out = self_attn.forward(q, k, v)
        out = out.reshape(batch, seq, heads, value.shape[-1])
        return out, None

    ALL_ATTENTION_FUNCTIONS["vllm"] = vllm_hy41_attention_forward


def install():
    """Register config/model classes with transformers and vLLM."""
    import huggingface_hub
    import transformers
    from transformers import AutoConfig, AutoModel

    if not hasattr(huggingface_hub, "ResolvedRevision"):
        huggingface_hub.ResolvedRevision = str

    original_text_post_init = HYV4FlashTextConfig.__post_init__

    def _post_init_with_global_access(self, *args, **kwargs):
        original_text_post_init(self, *args, **kwargs)
        self.allow_global_per_layer_attribute_access = True

    HYV4FlashTextConfig.__post_init__ = _post_init_with_global_access
    AutoConfig.register("hy_v4_flash", HYV4FlashConfig, exist_ok=True)
    AutoConfig.register("hy_v4_flash_text", HYV4FlashTextConfig, exist_ok=True)
    AutoModel.register(HYV4FlashConfig, HYV4FlashVllmModel, exist_ok=True)
    transformers.HYV4FlashForConditionalGeneration = HYV4FlashForConditionalGeneration
    transformers.HYV4FlashForCausalLM = HYV4FlashForConditionalGeneration

    try:
        from vllm.model_executor.models import ModelRegistry
        from vllm.model_executor.models.transformers import base as vllm_tf_base
        from vllm.model_executor.models.transformers.base import Base as VllmTFBase
        from vllm.model_executor.models.transformers.causal import CausalMixin
        from vllm.model_executor.models.utils import (
            PPMissingLayer,
            WeightsMapper,
            make_empty_intermediate_tensors_factory,
        )
        from vllm.distributed import (
            get_pp_group,
            get_tensor_model_parallel_rank,
            get_tensor_model_parallel_world_size,
        )
        from vllm.distributed.utils import get_pp_indices
        from vllm.sequence import IntermediateTensors
    except Exception as exc:  # pragma: no cover - only available in target image
        print(f"[hy41-overlay] vllm not importable yet: {type(exc).__name__}: {exc}")
        return

    class HYV4FlashVllmForCausalLM(CausalMixin, VllmTFBase):
        def __init__(self, *, vllm_config, prefix=""):
            tcfg = vllm_config.model_config.hf_config.get_text_config()
            tcfg._hy41_tp_size = get_tensor_model_parallel_world_size()
            tcfg._hy41_tp_rank = get_tensor_model_parallel_rank()
            engram_flag = os.environ.get("HY41_ENGRAM_CPU_OFFLOAD", "0")
            tcfg._hy41_host_engram = engram_flag == "1" and bool(tcfg.ple_layer_ids)
            tcfg._hy41_host_experts = (
                os.environ.get("HY41_EXPERTS_CPU_OFFLOAD", "0") == "1"
                or os.environ.get("HY41_EXPERTS_HOST_WEIGHTS", "1") != "0"
            )
            super().__init__(vllm_config=vllm_config, prefix=prefix)
            self._indexer_cache = _VllmIndexerCache()
            self.make_empty_intermediate_tensors = make_empty_intermediate_tensors_factory(
                ["hidden_states"], tcfg.hc_mult * tcfg.hidden_size
            )

        def pipeline_parallel(self):
            pp = get_pp_group()
            tcfg = self.text_config
            if pp.world_size <= 1:
                self.model.start_layer = 0
                self.model.end_layer = tcfg.num_hidden_layers
                return
            start, end = get_pp_indices(
                tcfg.num_hidden_layers, pp.rank_in_group, pp.world_size
            )
            layers = self.model.layers
            for i in range(len(layers)):
                if not start <= i < end:
                    layers[i] = PPMissingLayer()
            self.model.start_layer = start
            self.model.end_layer = end

        def create_attention_instances(self):
            from vllm.model_executor.layers.attention import Attention
            tcfg = self.text_config
            start = getattr(self.model, "start_layer", 0)
            return {
                start: Attention(
                    num_heads=1,
                    head_size=32,
                    scale=32 ** -0.5,
                    num_kv_heads=1,
                    cache_config=self.cache_config,
                    quant_config=self.quant_config,
                    prefix=f"{start}.attn",
                    head_size_v=32,
                )
            }

        def init_parameters(self, module, dtype=None):
            device = self.device_config.device
            host_engram = bool(getattr(self.text_config, "_hy41_host_engram", False))
            host_experts = bool(getattr(self.text_config, "_hy41_host_experts", False))
            model_dtype = dtype or self.model_config.dtype

            def _init(mod, prefix):
                for name, param in list(mod.named_parameters(recurse=False)):
                    if param.device == torch.device("meta"):
                        full = f"{prefix}.{name}" if prefix else name
                        alloc = device
                        target_dtype = param.dtype
                        if target_dtype not in (torch.float16, torch.bfloat16, torch.float32):
                            target_dtype = model_dtype
                        if host_engram and full.endswith(
                            "engram_layer.multi_head_embedding.embedding.weight"
                        ):
                            alloc = torch.device("cpu")
                        if host_experts and ".mlp.experts." in full:
                            alloc = torch.device("cpu")
                        new_param = nn.Parameter(
                            torch.empty_like(param.data, dtype=target_dtype, device=alloc)
                        )
                        setattr(mod, name, new_param)
                for child_name, child in mod.named_children():
                    _init(child, f"{prefix}.{child_name}" if prefix else child_name)

            _init(module, "")
            for mod_name, mod in module.named_modules():
                for buf_name, buf in list(mod._buffers.items()):
                    if buf is None:
                        continue
                    full = f"{mod_name}.{buf_name}" if mod_name else buf_name
                    if host_engram and ".engram_layer." in full and any(
                        k in full for k in (
                            "multi_head_embedding", "lookup_table",
                            "head_vocab_sizes", "hash_multipliers",
                        )
                    ):
                        target = torch.device("cpu")
                    else:
                        target = device
                    if buf.device != target:
                        if buf.device == torch.device("meta"):
                            mod._buffers[buf_name] = torch.empty_like(buf, device=target)
                        else:
                            mod._buffers[buf_name] = buf.to(target)

        def _load_expert_weight(self, name, tensor):
            match = re.fullmatch(
                r"model\.layers\.(\d+)\.mlp\.experts\.(gate_up_proj|down_proj)", name
            )
            if not match:
                return False
            tcfg = self.text_config
            tp = int(getattr(tcfg, "_hy41_tp_size", 1))
            rank = int(getattr(tcfg, "_hy41_tp_rank", 0))
            param = dict(self.named_parameters()).get(name)
            if param is None:
                return True
            if tuple(tensor.shape) == tuple(param.shape):
                local = tensor
            elif match.group(2) == "gate_up_proj":
                gate, up = tensor.chunk(2, dim=1)
                local = torch.cat(
                    (gate.chunk(tp, dim=1)[rank], up.chunk(tp, dim=1)[rank]), dim=1
                )
            else:
                local = tensor.chunk(tp, dim=2)[rank]
            param.data.copy_(local.to(dtype=param.dtype, device=param.device))
            return True

        def _load_engram_embedding(self, name, tensor):
            match = re.fullmatch(
                r"model\.layers\.(\d+)\.engram_layer\.multi_head_embedding\.embedding\.weight",
                name,
            )
            if not match:
                return False
            tcfg = self.text_config
            if not getattr(tcfg, "_hy41_host_engram", False):
                return False
            layer_index = int(match.group(1))
            sizes = _engram_vocab_sizes(tcfg, layer_index + 1)
            tp = int(getattr(tcfg, "_hy41_tp_size", 1))
            rank = int(getattr(tcfg, "_hy41_tp_rank", 0))
            per = len(sizes) // tp
            start = rank * per
            end = start + per
            row_start = sum(sizes[:start])
            rows = sum(sizes[start:end])
            target = dict(self.named_parameters()).get(name)
            is_param = target is not None
            if target is None:
                target = dict(self.named_buffers()).get(name)
            if target is None:
                return True
            local = tensor if tuple(tensor.shape) == tuple(target.shape) else tensor[row_start : row_start + rows]
            target.copy_(local.to(dtype=target.dtype, device=target.device))
            if is_param:
                self._hy41_direct.add(name)
            return True

        def load_weights(self, weights):
            buffers = dict(self.named_buffers())
            params = dict(self.named_parameters())
            direct = set()

            def checked():
                for raw_name, tensor in weights:
                    if raw_name.startswith(("vit.", "model.dfly_layers.", "model.mtp_layers.")):
                        continue
                    name = convert_weight_name(raw_name)
                    if name == "lm_head.weight":
                        if name in params:
                            yield name, tensor
                        continue
                    if not name.startswith("model."):
                        name = "model." + name
                    if self._load_expert_weight(name, tensor):
                        direct.add(name)
                        continue
                    self._hy41_direct = direct
                    if self._load_engram_embedding(name, tensor):
                        direct.add(name)
                        continue
                    if name in buffers:
                        target = buffers[name]
                        target.copy_(tensor.to(dtype=target.dtype, device=target.device))
                        continue
                    if name in params:
                        yield name, tensor

            loaded = super().load_weights(checked())
            loaded = set(loaded or ()) | direct
            device = self.device_config.device
            host_experts = bool(getattr(self.text_config, "_hy41_host_experts", False))
            for name, param in self.named_parameters():
                target = torch.device("cpu") if host_experts and ".mlp.experts." in name else device
                if param.device != target:
                    param.data = param.data.to(target)
            return loaded

        def forward(self, input_ids, positions, intermediate_tensors=None,
                    inputs_embeds=None, **kwargs):
            tcfg = self.text_config
            pp = get_pp_group()
            is_first = pp.world_size <= 1 or pp.is_first_rank
            is_last = pp.world_size <= 1 or pp.is_last_rank
            num_tokens = positions.shape[0]
            if os.environ.get("HY41_DEBUG"):
                print(
                    f"[hy41-dbg] forward start tokens={num_tokens} positions_shape={tuple(positions.shape)} input_ids={tuple(input_ids.shape) if input_ids is not None else None}",
                    flush=True,
                )
            if is_first:
                ids = input_ids.reshape(-1)
                emb = self.model.embed_tokens(ids)
                if emb.ndim == 2:
                    emb = emb.unsqueeze(0)
                hidden = emb.unsqueeze(2).expand(-1, -1, tcfg.hc_mult, -1).contiguous()
            else:
                hs = intermediate_tensors["hidden_states"]
                hidden = hs.reshape(
                    num_tokens, tcfg.hc_mult, tcfg.hidden_size
                ).unsqueeze(0).contiguous()
            if positions.ndim == 1:
                pid = positions.view(1, 1, -1).expand(3, 1, -1)
            elif positions.ndim == 2:
                pid = positions.unsqueeze(0).expand(3, -1, -1)
            else:
                pid = positions
            ple_input_ids = ple_mask = None
            if tcfg.ple_layer_ids:
                if input_ids is None:
                    raise ValueError("Hy4.1-Flash Engram requires input token IDs")
                ple_input_ids, ple_mask = self.model.build_ple_inputs(input_ids, pid[0])
            if int(pid[0].reshape(-1)[0].item()) == 0:
                self._indexer_cache.reset()
            rot_in = hidden[:, :, 0]
            pos_emb = {
                layer_type: self.model.rotary_emb(
                    rot_in, position_ids=pid, layer_type=layer_type
                )
                for layer_type in self.model.rotary_emb.layer_types
            }
            import time as _time
            for i in range(self.model.start_layer, self.model.end_layer):
                layer = self.model.layers[i]
                layer_type = layer.attention_type
                if os.environ.get("HY41_DEBUG"):
                    print(
                        f"[hy41-dbg] layer {i} start tokens={num_tokens} type={layer_type}",
                        flush=True,
                    )
                    _t0 = _time.time()
                hidden = layer(
                    hidden,
                    attention_mask=None,
                    position_embeddings=pos_emb[layer_type],
                    position_ids=pid,
                    cache=None,
                    use_cache=False,
                    ple_input_ids=ple_input_ids,
                    ple_mask=ple_mask,
                    attention_instances=self.attention_instances,
                    indexer_cache=self._indexer_cache,
                )
                if os.environ.get("HY41_DEBUG"):
                    print(
                        f"[hy41-dbg] layer {i} done sec={_time.time() - _t0:.3f}",
                        flush=True,
                    )
            if not is_last:
                return IntermediateTensors(
                    {"hidden_states": hidden.reshape(num_tokens, -1).contiguous()}
                )
            out = self.model.norm(self.model.hc_head(hidden))
            if os.environ.get("HY41_DEBUG"):
                print(
                    "[hy41 vllm]",
                    positions.reshape(-1).tolist()[:8],
                    input_ids.reshape(-1).tolist()[:8] if input_ids is not None else None,
                    ple_input_ids.reshape(-1).tolist()[:8] if ple_input_ids is not None else None,
                    float(out[0, -1, :4].float().sum()),
                    float(out[0, -1].float().sum()),
                    float(out[0, -1].float().abs().max()),
                    flush=True,
                )
            return out[0]

    HYV4FlashVllmForCausalLM.hf_to_vllm_mapper = WeightsMapper(
        orig_to_new_prefix={
            "model.": "model.",
            "lm_head.": "lm_head.",
            "vit.": None,
            "model.dfly_layers.": None,
            "model.mtp_layers.": None,
        }
    )
    ModelRegistry.register_model(
        "HYV4FlashForConditionalGeneration", HYV4FlashVllmForCausalLM
    )
    ModelRegistry.register_model("HYV4FlashForCausalLM", HYV4FlashVllmForCausalLM)
    _make_vllm_attention_forward()
    _patch_engram_cli()
    _patch_hy41_weight_loader(HYV4FlashVllmForCausalLM)
    print("[hy41-overlay] registered HYV4Flash vLLM model")


def _patch_engram_cli():
    """Accept only the frozen native Engram CPU-offload option."""
    import argparse

    from vllm.engine.arg_utils import AsyncEngineArgs, EngineArgs

    def _check(value):
        if value is None:
            return
        parsed = json.loads(value)
        if parsed != {"cpu_offload": True} or len(parsed) != 1:
            raise ValueError(
                "only --engram-config '{\"cpu_offload\": true}' is supported"
            )
        os.environ["HY41_ENGRAM_CPU_OFFLOAD"] = "1"

    for cls in (EngineArgs, AsyncEngineArgs):
        orig_add = cls.add_cli_args

        def _add(parser, _orig=orig_add):
            parser = _orig(parser)
            try:
                parser.add_argument("--engram-config", default=None, type=str)
            except Exception:
                pass
            return parser

        cls.add_cli_args = staticmethod(_add)

    orig_from = EngineArgs.from_cli_args.__func__

    @classmethod
    def _from_cli_args(cls, args: argparse.Namespace):
        _check(getattr(args, "engram_config", None))
        engine_args = orig_from(cls, args)
        if getattr(engine_args, "kv_cache_memory_bytes", None) is None:
            engine_args.kv_cache_memory_bytes = 67108864
        engine_args.enable_prefix_caching = False
        return engine_args

    EngineArgs.from_cli_args = _from_cli_args
    if "from_cli_args" in AsyncEngineArgs.__dict__:
        AsyncEngineArgs.from_cli_args = _from_cli_args


def _hy41_weight_files(root):
    index = os.path.join(root, "model.safetensors.index.json")
    if os.path.isfile(index):
        with open(index, encoding="utf-8") as handle:
            weight_map = json.load(handle).get("weight_map", {})
        files = {}
        for name, filename in weight_map.items():
            files.setdefault(filename, []).append(name)
        if files:
            return files
    single = os.path.join(root, "model.safetensors")
    if os.path.isfile(single):
        from safetensors import safe_open

        with safe_open(single, framework="pt") as handle:
            return {"model.safetensors": list(handle.keys())}
    return None


def _hy41_weight_generator(root, model, files):
    from safetensors import safe_open

    tcfg = model.text_config
    params = dict(model.named_parameters())
    buffers = dict(model.named_buffers())
    tp = int(getattr(tcfg, "_hy41_tp_size", 1))
    rank = int(getattr(tcfg, "_hy41_tp_rank", 0))
    host_engram = bool(getattr(tcfg, "_hy41_host_engram", False))
    skipped = ("vit.", "model.dfly_layers.", "model.mtp_layers.")
    expert_re = r"model\.layers\.(\d+)\.mlp\.experts\.(gate_up_proj|down_proj)"
    engram_re = (
        r"model\.layers\.(\d+)\.engram_layer\.multi_head_embedding\.embedding\.weight"
    )
    for filename, names in files.items():
        path = os.path.join(root, filename)
        with safe_open(path, framework="pt") as handle:
            for raw in names:
                if raw.startswith(skipped):
                    continue
                name = convert_weight_name(raw)
                if name == "lm_head.weight":
                    if name in params:
                        yield raw, handle.get_tensor(raw)
                    continue
                if not name.startswith("model."):
                    name = "model." + name
                match = re.fullmatch(expert_re, name)
                if match:
                    target = params.get(name)
                    if target is None:
                        continue
                    sl = handle.get_slice(raw)
                    if match.group(2) == "gate_up_proj":
                        full_shape = sl.get_shape()
                        intermediate = full_shape[1] // 2
                        local = intermediate // tp
                        if local != intermediate:
                            gate = sl[:, rank * local : (rank + 1) * local, :]
                            up = sl[:, intermediate + rank * local : intermediate + (rank + 1) * local, :]
                            tensor = torch.cat((gate, up), dim=1).contiguous()
                        else:
                            tensor = handle.get_tensor(raw)
                    else:
                        full_shape = sl.get_shape()
                        intermediate = full_shape[2]
                        local = intermediate // tp
                        if local != intermediate:
                            tensor = sl[:, :, rank * local : (rank + 1) * local].contiguous()
                        else:
                            tensor = handle.get_tensor(raw)
                    yield raw, tensor
                    continue
                match = re.fullmatch(engram_re, name)
                if match:
                    target = params.get(name) or buffers.get(name)
                    if target is None:
                        continue
                    if host_engram:
                        layer_index = int(match.group(1))
                        sizes = _engram_vocab_sizes(tcfg, layer_index + 1)
                        per = len(sizes) // tp
                        start = rank * per
                        end = start + per
                        row_start = sum(sizes[:start])
                        rows = sum(sizes[start:end])
                        tensor = handle.get_slice(raw)[row_start : row_start + rows].contiguous()
                    else:
                        tensor = handle.get_tensor(raw)
                    yield raw, tensor
                    continue
                if name in buffers or name in params:
                    yield raw, handle.get_tensor(raw)


def _patch_hy41_weight_loader(model_class):
    """Read only the local stage/rank tensor slices from the checkpoint."""
    from vllm.model_executor.model_loader.default_loader import DefaultModelLoader

    original = DefaultModelLoader.get_all_weights

    def get_all_weights(self, model_config, model):
        if not isinstance(model, model_class):
            return original(self, model_config, model)
        root = model_config.model
        files = _hy41_weight_files(root) if os.path.isdir(root) else None
        if files is None:
            return original(self, model_config, model)
        return _hy41_weight_generator(root, model, files)

    DefaultModelLoader.get_all_weights = get_all_weights
