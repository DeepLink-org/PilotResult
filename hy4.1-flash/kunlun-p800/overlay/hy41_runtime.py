"""Runtime monkeypatches for HY4.1-Flash on the audited Kunlun vLLM base image.

Every change mirrors the validated derived-image patch set:
- transformers_utils/config.py: allow global attribute access on the
  heterogeneous per-layer HY4.1 text config.
- config/model.py: use the text-only Transformers backend class for HY4.1.
- vllm_kunlun vocab_parallel_embedding: flatten token ids for TP>1 masked op.
- transformers fusers/rms_norm: use float32 machine epsilon for eps=None.
- transformers base: prepare sharded Engram/LatentMoE modules, converted TP
  plan, per-layer MLA attention instances with sinks, per-layer Engram token
  history, FP32 parameter preservation and buffer placement.
- transformers moe: bypass generic FusedMoE for HY4.1 LatentMoE experts.
- transformers __init__: HY4.1 attention shape adapter for vLLM Attention.
"""

import torch
from torch import nn

import hy41_klx_vllm


def patch_transformers_utils_config(module):
    if getattr(module, "_hy41_patched", False):
        return
    original = module.get_hf_text_config

    def get_hf_text_config(config):
        text_config = config.get_text_config()
        if (
            text_config is not config
            and getattr(config, "model_type", "") == "hy_v4_flash"
            and hasattr(text_config, "per_layer_config")
        ):
            try:
                text_config.allow_global_per_layer_attribute_access = True
            except Exception:
                pass
        return original(config)

    module.get_hf_text_config = get_hf_text_config
    module._hy41_patched = True


def patch_config_model(module):
    if getattr(module, "_hy41_patched", False):
        return
    from vllm.transformers_utils import config as transformers_config

    module.get_hf_text_config = transformers_config.get_hf_text_config
    model_config_cls = module.ModelConfig

    def _get_transformers_backend_cls(self):
        cls = "Transformers"
        if getattr(self.hf_config, "model_type", "") != "hy_v4_flash":
            cls += "MultiModal" if self.hf_config != self.hf_text_config else ""
        cls += "MoE" if self.is_moe else ""
        runner = None
        task = None
        if defaults := module.try_match_architecture_defaults(self.architectures[0]):
            _, (runner, task) = defaults
        if self.runner != "auto":
            runner = self.runner
        if runner == "pooling" and task in {"embed", "classify"}:
            if task == "embed":
                cls += "EmbeddingModel"
            elif task == "classify":
                cls += "ForSequenceClassification"
        else:
            cls += "ForCausalLM"
        return cls

    model_config_cls._get_transformers_backend_cls = _get_transformers_backend_cls
    module._hy41_patched = True


def patch_kunlun_embedding(module):
    if getattr(module, "_hy41_patched", False):
        return
    embedding_cls = module.KunlunVocabParallelEmbedding
    masked_op = module.get_masked_input_and_mask
    all_reduce = module.tensor_model_parallel_all_reduce

    def forward(self, input_):
        shape = input_.shape
        flat = input_.reshape(-1)
        if self.tp_size > 1:
            masked_input, input_mask = masked_op(
                flat,
                self.shard_indices.org_vocab_start_index,
                self.shard_indices.org_vocab_end_index,
                self.shard_indices.num_org_vocab_padding,
                self.shard_indices.added_vocab_start_index,
                self.shard_indices.added_vocab_end_index,
            )
        else:
            masked_input = flat
        output_parallel = self.quant_method.embedding(self, masked_input.long())
        if self.tp_size > 1:
            output_parallel.masked_fill_(input_mask.unsqueeze(-1), 0)
        output = all_reduce(output_parallel)
        return output.view(*shape, -1)

    embedding_cls.forward = forward
    module._hy41_patched = True


def patch_rms_norm_fuser(module):
    if getattr(module, "_hy41_patched", False):
        return
    fuser_cls = module.RMSNormFuser

    def fuse(self, layer, prefix, model_config, quant_config):
        weight = getattr(layer, "weight", None)
        hidden_size = (
            weight.size(0) if weight is not None else model_config.get_hidden_size()
        )
        graph = module.trace(layer)
        eps = self._eps_from_graph(graph) if graph is not None else None
        if eps is None:
            eps = torch.finfo(torch.float32).eps
        if self.zero_centered:
            return module.TPAwareGemmaRMSNorm(hidden_size=hidden_size, eps=eps)
        has_weight = weight is not None
        return module.TPAwareRMSNorm(
            hidden_size=hidden_size,
            eps=eps,
            has_weight=has_weight,
            dtype=weight.dtype if has_weight else None,
        )

    fuser_cls.fuse = fuse
    module._hy41_patched = True


def patch_base(module):
    if getattr(module, "_hy41_patched", False):
        return
    base_mod = module
    hf_automodel = base_mod.AutoModel

    class _AutoModelProxy:
        @staticmethod
        def from_config(config=None, **kwargs):
            if (
                config is not None
                and getattr(config, "model_type", "") == "hy_v4_flash"
                and hasattr(config, "text_config")
            ):
                config = config.get_text_config()
            return hf_automodel.from_config(config=config, **kwargs)

    base_mod.AutoModel = _AutoModelProxy
    base_cls = base_mod.Base

    original_init = base_cls.__init__
    original_mapper = base_cls._create_hf_to_vllm_mapper
    original_create_attention = base_cls.create_attention_instances
    original_load_weights = base_cls.load_weights

    def __init__(self, *, vllm_config, prefix=""):
        self._hy41 = (
            getattr(vllm_config.model_config.hf_config, "model_type", "")
            == "hy_v4_flash"
        )
        original_init(self, vllm_config=vllm_config, prefix=prefix)

    def _create_hf_to_vllm_mapper(self):
        if getattr(self, "_hy41", False) and not getattr(self, "_hy41_prepared", False):
            hy41_klx_vllm.prepare_model(
                self.model, self.model_config.dtype, self.device_config.device
            )
            self.ignore_unexpected_prefixes.extend(["vit.", "model.dfly_layers."])
            self._hy41_token_history = {}
            self.model.tp_plan = hy41_klx_vllm.convert_tp_plan(self.text_config)
            self._hy41_prepared = True
        return original_mapper(self)

    def create_attention_instances(self):
        if getattr(self, "_hy41", False):
            return hy41_klx_vllm.create_attention_instances(self)
        return original_create_attention(self)

    def init_parameters(self, module, dtype=None):
        target_device = self.device_config.device

        def _init_parameters(module, dtype):
            for name, param in module.named_parameters(recurse=False):
                if param.device == torch.device("meta"):
                    new_dtype = dtype or self.model_config.dtype
                    if self._hy41 and param.dtype == torch.float32:
                        new_dtype = torch.float32
                    new_param = nn.Parameter(
                        torch.empty_like(param.data, dtype=new_dtype, device=target_device)
                    )
                    if hasattr(param, "weight_loader"):
                        new_param.weight_loader = param.weight_loader
                    setattr(module, name, new_param)
            if self._hy41:
                for bname, buf in list(module._buffers.items()):
                    if buf is None or buf.device == target_device:
                        continue
                    if buf.device.type == "meta":
                        module._buffers[bname] = torch.zeros_like(buf, device=target_device)
                    else:
                        module._buffers[bname] = buf.to(device=target_device)
            for child in module.children():
                _init_parameters(child, dtype)

        _init_parameters(module, dtype)

    def forward(
        self,
        input_ids,
        positions,
        intermediate_tensors=None,
        inputs_embeds=None,
        **kwargs,
    ):
        if not self.pp_group.is_first_rank:
            assert intermediate_tensors is not None
            input_ids = None
            inputs_embeds = intermediate_tensors["hidden_states"]
        if input_ids is not None and input_ids.ndim == 1:
            input_ids = input_ids[None, ...]
        if inputs_embeds is not None and inputs_embeds.ndim == 2:
            inputs_embeds = inputs_embeds[None, ...]
        if positions.ndim == 1:
            positions = positions[None, ...]
        if (
            self._hy41
            and positions.ndim == 2
            and positions.shape[0] == 3
            and input_ids is not None
            and positions.shape[1] == input_ids.shape[-1]
        ):
            positions = positions.unsqueeze(1)
        if self._hy41:
            for key, value in hy41_klx_vllm.engram_inputs_kwargs(
                self, input_ids, positions
            ).items():
                kwargs.setdefault(key, value)
        outputs = self.model(
            input_ids=input_ids,
            inputs_embeds=inputs_embeds,
            use_cache=False,
            position_ids=positions,
            attention_instances=self.attention_instances,
            return_dict=False,
            **self._output_aux_hidden_states_kwargs,
            **kwargs,
        )
        hidden_states = outputs[0][0, ...]
        if self._output_aux_hidden_states_kwargs:
            aux_hidden_states = [x[0][0, ...] for x in outputs[1:]]
        if not self.pp_group.is_last_rank:
            return base_mod.IntermediateTensors({"hidden_states": hidden_states})
        if self._output_aux_hidden_states_kwargs and len(aux_hidden_states) > 0:
            return hidden_states, aux_hidden_states
        return hidden_states

    def load_weights(self, weights):
        loaded = original_load_weights(self, weights)
        if getattr(self, "_hy41", False):
            hy41_klx_vllm.sync_sinks(self)
        return loaded

    base_cls.__init__ = __init__
    base_cls._create_hf_to_vllm_mapper = _create_hf_to_vllm_mapper
    base_cls.create_attention_instances = create_attention_instances
    base_cls.init_parameters = init_parameters
    base_cls.forward = forward
    base_cls.load_weights = load_weights
    base_mod._hy41_patched = True


def patch_moe(module):
    if getattr(module, "_hy41_patched", False):
        return
    moe_cls = module.MoEMixin
    original = moe_cls.recursive_replace

    def recursive_replace(self):
        if not getattr(self, "_hy41", False):
            return original(self)
        from vllm.model_executor.models.transformers import base as base_mod

        num_experts = self.model_config.get_num_experts()
        for submodule in self.model.modules():
            if (
                type(submodule).__name__ == "HYV4FlashMoE"
                and not isinstance(submodule.experts, hy41_klx_vllm.ShardedLatentExperts)
            ):
                submodule.experts = hy41_klx_vllm.ShardedLatentExperts(
                    submodule.config,
                    self.model_config.dtype,
                    self.device_config.device,
                )
        self.mlp_layers = []
        self.moe_layers = []
        self.num_moe_layers = 0
        self.num_expert_groups = 1
        self.num_logical_experts = num_experts
        self.num_physical_experts = num_experts
        self.num_local_physical_experts = num_experts
        self.num_routed_experts = num_experts
        self.num_shared_experts = 0
        self.num_redundant_experts = 0
        super(moe_cls, self).recursive_replace()

    moe_cls.recursive_replace = recursive_replace
    module._hy41_patched = True


def patch_transformers_pkg(module):
    if getattr(module, "_hy41_patched", False):
        return
    from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS

    def vllm_attention_forward(
        module_,
        query,
        key,
        value,
        attention_mask,
        scaling=None,
        attention_instances=None,
        **kwargs,
    ):
        self_attn = attention_instances[module_.layer_idx]
        if scaling is not None:
            self_attn.impl.scale = float(scaling)
        if type(module_).__name__ == "HYV4FlashAttention":
            batch, heads, seq, depth = query.shape
            query, key, value = (
                x.transpose(1, 2).reshape(batch * seq, -1)
                for x in (query, key, value)
            )
            out = self_attn.forward(query, key, value)
            return out.view(batch, seq, heads, out.shape[-1] // heads), None
        hidden = query.shape[-2]
        query, key, value = (x.transpose(1, 2) for x in (query, key, value))
        query, key, value = (x.reshape(hidden, -1) for x in (query, key, value))
        return self_attn.forward(query, key, value), None

    module.vllm_attention_forward = vllm_attention_forward
    ALL_ATTENTION_FUNCTIONS["vllm"] = vllm_attention_forward
    module._hy41_patched = True
