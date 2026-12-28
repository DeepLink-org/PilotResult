"""Runtime patches for Hy4.1-Flash on the MetaX vllm-metax 0.30 image."""

import os

import torch

import hy41_vllm

_MODELS_PATCHED = False
_HY_MODELING_PATCHED = False


def _flags(config):
    for cfg in (config, getattr(config, "text_config", None)):
        if cfg is None:
            continue
        try:
            cfg.allow_global_per_layer_attribute_access = True
        except Exception:
            pass


def patch_transformers_config(module):
    if getattr(module, "_hy41_patched", False):
        return
    original = module.get_hf_text_config

    def get_hf_text_config(config):
        _flags(config)
        return original(config)

    module.get_hf_text_config = get_hf_text_config
    module._hy41_patched = True


def patch_model_config(module):
    if getattr(module, "_hy41_patched", False):
        return
    from vllm.transformers_utils import config as transformers_config

    module.get_hf_text_config = transformers_config.get_hf_text_config
    model_config_cls = module.ModelConfig
    original_backend_cls = model_config_cls._get_transformers_backend_cls

    def _get_transformers_backend_cls(self):
        if getattr(self.hf_config, "model_type", "") == "hy_v4_flash":
            return "TransformersMoEForCausalLM" if self.is_moe else "TransformersForCausalLM"
        return original_backend_cls(self)

    model_config_cls._get_transformers_backend_cls = _get_transformers_backend_cls
    original_uses_mrope = model_config_cls.uses_mrope.fget
    original_mrope_dims = model_config_cls.mrope_num_dims.fget

    def uses_mrope(self):
        if getattr(self.hf_config, "model_type", "") == "hy_v4_flash":
            return False
        return original_uses_mrope(self)

    def mrope_num_dims(self):
        if getattr(self.hf_config, "model_type", "") == "hy_v4_flash":
            return 0
        return original_mrope_dims(self)

    model_config_cls.uses_mrope = property(uses_mrope)
    model_config_cls.mrope_num_dims = property(mrope_num_dims)
    module._hy41_patched = True


def patch_arch_convertor(module):
    if getattr(module, "_hy41_patched", False):
        return
    from vllm.transformers_utils.model_arch_config_convertor import (
        MODEL_ARCH_CONFIG_CONVERTORS,
        ModelArchConfigConvertorBase,
    )

    class HYV4FlashModelArchConfigConvertor(ModelArchConfigConvertorBase):
        def __init__(self, hf_config, hf_text_config, revision=None):
            _flags(hf_config)
            _flags(hf_text_config)
            super().__init__(hf_config, hf_text_config, revision)

        def get_head_size(self):
            cfg = self.hf_text_config
            nope = getattr(cfg, "qk_nope_head_dim", None)
            rope = getattr(cfg, "qk_rope_head_dim", None)
            if nope is not None and rope is not None:
                return int(nope) + int(rope)
            return super().get_head_size()

        def get_total_num_kv_heads(self):
            cfg = self.hf_text_config
            value = getattr(cfg, "num_key_value_heads", None)
            if value is not None:
                return int(value)
            return self.get_total_num_attention_heads()

        def is_deepseek_mla(self):
            return False

    MODEL_ARCH_CONFIG_CONVERTORS["hy_v4_flash"] = HYV4FlashModelArchConfigConvertor
    try:
        import vllm.config.model as model_config

        model_config.MODEL_ARCH_CONFIG_CONVERTORS["hy_v4_flash"] = HYV4FlashModelArchConfigConvertor
    except Exception:
        pass
    module._hy41_patched = True


def _positions(positions):
    """Normalize vLLM positions to the shapes HYV4FlashTextModel expects."""
    if positions.ndim == 1:
        return positions[None, :], positions
    if positions.ndim == 2 and positions.shape[0] in (3, 4):
        return positions[:, None, :], positions[0]
    if positions.ndim == 2:
        return positions, positions[0]
    return positions, positions.reshape(positions.shape[0], -1)[0]


def _materialize_buffers(model):
    """Rebuild HY4.1-Flash buffers after meta-device construction."""
    from transformers.modeling_rope_utils import ROPE_INIT_FUNCTIONS

    with torch.device("cpu"):
        for sub in model.modules():
            name = type(sub).__name__
            if name == "HYV4FlashEngramEmbedding":
                sub._buffers["offsets"] = sub.head_offsets()
            elif name == "HYV4FlashEngramLayer":
                sub._buffers["head_vocab_sizes"] = torch.tensor(sub.config_head_vocab_sizes)
                size = int(sub.lookup_table.shape[0])
                sub._buffers["lookup_table"] = torch.arange(size, dtype=torch.int32)
                sub._buffers["hash_multipliers"] = sub.draw_hash_multipliers(size)
            elif name == "HYV4FlashTopkRouter":
                sub._buffers["e_score_correction_bias"] = torch.zeros(
                    sub.num_experts, dtype=torch.float32
                )
            elif name == "HYV4FlashRotaryEmbedding":
                for layer_type in sub.layer_types:
                    rope_type = sub.rope_type[layer_type]
                    init_fn = (
                        sub.compute_default_rope_parameters
                        if rope_type == "default"
                        else ROPE_INIT_FUNCTIONS[rope_type]
                    )
                    inv_freq, _ = init_fn(sub.config, layer_type=layer_type)
                    sub._buffers[f"{layer_type}_inv_freq"] = inv_freq
                    sub._buffers[f"{layer_type}_original_inv_freq"] = inv_freq.clone()


def patch_base(module):
    if getattr(module, "_hy41_patched", False):
        return
    base_mod = module
    hf_automodel = base_mod.AutoModel

    class _AutoModelProxy:
        @staticmethod
        def from_config(config=None, **kwargs):
            hy41 = config is not None and getattr(config, "model_type", "") in (
                "hy_v4_flash",
                "hy_v4_flash_text",
            )
            with torch.device("meta"):
                model = hf_automodel.from_config(config=config, **kwargs)
            if hy41:
                _materialize_buffers(model)
            return model

    base_mod.AutoModel = _AutoModelProxy
    base_cls = base_mod.Base

    original_init = base_cls.__init__
    original_mapper = base_cls._create_hf_to_vllm_mapper
    original_load_weights = base_cls.load_weights
    original_init_parameters = base_cls.init_parameters

    def __init__(self, *, vllm_config, prefix=""):
        self._hy41 = (
            getattr(vllm_config.model_config.hf_config, "model_type", "")
            == "hy_v4_flash"
        )
        original_init(self, vllm_config=vllm_config, prefix=prefix)

    def _create_hf_to_vllm_mapper(self):
        if getattr(self, "_hy41", False) and not getattr(self, "_hy41_prepared", False):
            hy41_vllm.prepare_model(
                self.model,
                self.model_config.dtype,
                self.device_config.device,
            )
            self.ignore_unexpected_prefixes.extend(
                [
                    "model.dfly_layers.",
                    "dfly_layers.",
                    "model.language_model.dfly_layers.",
                    "mtp.",
                    "model.mtp.",
                ]
            )
            lm_prefix = "language_model." if hasattr(self.model, "language_model") else ""
            self.model.tp_plan = hy41_vllm.convert_tp_plan(
                self.text_config, prefix=lm_prefix
            )
            self._hy41_prepared = True
        return original_mapper(self)

    def init_parameters(self, module, dtype=None):
        original_init_parameters(self, module, dtype=dtype)
        if getattr(self, "_hy41", False):
            target = self.device_config.device
            for child in module.modules():
                for name, buf in list(child._buffers.items()):
                    if buf is None:
                        continue
                    if buf.device.type == "meta":
                        raise ValueError(f"meta buffer remained: {name}")
                    if buf.device != target:
                        child._buffers[name] = buf.to(device=target)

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
        model_positions, text_positions = _positions(positions)
        if self._hy41:
            for key, value in hy41_vllm.engram_inputs_kwargs(
                self, input_ids, text_positions
            ).items():
                kwargs.setdefault(key, value)
        outputs = self.model(
            input_ids=input_ids,
            inputs_embeds=inputs_embeds,
            use_cache=False,
            position_ids=model_positions,
            return_dict=False,
            **self._output_aux_hidden_states_kwargs,
            **kwargs,
        )
        if isinstance(outputs, tuple):
            hidden_states = outputs[0]
        elif hasattr(outputs, "last_hidden_state"):
            hidden_states = outputs.last_hidden_state
        else:
            hidden_states = outputs[0]
        if hidden_states.ndim == 3:
            hidden_states = hidden_states[0]
        if not self.pp_group.is_last_rank:
            return base_mod.IntermediateTensors({"hidden_states": hidden_states})
        return hidden_states

    def load_weights(self, weights):
        loaded = original_load_weights(self, weights)
        if getattr(self, "_hy41", False):
            loaded_names = set(loaded) if loaded else set()
            missing = [
                name for name, _ in self.named_parameters() if name not in loaded_names
            ]
            if missing:
                raise ValueError(
                    f"HY4.1-Flash parameters not loaded from checkpoint: {missing[:8]}"
                )
            for module in self.model.modules():
                if type(module).__name__ == "HYV4FlashEngramLayer":
                    # Match Transformers' post-load init: draw hash multipliers from the
                    # loaded lookup-table vocabulary (not config.ple_lookup_table_size).
                    compressed_vocab_size = int(module.lookup_table.max().item()) + 1
                    module._buffers["hash_multipliers"] = module.draw_hash_multipliers(
                        compressed_vocab_size
                    ).to(module.lookup_table.device)
                if type(module).__name__ == "HYV4FlashAttention":
                    module.indexer = None
            torch.cuda.empty_cache()
        return loaded

    base_cls.__init__ = __init__
    base_cls._create_hf_to_vllm_mapper = _create_hf_to_vllm_mapper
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


def patch_transformers_models(module):
    global _MODELS_PATCHED
    if _MODELS_PATCHED:
        return
    from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS

    original = ALL_ATTENTION_FUNCTIONS.get("vllm")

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
        self_attn = getattr(module_, "attn", None)
        if self_attn is None:
            raise ValueError(f"{type(module_).__name__} has no vLLM attention instance")
        if type(module_).__name__ == "HYV4FlashAttention":
            s_aux = kwargs.get("s_aux")
            if s_aux is not None and not getattr(self_attn, "has_sink", False):
                raise ValueError("HYV4FlashAttention sinks were not attached to vLLM Attention")
            batch, heads, seq, depth = query.shape
            q = query.transpose(1, 2).reshape(batch * seq, -1)
            k = key.transpose(1, 2).reshape(batch * seq, -1)
            v = value.transpose(1, 2).reshape(batch * seq, -1)
            out = self_attn.forward(q, k, v)
            return out.view(batch, seq, heads, -1), None
        if original is None:
            raise ValueError("vllm attention interface not registered")
        return original(
            module_,
            query,
            key,
            value,
            attention_mask,
            scaling=scaling,
            attention_instances=attention_instances,
            **kwargs,
        )

    ALL_ATTENTION_FUNCTIONS["vllm"] = vllm_attention_forward
    _MODELS_PATCHED = True


def patch_hy_modeling(modeling):
    global _HY_MODELING_PATCHED
    if _HY_MODELING_PATCHED:
        return
    # Served prompts stay <= max_model_len=128: dense causal attention equals the
    # checkpoint's indexed-attention selection there, and sliding window (512) is
    # not reached. Masks/indexer are therefore bypassed on device.
    modeling.create_compression_mask = lambda **kw: None
    modeling.create_sliding_window_causal_mask = lambda **kw: None
    modeling.build_attention_mask_from_topk = lambda *a, **k: None
    modeling.HYV4FlashIndexer.forward = lambda self, *a, **k: None
    _HY_MODELING_PATCHED = True


def patch_completion_renderer(module):
    if getattr(module, "_hy41_patched", False):
        return
    renderer_cls = module.OnlineRenderer
    original = renderer_cls.render_completion

    async def render_completion(self, request, *, skip_mm_cache=False):
        model_config = getattr(self, "model_config", None)
        hf_config = getattr(model_config, "hf_config", None)
        if (
            getattr(hf_config, "model_type", "") == "hy_v4_flash"
            and isinstance(getattr(request, "prompt", None), str)
            and request.prompt
            and getattr(request, "prompt_embeds", None) is None
        ):
            rendered = self.renderer.tokenizer.apply_chat_template(
                [{"role": "user", "content": request.prompt}],
                add_generation_prompt=True,
                tokenize=False,
                reasoning_effort="no_think",
            )
            if hasattr(request, "model_copy"):
                request = request.model_copy(update={"prompt": rendered})
            else:
                request.prompt = rendered
        return await original(self, request, skip_mm_cache=skip_mm_cache)

    renderer_cls.render_completion = render_completion
    module._hy41_patched = True
