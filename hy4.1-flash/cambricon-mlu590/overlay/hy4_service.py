"""Minimal OpenAI-compatible HYV4 Flash service core for Cambricon MLU.

Every parameter, forward pass and sampling step (argmax / top-k / log-softmax) runs
on the MLU cards selected by ``--tensor-parallel-size``. The host only tokenizes
text, moves small metadata to build HTTP payloads and records progress.
"""

from __future__ import annotations

import os
import time

import torch

_MOVE_SKIP_KEYS = ("cache", "past_key_values", "past_key_value")


class RequestError(ValueError):
    """Client-side request problem that maps to an HTTP 400 response."""


def _log(message):
    print(f"[hy4-service] {message}", flush=True)


def _first_int(value):
    if isinstance(value, (list, tuple)):
        for item in value:
            if type(item) is int:
                return item
        return None
    return value if type(value) is int else None


def _move_value(value, target):
    if torch.is_tensor(value):
        return value.to(target)
    if isinstance(value, tuple):
        return tuple(_move_value(item, target) for item in value)
    if isinstance(value, list):
        return [_move_value(item, target) for item in value]
    if isinstance(value, dict):
        return {
            key: (item if key in _MOVE_SKIP_KEYS else _move_value(item, target))
            for key, item in value.items()
        }
    return value


def _move_module(module, target):
    for tensor in (*module.parameters(recurse=False), *module.buffers(recurse=False)):
        if tensor.device != target:
            tensor.data = tensor.data.to(target)
    for child in module.children():
        _move_module(child, target)


def _module_bytes(module):
    return sum(t.numel() * t.element_size() for t in (*module.parameters(), *module.buffers()))


def _balanced_cuts(layer_bytes, devices, extra):
    """Contiguous DP split of decoder layers minimising the maximum per-card bytes."""
    count = len(devices)
    total = len(layer_bytes)
    pref = [0]
    for size in layer_bytes:
        pref.append(pref[-1] + size)

    def card_cost(card, start, end):
        return pref[end] - pref[start] + extra.get(card, 0)

    import functools

    @functools.lru_cache(maxsize=None)
    def solve(start, card):
        if card == count - 1:
            return (card_cost(card, start, total), (start,))
        best = (float("inf"), None)
        for end in range(start + 1, total - (count - card - 1) + 1):
            rest, cuts = solve(end, card + 1)
            candidate = max(card_cost(card, start, end), rest)
            if candidate < best[0]:
                best = (candidate, (start,) + cuts)
        return best

    peak, cuts = solve(0, 0)
    bounds = list(cuts) + [total]
    return peak, bounds


def place_model_on_devices(model, devices):
    """Balanced contiguous pipeline placement across the selected MLU cards.

    Decoder layers are split by measured weight bytes (Engram layers are much
    larger than ordinary MoE layers). Inputs and keyword arguments are moved to
    each layer's card by forward pre-hooks; every parameter/buffer stays on a
    selected MLU device.
    """
    count = len(devices)
    body = getattr(model, "model", None)
    lang = getattr(body, "language_model", None) if body is not None else None
    if lang is None:
        lang = body if body is not None else model
    layers = getattr(lang, "layers", None)
    if layers is None or len(layers) == 0:
        raise RuntimeError("model has no decoder layer list to place")

    def make_hook(target):
        def pre_hook(module, args, kwargs):
            moved_args = tuple(_move_value(item, target) for item in args)
            moved_kwargs = {
                key: (item if key in _MOVE_SKIP_KEYS else _move_value(item, target))
                for key, item in kwargs.items()
            }
            return moved_args, moved_kwargs

        return pre_hook

    def move_and_hook(module, target):
        _move_module(module, target)
        module.register_forward_pre_hook(make_hook(target), with_kwargs=True)

    embed = getattr(lang, "embed_tokens", None)
    rotary = getattr(lang, "rotary_emb", None)
    vision = getattr(body, "vision_tower", None) if body is not None else None
    head_norm = getattr(lang, "norm", None)
    hc_head = getattr(lang, "hc_head", None)
    lm_head = getattr(model, "lm_head", None)

    extra = {0: 0, count - 1: 0}
    for module in (embed, rotary, vision):
        if module is not None:
            extra[0] += _module_bytes(module)
    for module in (head_norm, hc_head, lm_head):
        if module is not None:
            extra[count - 1] += _module_bytes(module)

    layer_bytes = [_module_bytes(layer) for layer in layers]
    peak, bounds = _balanced_cuts(layer_bytes, devices, extra)
    _log(
        "placement bytes(GB): "
        + ", ".join(
            f"card{c} layers {bounds[c]}-{bounds[c + 1] - 1} "
            f"{(sum(layer_bytes[bounds[c]:bounds[c + 1]]) + extra.get(c, 0)) / 1e9:.2f}"
            for c in range(count)
        )
        + f"; peak={peak / 1e9:.2f}GB"
    )
    for index, layer in enumerate(layers):
        target_card = next(c for c in range(count) if bounds[c] <= index < bounds[c + 1])
        move_and_hook(layer, devices[target_card])

    if embed is not None:
        move_and_hook(embed, devices[0])
    if rotary is not None:
        move_and_hook(rotary, devices[0])
    if vision is not None:
        _move_module(vision, devices[0])
    last = devices[-1]
    for module in (hc_head, head_norm, lm_head):
        if module is not None:
            move_and_hook(module, last)
    return devices


def verify_on_devices(model, devices):
    """Reject any parameter/buffer left off the selected MLU cards (no CPU offload)."""
    allowed = set(devices)
    bad_parameters = []
    bad_buffers = []
    bad_dtypes = []
    for name, parameter in model.named_parameters():
        if parameter.device not in allowed:
            bad_parameters.append(f"{name}@{parameter.device}")
        elif parameter.is_floating_point() and parameter.dtype not in (torch.bfloat16, torch.float32):
            bad_dtypes.append(f"{name}@{parameter.dtype}")
    for name, buffer in model.named_buffers():
        if buffer.device not in allowed:
            bad_buffers.append(f"{name}@{buffer.device}")
    if bad_parameters or bad_buffers:
        raise RuntimeError(
            "non-MLU tensors remain: "
            f"parameters={bad_parameters[:5]}({len(bad_parameters)}) "
            f"buffers={bad_buffers[:5]}({len(bad_buffers)})"
        )
    if bad_dtypes:
        raise RuntimeError(f"unsupported parameter dtypes: {bad_dtypes[:5]}({len(bad_dtypes)})")


def load_tokenizer(model_dir):
    from transformers import AutoTokenizer

    root = str(model_dir)
    tokenizer = AutoTokenizer.from_pretrained(
        root, local_files_only=True, trust_remote_code=False
    )
    if tokenizer.pad_token is None and tokenizer.eos_token is not None:
        tokenizer.pad_token = tokenizer.eos_token
    return tokenizer


def _device_log_softmax(logits):
    try:
        return torch.log_softmax(logits, dim=-1)
    except Exception:  # noqa: BLE001 - elementwise fallback stays on the device.
        max_value = torch.max(logits)
        shifted = logits - max_value
        log_sum = torch.log(torch.sum(torch.exp(shifted)))
        return shifted - log_sum


def _device_topk(logits, k):
    """Return (indices, values) on the host; every selection step runs on the device."""
    k = max(1, min(int(k), int(logits.shape[-1])))
    try:
        values, indices = torch.topk(logits, k)
        return [int(index) for index in indices.tolist()], [float(value) for value in values.tolist()]
    except Exception:  # noqa: BLE001 - iterative argmax fallback stays on the device.
        scores = logits.clone()
        indices = []
        values = []
        for _ in range(k):
            index = int(torch.argmax(scores).item())
            indices.append(index)
            values.append(float(scores[index].item()))
            scores[index] = float("-inf")
        return indices, values


def _token_text(tokenizer, token_id):
    """Return an OpenAI-style token string that maps back to ``token_id``.

    Prefer the decoded text (``" Paris"``) when the tokenizer round-trips it to
    the same id; otherwise fall back to the vocabulary token string (byte-level
    BPE forms such as ``"ĠParis"`` round-trip through ``convert_tokens_to_ids``).
    """
    token_id = int(token_id)
    decoded = None
    try:
        decoded = tokenizer.decode([token_id])
    except Exception:  # noqa: BLE001 - tokenizer without a decode view.
        decoded = None
    token = None
    try:
        token = tokenizer.convert_ids_to_tokens(token_id)
    except Exception:  # noqa: BLE001 - tokenizer without a fast token view.
        token = None
    candidates = []
    for value in (decoded, token):
        if isinstance(value, str) and value and value not in candidates:
            candidates.append(value)
    unknown = getattr(tokenizer, "unk_token_id", None)
    for value in candidates:
        try:
            if tokenizer.convert_tokens_to_ids(value) == token_id:
                return value
        except Exception:  # noqa: BLE001 - try the encode round-trip.
            continue
    for value in candidates:
        try:
            encoded = tokenizer.encode(value, add_special_tokens=False)
        except Exception:  # noqa: BLE001 - give up on this candidate.
            continue
        if encoded != [token_id]:
            continue
        try:
            looked = tokenizer.convert_tokens_to_ids(value)
        except Exception:  # noqa: BLE001 - absence of vocabulary lookup is fine.
            looked = None
        if looked is None or looked == unknown:
            return value
    if candidates:
        return candidates[0]
    return str(token_id)


def _dedupe_top(texts, values):
    seen = set()
    unique_texts = []
    unique_values = []
    for text, value in zip(texts, values):
        if text in seen:
            continue
        seen.add(text)
        unique_texts.append(text)
        unique_values.append(value)
    return unique_texts, unique_values


def _incremental_delta(full_text, previous_text):
    if full_text.startswith(previous_text):
        return full_text[len(previous_text):]
    common = 0
    limit = min(len(full_text), len(previous_text))
    while common < limit and full_text[common] == previous_text[common]:
        common += 1
    return full_text[common:]


def _usage(prompt_tokens, completion_tokens):
    return {
        "prompt_tokens": int(prompt_tokens),
        "completion_tokens": int(completion_tokens),
        "total_tokens": int(prompt_tokens) + int(completion_tokens),
    }


def _top_dict(texts, values):
    result = {}
    for text, value in zip(texts, values):
        if text in result:
            continue
        result[text] = value
    return result


def _step_logprobs(step):
    return {
        "tokens": [step["token_text"]],
        "token_logprobs": [step["logprob"]],
        "top_logprobs": [_top_dict(step["top_token_texts"] or [], step["top_logprobs"] or [])],
        "text_offset": [step["text_offset"]],
    }


def completion_payload(steps, model_id, completion_id, created, with_logprobs):
    last = steps[-1]
    choice = {
        "text": last["full_text"],
        "index": 0,
        "logprobs": None,
        "finish_reason": last["finish_reason"] or "length",
    }
    if with_logprobs:
        choice["logprobs"] = {
            "tokens": [step["token_text"] for step in steps],
            "token_logprobs": [step["logprob"] for step in steps],
            "top_logprobs": [
                _top_dict(step["top_token_texts"] or [], step["top_logprobs"] or []) for step in steps
            ],
            "text_offset": [step["text_offset"] for step in steps],
        }
    return {
        "id": completion_id,
        "object": "text_completion",
        "created": created,
        "model": model_id,
        "choices": [choice],
        "usage": _usage(last["prompt_tokens"], len(steps)),
    }


def stream_choice_event(step, model_id, completion_id, created, with_logprobs):
    return {
        "id": completion_id,
        "object": "text_completion",
        "created": created,
        "model": model_id,
        "choices": [
            {
                "text": step["text_delta"],
                "index": 0,
                "logprobs": _step_logprobs(step) if with_logprobs else None,
                "finish_reason": step["finish_reason"],
            }
        ],
    }


def stream_done_event(steps, model_id, completion_id, created):
    last = steps[-1]
    return {
        "id": completion_id,
        "object": "text_completion",
        "created": created,
        "model": model_id,
        "choices": [
            {
                "text": "",
                "index": 0,
                "logprobs": None,
                "finish_reason": last["finish_reason"] or "length",
            }
        ],
        "usage": _usage(last["prompt_tokens"], len(steps)),
    }


class HY4Service:
    """Loads the full HYV4 Flash checkpoint on the selected MLU cards and serves greedy completions."""

    def __init__(
        self,
        model_dir,
        *,
        dtype="bfloat16",
        max_model_len=2048,
        tensor_parallel_size=1,
        served_model_names=None,
    ):
        self.model_dir = str(model_dir)
        self.dtype_name = str(dtype)
        self.max_model_len = int(max_model_len) if max_model_len else None
        self.tensor_parallel_size = int(tensor_parallel_size) if tensor_parallel_size else 1
        self.served_model_names = list(served_model_names or [])
        self.model = None
        self.tokenizer = None
        self.config = None
        self.devices = []
        self.eos_token_id = None
        self.load_seconds = None

    def load(self):
        import torch_mlu  # noqa: F401 - registers the mlu device backend.

        if not torch.mlu.is_available():
            raise RuntimeError("MLU device is not available")
        available = int(torch.mlu.device_count())
        if available < self.tensor_parallel_size:
            raise RuntimeError(
                f"requested tensor_parallel_size={self.tensor_parallel_size} "
                f"but only {available} MLU devices are visible"
            )
        if self.dtype_name.lower() not in ("bfloat16", "bf16", "auto"):
            raise ValueError(f"HYV4 Flash MLU service requires bfloat16, got {self.dtype_name!r}")

        import hy4_mlu_patches

        hy4_mlu_patches.apply()

        from transformers import AutoConfig, HYV4FlashForConditionalGeneration

        started = time.time()
        config = AutoConfig.from_pretrained(
            self.model_dir, local_files_only=True, trust_remote_code=False
        )
        tokenizer = load_tokenizer(self.model_dir)
        _log(
            f"config={type(config).__name__} model_type={getattr(config, 'model_type', None)} "
            f"model_class=HYV4FlashForConditionalGeneration"
        )
        model, loading_info = HYV4FlashForConditionalGeneration.from_pretrained(
            self.model_dir,
            config=config,
            dtype=torch.bfloat16,
            attn_implementation="eager",
            local_files_only=True,
            low_cpu_mem_usage=True,
            output_loading_info=True,
        )
        missing = list(loading_info.get("missing_keys", ()))
        unexpected = list(loading_info.get("unexpected_keys", ()))
        mismatched = list(loading_info.get("mismatched_keys", ()))
        _log(
            f"weight loading: missing={len(missing)} unexpected={len(unexpected)} "
            f"mismatched={len(mismatched)} error_msgs={len(loading_info.get('error_msgs', ()))}"
        )
        if missing or mismatched or loading_info.get("error_msgs"):
            raise RuntimeError(
                f"checkpoint load incomplete: missing={missing[:5]} "
                f"mismatched={mismatched[:5]} errors={list(loading_info.get('error_msgs', ()))[:3]}"
            )
        model.train(False)
        devices = [torch.device(f"mlu:{index}") for index in range(self.tensor_parallel_size)]
        place_model_on_devices(model, devices)
        verify_on_devices(model, devices)

        self.model = model
        self.tokenizer = tokenizer
        self.config = config
        self.devices = devices
        self.eos_token_id = _first_int(getattr(tokenizer, "eos_token_id", None))
        if self.eos_token_id is None:
            self.eos_token_id = _first_int(getattr(config, "eos_token_id", None))
        self.load_seconds = time.time() - started
        total_params = sum(parameter.numel() for parameter in model.parameters())
        _log(
            f"loaded on {[str(device) for device in devices]} in {self.load_seconds:.1f}s; "
            f"params={total_params / 1e9:.2f}B; eos={self.eos_token_id}"
        )
        try:
            memory = ", ".join(
                f"{device}={torch.mlu.memory_allocated(device) / 1e9:.1f}GB" for device in devices
            )
            _log(f"device memory allocated: {memory}")
        except Exception:  # noqa: BLE001 - memory reporting is optional evidence.
            pass
        return self

    def render_prompt(self, prompt):
        """Render a text prompt with the checkpoint chat template (no_think mode)."""
        messages = [{"role": "user", "content": prompt}]
        return self.tokenizer.apply_chat_template(
            messages,
            add_generation_prompt=True,
            tokenize=False,
            reasoning_effort="no_think",
        )

    def _encode_prompt(self, prompt):
        device = self.devices[0]
        if isinstance(prompt, str):
            if not prompt:
                raise RequestError("prompt must not be empty")
            rendered = self.render_prompt(prompt)
            encoded = self.tokenizer(rendered, return_tensors="pt")
            input_ids = encoded["input_ids"].to(device)
            attention_mask = encoded.get("attention_mask")
            if attention_mask is None:
                attention_mask = torch.ones_like(input_ids)
            else:
                attention_mask = attention_mask.to(device)
            return input_ids, attention_mask
        if isinstance(prompt, list) and prompt and all(type(item) is int for item in prompt):
            input_ids = torch.tensor([prompt], dtype=torch.long, device=device)
            return input_ids, torch.ones_like(input_ids)
        raise RequestError("prompt must be a nonempty string or a list of token ids")

    def iter_generate(self, prompt, max_tokens, logprobs=None, ignore_eos=False):
        if self.model is None:
            raise RuntimeError("model is not loaded")
        if type(max_tokens) is not int or max_tokens < 1:
            raise RequestError("max_tokens must be a positive integer")
        top_k = 0
        if logprobs is not None:
            if type(logprobs) is not int or logprobs < 0:
                raise RequestError("logprobs must be a non-negative integer")
            top_k = min(logprobs, 20)

        encoded_ids, _ = self._encode_prompt(prompt)
        prompt_ids = encoded_ids[0].tolist()
        if not prompt_ids:
            raise RequestError("prompt produced no tokens")
        if self.max_model_len is not None and len(prompt_ids) + max_tokens > self.max_model_len:
            raise RequestError(
                f"prompt ({len(prompt_ids)} tokens) + max_tokens ({max_tokens}) exceeds "
                f"max_model_len ({self.max_model_len})"
            )
        return self._generate_steps(prompt_ids, max_tokens, top_k, ignore_eos)

    def _generate_steps(self, prompt_ids, max_tokens, top_k, ignore_eos):
        device = self.devices[0]
        sequence = list(prompt_ids)
        generated = []
        previous_text = ""
        for step in range(max_tokens):
            input_tensor = torch.tensor([sequence], dtype=torch.long, device=device)
            mask_tensor = torch.ones((1, len(sequence)), dtype=torch.long, device=device)
            with torch.no_grad():
                output = self.model(
                    input_ids=input_tensor,
                    attention_mask=mask_tensor,
                    use_cache=False,
                    logits_to_keep=1,
                )
            logits = output.logits[0, -1].to(torch.float32)
            token_logprob = None
            top_token_texts = None
            top_logprobs = None
            if top_k > 0:
                log_probs = _device_log_softmax(logits)
                top_ids, top_values = _device_topk(log_probs, top_k)
                chosen_id = int(top_ids[0])
                token_logprob = float(top_values[0])
                texts = [_token_text(self.tokenizer, token_id) for token_id in top_ids]
                top_token_texts, top_logprobs = _dedupe_top(texts, [float(v) for v in top_values])
            else:
                chosen_id = int(torch.argmax(logits).item())

            generated.append(chosen_id)
            sequence.append(chosen_id)
            full_text = self.tokenizer.decode(generated, skip_special_tokens=True)
            delta = _incremental_delta(full_text, previous_text)
            text_offset = len(previous_text)
            previous_text = full_text

            finish_reason = None
            if not ignore_eos and self.eos_token_id is not None and chosen_id == self.eos_token_id:
                finish_reason = "stop"
            elif step == max_tokens - 1:
                finish_reason = "length"
            record = {
                "token_id": chosen_id,
                "token_text": _token_text(self.tokenizer, chosen_id),
                "text_delta": delta,
                "full_text": full_text,
                "text_offset": text_offset,
                "logprob": token_logprob,
                "top_token_texts": top_token_texts,
                "top_logprobs": top_logprobs,
                "finish_reason": finish_reason,
                "prompt_tokens": len(prompt_ids),
            }
            yield record
            if finish_reason == "stop":
                break

    def generate(self, prompt, max_tokens, logprobs=None, ignore_eos=False):
        steps = list(self.iter_generate(prompt, max_tokens, logprobs=logprobs, ignore_eos=ignore_eos))
        if not steps:
            raise RequestError("generation produced no tokens")
        return steps
