# 沐曦 C500 — vLLM 0.30 + Transformers 后端 + 4 文件 overlay

## 结论

完整 BF16 Hy4.1-Flash（141 文件 / 132 shards，含 27 层视觉塔）在 8×沐曦 C500（64 GB）上通过
厂商 `vllm-metax` 0.30.0 的 vLLM Transformers modeling backend（`TransformersMoEForCausalLM`）
加载并服务，TP=8，`--enforce-eager`、`--max-model-len 128`、`TRITON_ATTN`。

- 目标服务验收：`qualified`，6/6 gate 通过（health / ready / models / completion / SSE / reference_agreement）。
- 独立 CPU FP32 参考（同一 checkpoint、chat template `reasoning_effort=no_think`）：
  - `What is the capital of France? Reply with only the city name.` → `Paris`（首 token 贪心前缀 1，top-5 5/5）
  - `What is the largest planet in our solar system? Reply with only the planet name.` → `Jupiter`（前缀 2，top-5 5/5）
- 服务启动耗时 215.4 s（`target-result.json`）。加载显存约 53.1 GiB/卡；模型计算全部在 MetaX 卡上，
  无 CPU 回退/卸载（`container_cpu_fallback=false`）。

同一镜像上还验证过一条 **PyTorch eager** 路径（无 HTTP 服务），见文末 `pytorch-eager/`。

## 基础镜像与派生

- 基础镜像（固定 SWR 摘要）：
  `swr.cn-north-1.myhuaweicloud.com/tuner-ref/metax-vllm@sha256:326a0ba09611a39b4f342e54fc6dd3f4a8340038ca250ef89c3f12b4acbdadeb`
  （原始来源 `cr.metax-tech.com/public-ai-release/maca/vllm-metax:0.30.0-maca.ai3.9.0.1010-torch2.10-py312-ubuntu24.04-amd64`；
  vLLM 0.30.0，torch 2.10.0+metax3.9.0.8，Python 3.12.11，MACA 3.9.0.8）
- `Dockerfile` 在该镜像上安装上游 **transformers PR #50903**（commit
  `aac86b4686cb8d29465a21ff9fb40c3c08b82098`，版本 5.28.0.dev0）：构建时用 `ADD` 从
  `https://codeload.github.com/huggingface/transformers/tar.gz/aac86b4686cb8d29465a21ff9fb40c3c08b82098`
  下载源码包（20 MB），先校验 SHA-256
  `90ab0e15bb95caf270390e4912ff14a8c419edd0dc20e015e5456796bfa69104` 再解包安装（源码包不入库），
  并设 `USE_HUB_KERNELS=NO`。构建机需能访问 GitHub；必要时 `docker build --network host`。
- 派生镜像名 `tuner-hy41-flash-metax:tf-pr50903`，实跑本地 ID
  `sha256:faaad75b9a6d286279fb96b1075a397dae79fbd00738f1561beb071963a98bca`（`launch.json`）。

```bash
docker build -t tuner-hy41-flash-metax:tf-pr50903 metax-c500/
```

## 容器内改动清单（`overlay/`）

通过只读挂载 `-v overlay:/overlay:ro -e PYTHONPATH=/overlay` 生效，`sitecustomize.py` 自动加载。
所有补丁均通过 import hook 在运行时挂接，不修改镜像内源码。

### `sitecustomize.py`（18 行）
设置 `USE_HUB_KERNELS=NO`、`VLLM_MLA_DISABLE=1`、`VLLM_WORKER_MULTIPROC_METHOD=spawn`，
并注册 `RegistrationFinder` 对指定 vLLM/transformers 模块按导入顺序打补丁。

### `hy41_register.py`（91 行）
`sys.meta_path` finder：在 `transformers.modeling_utils`、`vllm.transformers_utils.config`、
`vllm.config.model`、`vllm.transformers_utils.model_arch_config_convertor`、
`vllm.model_executor.models.transformers.base`、`vllm.model_executor.models.transformers.moe`、
`vllm.model_executor.models.transformers`、`vllm.renderers.online_renderer`、
`transformers.models.hy_v4_flash.modeling_hy_v4_flash` 导入后调用对应 hook。

### `hy41_runtime.py`（416 行）
- **异构 per-layer 配置**：`patch_transformers_config` / `patch_model_config` 为 `hy_v4_flash` 允许
  per-layer 属性访问（`allow_global_per_layer_attribute_access=True`），强制 backend 类为
  `TransformersMoEForCausalLM`，关闭 M-RoPE 检测（按文本位置运行）。
- **arch config convertor**：`HYV4FlashModelArchConfigConvertor` — 按层读取
  `num_attention_heads`/`num_key_value_heads`（32 或 SWA 64），head size 取
  `qk_nope_head_dim + qk_rope_head_dim = 256`，不走 DeepSeek MLA 路径。
- **meta 构造后 buffer 物化**：`_materialize_buffers` 在 meta 设备构造完整 `HYV4FlashModel` 后，重建
  Engram `offsets` / `head_vocab_sizes` / `lookup_table` / `hash_multipliers`、router
  `e_score_correction_bias`、RoPE `*_inv_freq` / `*_original_inv_freq`。
- **权重加载与校验**：`_AutoModelProxy` 加载完整模型（文本主干 + 441 个 `vit.*` 视觉塔张量），只忽略
  `dfly`/`mtp` 草稿前缀；`load_weights` 后断言 `named_parameters()` 全部收到权重，然后按 Transformers
  `from_pretrained` 语义用**已加载的** `lookup_table.max()+1`（92620，而非 config 的
  `ple_lookup_table_size=120818`）重绘 `hash_multipliers`；并移除文本注意力层的 `indexer`。
- **文本注意力与短上下文**：`patch_transformers_models` 把 Q/K/V 展平为 token 行交给绑定了 sink 的
  vLLM `Attention`（TRITON_ATTN）。`patch_hy_modeling` 在 `max_model_len=128`（< `index_topk=2048`、
  < `sliding_window=512`）下旁路 compression mask / sliding-window mask / indexer（此范围等价稠密因果注意力）。
- **chat template**：`patch_completion_renderer` 在 `OnlineRenderer.render_completion` 中对纯文本 prompt
  套用 checkpoint chat template（`reasoning_effort="no_think"`，`add_generation_prompt=True`）。

### `hy41_vllm.py`（218 行）
- `ShardedEngramEmbedding`：4 张 Engram 表（~1.65e8×96）按行 TP 分片，前向在设备上
  `tensor_model_parallel_all_reduce` 合并。
- `ShardedLatentExperts`：每层 512 个 LatentMoE 路由专家按 expert id TP 分片（每卡 64 个），
  以 BF16 `torch.bmm` 计算本 rank 贡献并 all-reduce。
- `prepare_model`：将 `nn.RMSNorm(eps=None)` 显式设为 PyTorch `F.rms_norm` 的 float32 epsilon
  `1.1920928955078125e-07`（避免 vLLM RMSNorm fuser 用 bf16 eps）；替换 Engram/专家模块。
- `convert_tp_plan`：给 `text_config.base_model_tp_plan` 模式加 `language_model.` 前缀（完整模型），
  不支持样式映射为 `replicate`。
- `engram_inputs_kwargs`：在设备上维护每位置 token 历史，生成 PLE n-gram 的 `ple_input_ids`/`ple_mask`。

## 启动

```bash
docker run --rm --name hy41-vllm \
  --runtime runc --device /dev/dri --device /dev/mxcd --shm-size 32g --network host \
  -v <model-dir>:/model:ro -v "$PWD/overlay":/overlay:ro \
  -e PYTHONPATH=/overlay -e USE_HUB_KERNELS=NO -e HF_HUB_OFFLINE=1 -e TRANSFORMERS_OFFLINE=1 \
  -e HF_HOME=/tmp/hf -e VLLM_CACHE_ROOT=/tmp/vllm -e OMP_NUM_THREADS=8 \
  -e MACA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 \
  --entrypoint /opt/conda/bin/python tuner-hy41-flash-metax:tf-pr50903 \
  -m vllm.entrypoints.openai.api_server \
  --model /model --served-model-name hy41-flash --host 127.0.0.1 --port 24690 \
  --trust-remote-code --dtype bfloat16 --enforce-eager --max-model-len 128 \
  --tensor-parallel-size 8 --model-impl transformers --attention-backend TRITON_ATTN \
  --distributed-executor-backend mp --gpu-memory-utilization 0.9 \
  --no-enable-prefix-caching --max-num-batched-tokens 128 --max-num-seqs 1
```

完整参数以 `launch.json` 为准。请求示例：

```bash
curl -s http://127.0.0.1:24690/v1/completions -H 'Content-Type: application/json' \
  -d '{"model":"hy41-flash","prompt":"What is the capital of France? Reply with only the city name.","max_tokens":8,"temperature":0,"logprobs":5}'
```

## 限制

- 仅验证 8×C500、TP=8、BF16、`max_model_len=128`、`max-num-seqs 1`。`ShardedEngramEmbedding` /
  `ShardedLatentExperts` 要求 512 个路由专家可被 TP 整除。
- 视觉塔权重已加载并驻留设备（+0.7–0.9 GiB/卡），但文本请求不执行视觉前向；图片/视频输入未验证。
- 索引注意力旁路依赖 `max_model_len=128`，**不要**在更大上下文下直接复用而不重新验证。
- DFly2.1 草稿权重文件被校验但在文本路径忽略。

## `pytorch-eager/`

同一派生镜像上的 PyTorch eager 路径（42 层文本主干按层切到 8 卡，视觉塔/embedding/norm/lm_head 在卡 0；
无 HTTP 服务）。门禁 `model_device_and_dtype` / `reference_agreement` / `autoregressive_generation`
通过，2 条 prompt × 3 token 与 CPU FP32 参考逐 token 一致、top-5 5/5。
使用与上级共用同一个 `Dockerfile`（构建上下文为 `metax-c500/`，`docker build -f Dockerfile -t tuner-hy41-flash-metax:tf-pr50903 .`）。

## 文件

| 文件 | 说明 |
|---|---|
| `overlay/` | 见上（4 个 Python 文件，743 行） |
| `Dockerfile` | 派生镜像构建（构建时下载并校验 transformers PR #50903 源码包） |
| `launch.json` / `spec.json` / `request.json` / `dependencies.json` / `model-files.json` | 启动与冻结规格、141 文件 SHA-256 |
| `reference-result.json` / `target-result.json` / `result.json` | 参考、目标验收原始结果、根结果 |
| `LICENSE.transformers` | 上游 transformers 的 Apache-2.0 许可（随源码快照） |
| `pytorch-eager/` | eager 路径元数据与结果 |
