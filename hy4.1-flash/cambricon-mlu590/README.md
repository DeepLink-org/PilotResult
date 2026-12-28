# 寒武纪 MLU590 — installed-stack overlay + eager 服务 + OpenAI API shim

## 结论

完整 BF16 Hy4.1-Flash（151 文件 / 132 shards，1968 张量）在 8×MLU590-M9D（80 GiB）上以
**transformers PR #50903 的 `HYV4FlashForConditionalGeneration` eager 执行** + 自带 OpenAI 兼容
服务跑通。**该平台没有可用的 vLLM wheel**：`vllm.entrypoints.openai.api_server` 是由 overlay 提供的
最小 WSGI shim，模型前向/采样全部由 `hy4_service.py` 在 MLU 卡上执行。

- 目标服务验收：`qualified`，6/6 gate 通过；服务启动 114.2 s。
- 结果：`What is the capital of France? Reply with only the city name.` → `Paris`（`common_prefix=1`，
  top-5 4/5）；流式 `What is the largest planet in our solar system? Reply with only the planet name.`
  → `Jupiter`（`common_prefix=2`，top-5 4/5）。
- 模型按层均衡切到 8 卡（峰值 61.84 GB/卡，每卡 41.3–61.8 GB）；`ENABLE_FALLBACK_TO_CPU=0`、
  `ENABLE_MLU_FAIL_FALLBACK=0`，无 CPU 回退/卸载；Engram 表 63.5B 参数常驻设备（不使用原生 Engram
  CPU offload）。

## 基础镜像与派生

- 基础镜像：`swr.cn-north-1.myhuaweicloud.com/tuner-ref/cambricon-pytorch@sha256:ddf2c9396b5e697c0151e6918a0f04fbdf7f3f4bf3a759978cb7b59fe623aeea`
  （Cambricon 官方 PyTorch SDK 镜像）。
- `Dockerfile`：置空 `ENTRYPOINT []`（厂商 entrypoint 在只读容器里写 `/etc/motd` 会失败）；安装独立
  CPython 3.12.16（transformers PR #50903 要求 ≥3.11，基础镜像只有 3.10）；安装 CPU torch 2.6.0
  并从 `/torch/src/torch_mlu` 源码构建 `torch_mlu 1.26.1`；安装 transformers PR #50903
  （`aac86b4686cb8d29465a21ff9fb40c3c08b82098`，5.28.0.dev0）；`USE_HUB_KERNELS=NO`。
- 派生镜像 `tuner-hy41-mlu-py312:tf-pr50903`。

```bash
docker build -t tuner-hy41-mlu-py312:tf-pr50903 cambricon-mlu590/
```

## 容器内改动清单（`overlay/`）

只读挂载到 `/overlay`，`PYTHONPATH=/overlay`。`sitecustomize.py` 仅在 `torch.mlu.is_available()`
时生效（CPU 参考容器不受影响），关闭 TF32，应用 `hy4_mlu_patches.apply()`。

### `hy4_mlu_patches.py`（149 行，MLU 算子兼容）
- `remainder_int64`：MLU 上 int64 `torch.remainder` 不精确——用高位分肢 + int32 逐段取模实现精确
  floor remainder（用于 Engram n-gram 哈希）。
- `searchsorted_right`：以广播比较求和实现 `searchsorted`（压缩索引选择用）。
- `_select_compression_indices`：重写稀疏注意力压缩组选择（按 group 排序取 top-k，改为设备上向量化）。
- `_hash_ngrams`：Engram n-gram 哈希在设备上以 int64 精确取模实现。
- `_experts_forward`：512 路由专家的 dense batching（`torch.bmm` 一次算全部专家，scatter 权重）。
- `e4m3fn_round` / `_fp8_round_trip`：在设备上显式做 E4M3 有限值舍入往返（MLU 无原生 fp8 cast）。

### `hy4_service.py`（603 行，eager 服务核心）
- `place_model_on_devices`：按层权重字节数做均衡连续切分（动态规划 `_balanced_cuts`），将 42 层文本
  解码器均匀放到 8 张 MLU 卡，并给模块装前向 hook 搬移激活；`verify_on_devices` 断言所有参数/缓冲
  在所选设备上。
- `HY4Service`：加载 tokenizer、渲染 checkpoint chat template（`reasoning_effort=no_think`）、
  prefill + 逐步 decode；log-softmax、top-k、贪心选择均在设备上做（`_device_log_softmax` /
  `_device_topk`）。
- 组装 OpenAI `/v1/completions` 响应（含 `logprobs`、SSE 增量与 `[DONE]`）。

### `vllm/`（最小 shim，363 行）
- `vllm/entrypoints/openai/api_server.py`：WSGI 实现 `GET /health`、`GET /v1/models`、
  `POST /v1/completions`（普通 + SSE），供 Port 适配器用标准命令行启动。**不是 vLLM 引擎**。
- `vllm/__init__.py`、`vllm/entrypoints/__init__.py`、`vllm/entrypoints/openai/__init__.py` 为空包占位。

## 启动

```bash
docker run --rm --name hy41-mlu \
  --runtime runc --device /dev/cambricon_ctl \
  --device /dev/cambricon_dev0 --device /dev/cambricon_ipcm0 ... （0..7 共 16 个节点）\
  --shm-size 32g --network host \
  -v <model-dir>:/model:ro -v "$PWD/overlay":/overlay:ro \
  -e PYTHONPATH=/overlay -e HF_HUB_OFFLINE=1 -e TRANSFORMERS_OFFLINE=1 -e HF_HOME=/tmp/hf \
  -e ENABLE_FALLBACK_TO_CPU=0 -e ENABLE_MLU_FAIL_FALLBACK=0 -e OMP_NUM_THREADS=8 \
  -e MLU_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 \
  --entrypoint python3 tuner-hy41-mlu-py312:tf-pr50903 \
  -m vllm.entrypoints.openai.api_server \
  --model /model --served-model-name hy4-1-flash --host 127.0.0.1 --port 28245 \
  --trust-remote-code --dtype bfloat16 --enforce-eager --max-model-len 128 \
  --tensor-parallel-size 8
```

完整挂载/设备见 `launch.json` 与 `request.json`；`--tensor-parallel-size` 用于确定切分卡数。
请求示例：

```bash
curl -s http://127.0.0.1:28245/v1/completions -H 'Content-Type: application/json' \
  -d '{"model":"hy4-1-flash","prompt":"What is the capital of France? Reply with only the city name.","max_tokens":8,"temperature":0,"logprobs":5}'
```

## 限制

- 仅验收两条文本 completion / 流式请求（`Paris`、`Jupiter`）；不覆盖图像/视频、DFly2.1 投机解码、
  长上下文（`max-model-len 128`）或通用 logit 等价。
- 服务不是 vLLM：任何依赖 vLLM 调度/量化/连续批处理的特性都不可用；并发未验证。
- 每卡显存峰值 61.84 GB，仅适配 8×80 GiB MLU590；换卡数/精度需重新切分与复测。
- 完整主模型（含视觉塔）常驻 MLU；文本请求不跑视觉前向。

## 文件

| 文件 | 说明 |
|---|---|
| `overlay/` | 见上（`hy4_mlu_patches.py`、`hy4_service.py`、`vllm/` shim、`sitecustomize.py`） |
| `Dockerfile` / `image/transformers-pr50903/README.md` | 派生镜像构建与 PR 来源说明 |
| `launch.json` / `spec.json` / `request.json` / `dependencies.json` / `model-files.json` | 启动规格与 151 文件 SHA-256 |
| `reference-result.json` / `target-result.json` / `result.json` | 冻结 CPU 参考与验收原始结果 |
| `LICENSE.transformers` | Apache-2.0（transformers 派生） |
