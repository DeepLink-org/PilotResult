# PPU ZW810E — vLLM 0.34 PPU + vllm_sail + 69 文件 overlay

## 结论

完整 BF16 Hy4.1-Flash（132 shards / 151 文件）在 8×PPU ZW810E 上通过 vLLM 0.34.0 PPU +
`vllm_sail 0.34.0` 启动 OpenAI 兼容服务，TP=8、`--enforce-eager`、`max_model_len=4096`、
`--max-num-batched-tokens 512`、`--gpu-memory-utilization 0.90`，并带唯一原生 Engram 主机侧配置
`--engram-config '{"cpu_offload":true}'`。

- 目标服务验收：`qualified`，6/6 gate 通过；服务启动 275.9 s。
- 与独立 CPU FP32 参考（同一完整原始权重、`use_cache=False` 贪心 8 token）对照：
  - `Q: The capital of France is` → ` Paris, and the capital of Germany is`（贪心 8/8 一致，top-5 5/5）
  - `Q: The largest planet in our solar system is` → ` Jupiter, with a mass of 1`（贪心 8/8 一致，top-5 5/5）
- 除冻结的原生 Engram CPU offload（Engram 表主机存储/哈希/查表/反量化）外，全部前向、注意力/IndexPool、
  专家、归约、采样在 PPU 设备执行；`container_cpu_fallback=false`、`privileged=false`。
- PPU 容量：单节点 TP=8 峰值 56,338,634,129 B，预算 92,408,905,728 B；可选 PP=2 但实跑用 PP=1。

## 基础镜像与派生

- 基础镜像（固定 SWR 摘要）：
  `swr.cn-north-1.myhuaweicloud.com/tuner-ref/ppu-llm@sha256:c152a364848383beb297702d9a47fb01849f5f20abaa407372ad9e3ce6d4d39b`
  （原始 `egslingjun-registry.cn-wulanchabu.cr.aliyuncs.com/egslingjun-tmp/sglang@sha256:c152a364...`，
  厂商官方 PPU SGLang 镜像，PPU SDK 2.2.1）。
- `Dockerfile` 在基础镜像上安装：
  - `vllm==0.34.0+v0.1.0.ppu2.2.1`、`vllm_sail==0.34.0+ppu2.2.1` 及固定版本依赖；
  - transformers PR #50903 源码（构建时从 GitHub 下载 `aac86b4686cb8d29465a21ff9fb40c3c08b82098`
    源码包，校验 SHA-256 `90ab0e15bb95caf270390e4912ff14a8c419edd0dc20e015e5456796bfa69104`，版本 5.28.0.dev0；
    源码包不入库）；
  - 把 `overlay/vllm/` 的 69 个文件直接覆盖到 `/usr/local/lib/python3.12/site-packages/vllm/`。
- 派生镜像 `ppu-hy41-vllm034-final:latest`（实跑本地 ID `sha256:25ab154f627041370f7eff25702a33092f61ef2f796d0267d587509698e6fe0f`）。

```bash
docker build --network host -t ppu-hy41-vllm034-final:latest -f ppu-zw810e/Dockerfile ppu-zw810e/
```

## 容器内改动清单（`overlay/vllm/`，69 文件）

与其它平台"运行时 overlay"不同，PPU 的 overlay 在构建镜像时写入 site-packages。组成：

| 路径 | 内容 |
|---|---|
| `models/hy_v4_flash/`（49 文件） | vLLM 0.34 的 HYV4Flash 模型实现：`common/`（model、engram、engram_ops、indexpool_cache、vl_model、vision、mrope、sinks、sequence_parallel、dfly_*）、`nvidia/`（attention、moe、swa、compressed_indexer、indexpool_ops、indexpool_prepare、model）、`amd/`（ROCm 对应实现）、`configs.py`、`dfly_config.py` |
| `models/hy_v4/`（20 文件） | HYV4 系列共用基类/权重工具/DFly 配置与 nvidia/amd 子模块 |
| `models/common/ops/fused_allreduce_rms_norm.py` | 融合 allreduce+RMSNorm（PPU 路径适配） |
| `config/{vllm,engram,model}.py` | 模型/Engram 配置注册（`HYV4FlashForCausalLM`、`HYV4FlashVLForConditionalGeneration` 的 `engram_layer_ids` 映射；`--engram-config` 解析） |
| `renderers/hy_v4.py`、`renderers/registry.py` | chat/提示词渲染，注册 `hy_v4_flash` renderer |
| `transformers_utils/`（6 文件） | `config.py`、`configs/hy_v4.py`、`processors/hy_v4.py`、`model_arch_config_convertor.py` 等注册与 arch 配置转换 |
| `multimodal/processing/`（3 文件） | HYV4 多模态 processor 接入（processor.py、video_kwargs.py、inputs.py） |
| `tokenizers/registry.py` | tokenizer 注册 |
| `model_executor/models/registry.py`、`model_executor/model_loader/__init__.py`、`model_executor/layers/{sparse_attn_indexer.py,quantization/dequant_linear.py}` | 模型/加载器/量化层接口回填 |
| `_custom_ops.py` | `hy_v4_ihc_boundary_supported` 返回 False、`hy_v4_ihc_boundary` 抛错（PPU 走 eager iHC 边界路径） |

### PPU 专有适配点

- **E4M3 位打包**：`models/hy_v4_flash/nvidia/indexpool_ops.py` 的 `_f32_to_e4m3fn_bytes` —
  PPU Triton target 报 capability 8.0 导致 Triton 禁用 `fp8e4nv` cast（硬件实际支持 E4M3），改为
  FP32→E4M3FN 的 RNE 位打包（含 subnormal、clamp 448）。
- **IndexPool 评分回退**：`models/hy_v4_flash/nvidia/compressed_indexer.py` 的 `_ppu_indexpool_logits` —
  PPU 810E 无浮点 FP8 MMA，改用设备 PyTorch 分页 MQA 评分（只 gather 当前 chunk 引用的 cache page，
  不物化整组缓存）；`current_platform.is_ppu()` 分支。
- **注意力能力**：`models/hy_v4_flash/nvidia/attention.py` 中的 `current_platform.is_ppu()` 判断
  （如 KV cache dtype 校验）。
- **iHC**：`_custom_ops.py` 让 `hy_v4_ihc_boundary_supported()` 返回 False，走 eager 边界路径。

## 启动

```bash
docker run --rm --pull=never --runtime runc --network host --privileged --shm-size 32g \
  -e PPU_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 -e CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 \
  -e OMP_NUM_THREADS=12 -e OPENBLAS_NUM_THREADS=1 -e MKL_NUM_THREADS=1 \
  -e TOKENIZERS_PARALLELISM=false -e RAYON_NUM_THREADS=1 -e VLLM_USE_FLASHINFER_SAMPLER=0 \
  -e HF_HUB_OFFLINE=1 -e TRANSFORMERS_OFFLINE=1 -e HF_HOME=/tmp/hf -e GLOO_SOCKET_IFNAME=lo \
  -e TP_SOCKET_IFNAME=lo -e VLLM_HOST_IP=127.0.0.1 -e MASTER_ADDR=127.0.0.1 \
  -e TRITON_CACHE_DIR=/tmp/triton_cache -e TORCHINDUCTOR_CACHE_DIR=/tmp/torchinductor \
  -e TORCH_EXTENSIONS_DIR=/tmp/torch_ext -e VLLM_CACHE_ROOT=/tmp/vllm \
  -v <model-dir>:/model:ro \
  --entrypoint /usr/local/bin/python3 ppu-hy41-vllm034-final:latest \
  -m vllm.entrypoints.openai.api_server \
  --model /model --served-model-name hy41-flash --host 127.0.0.1 --port 24960 \
  --trust-remote-code --dtype bfloat16 --enforce-eager --max-model-len 4096 \
  --tensor-parallel-size 8 --max-num-batched-tokens 512 \
  --gpu-memory-utilization 0.90 --no-enable-prefix-caching \
  --engram-config '{"cpu_offload":true}'
```

## 限制

- 完整多模态模型（含视觉塔）已加载，但只验证文本 completions；图像/视频、chat 模板、MTP/DFly 投机解码、
  图模式、并发未验证。
- 正确性覆盖两条 `Q: ...` 前缀 prompt 的 8-token 贪心窗口与首步 top-5（贪心 8/8 一致），不宣称完整
  基准集数值等价或性能收益。
- 冻结的原生 Engram CPU offload 是唯一允许的主机侧路径；不要添加其它 CPU fallback/offload 开关。
- 上下文 4096 token（输入+输出合计）；IndexPool 的页索引/长度会作为标量读回主机调度，FP8 解码、
  矩阵乘、加权和归约全在设备张量上完成。

## 文件

| 文件 | 说明 |
|---|---|
| `overlay/vllm/` | 69 文件，见上表 |
| `Dockerfile` | 派生镜像配方（构建时下载并校验 transformers PR #50903 源码包） |
| `launch.json` / `spec.json` / `request.json` / `dependencies.json` / `model-files.json` | 启动规格与 151 文件 SHA-256 |
| `reference-result.json` / `target-result.json` / `result.json` | CPU 参考、目标验收原始结果、根结果 |
| `LICENSE.transformers` | Apache-2.0（transformers 派生） |
