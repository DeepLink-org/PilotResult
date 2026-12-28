# 昆仑芯 P800 — vLLM-Kunlun 0.25.1 + transformers 5.27.1 wheel 资产 + 4 文件 overlay

## 结论

完整 BF16 Hy4.1-Flash 的文本主干（42 层：1 dense + 41 LatentMoE、32/64 头混合 MLA + attention sinks、
4 层 Engram、512 路由专家 top-16 + 1 shared）在 8×昆仑芯 P800（96 GiB HBM）上以 vLLM-Kunlun 0.25.1
跑通 OpenAI 兼容服务，TP=8，`--model-impl transformers --language-model-only --enforce-eager`，
`max_model_len=4096`。Engram 表全部常驻设备，无 CPU 回退/卸载。

- 目标服务验收：`qualified`，6/6 gate 通过；服务启动 130.3 s。
- 冻结 CPU FP32 参考（chat template `reasoning_effort=no_think` 后的固定 prompt 字符串）：
  - `What is the capital of France?` → `The capital of France is **Paris**`（common_prefix 4，top-5 4/5）
  - `What is the largest planet in our solar system?` → `The largest planet in our solar system is`（common_prefix 4，top-5 4/5）

> 该 checkpoint 对未套 chat template 的裸补全 prompt 属于分布外（会产出低置信格式 token）；
> 归档请求使用模板渲染后的字符串，使参考与目标 tokenize 出完全相同的 token id。

## 基础镜像

- 基础镜像（固定 SWR 摘要）：
  `swr.cn-north-1.myhuaweicloud.com/tuner-ref/kunlun-vllm@sha256:ffd01f77b467a914d48641f2a6e9b7d3a2cc9e772c3a0763a9decf035cad2d10`
  （`baidu/vLLM-Kunlun` commit `2d0d2620ff51347cf06e1acdaccf73607d98b485`，vLLM 0.25.1，
  vLLM-Kunlun 0.25.1.dev0，Python 3.10.19，Torch 2.9.0+cu128；**自带 transformers 5.5.3，不含 HY4.1-Flash**）。
- **不修改基础镜像**：所有改动以只读 overlay + 归档内 wheel 资产提供。

## 容器内改动清单（`overlay/`）

只读挂载 `-v overlay:/overlay:ro -e PYTHONPATH=/overlay`。

### `sitecustomize.py`（66 行）
- 设 `USE_HUB_KERNELS=NO`、`VLLM_WORKER_MULTIPROC_METHOD=spawn`。
- 加载随仓库外的 transformers **5.27.1** 资产（含 `hy_v4_flash` 模型、`hy_v4`/`hy_v4_vl` 及注册/转换映射），
  覆盖基础镜像的 5.5.3：优先读取 `hy41_tf527_transformers.zip.b64`（base64 zip，解压到
  `/tmp/hy41_tf527_<pid>`），也接受已解包的 `tf527_transformers/` 目录，目录位置依次为
  `/inputs/assets/`、`/overlay/`、`sitecustomize.py` 同目录。找不到时在 stderr 给出提示。
- 该资产**不入库**，运行前用 `prepare_transformers_asset.py` 生成（见「准备 transformers 资产」）。
- 安装 import hook（`hy41_register.RegistrationFinder`）。

### `hy41_register.py`（83 行）
在以下模块导入后打补丁：`vllm.transformers_utils.config`、`vllm.config.model`、
`vllm_kunlun.ops.vocab_parallel_embedding`、`vllm.model_executor.models.transformers.fusers.rms_norm`、
`vllm.model_executor.models.transformers.base`、`vllm.model_executor.models.transformers.moe`、
`vllm.model_executor.models.transformers`。

### `hy41_runtime.py`（347 行）
- **异构配置**：`patch_transformers_utils_config` / `patch_config_model` 开启 per-layer 属性访问；
  `_get_transformers_backend_cls` 对 `hy_v4_flash` 强制 `TransformersMoEForCausalLM`（文本配置，不走
  MultiModal 分支）。
- **embedding / RMSNorm**：`patch_kunlun_embedding` 修正 `KunlunVocabParallelEmbedding.forward` 的
  masked-input 与 all-reduce 形状；`patch_rms_norm_fuser` 在图中找不到 eps 时用 float32 eps 构造
  `TPAwareRMSNorm`（避免 bf16 eps）。
- **`_AutoModelProxy`**：`hy_v4_flash` 时只取 `config.get_text_config()`（文本主干）。
- **`init_parameters`**：meta 参数按 dtype 物化到设备（float32 参数保持 float32），meta buffer 在设备上
  置零、非 meta buffer 搬到设备。
- **`create_attention_instances`**：交给 `hy41_klx_vllm.create_attention_instances` 按层构造 32/64 头
  MLA 注意力实例；`load_weights` 后 `sync_sinks` 同步 learnable sinks。
- **`forward`**：处理 positions 形状（1D/2D/3D）；通过 `engram_inputs_kwargs` 维护每位置 Engram
  n-gram 历史并传入 `ple_input_ids`/`ple_mask`。
- **`patch_moe`**：对 `hy_v4_flash` 跳过 vLLM 的 MoE 融合替换，改为把每个 `HYV4FlashMoE.experts`
  替换为 `ShardedLatentExperts`，并重置 vLLM 的专家计数（避免按 vLLM 的 fused-MoE 假设分组）。
- **`patch_transformers_pkg`**：注册 `ALL_ATTENTION_FUNCTIONS["vllm"]` 转发到 vLLM-Kunlun
  `Attention` 实例（`HYV4FlashAttention` 时把 Q/K/V 展平为 token 行）。

### `hy41_klx_vllm.py`（311 行）
- `ShardedEngramEmbedding`：Engram 表按行 TP 分片（`_weight_loader` 切本 rank 行 + 补齐，前向掩码 +
  all-reduce）。
- `ShardedLatentExperts`：512 专家按 id TP 分片；`_slice_experts` / `_gate_up_loader` / `_down_loader`
  加载切片；前向本 rank 专家 bmm + all-reduce。
- `prepare_model`：替换 Engram embedding 与 MoE experts 模块。
- `convert_tp_plan`：过滤 `embedding_rowwise`，`mla_kv_a_proj`/`local_params` 映射为 `replicate`，
  其余不支持样式兜底为 `replicate`。
- `create_attention_instances`：按 `per_layer_config[i]` 的 `num_attention_heads`/`v_head_dim`、
  `layer_types[i]` 的 `sliding_attention` 构造 vLLM `Attention`（带 placeholder sinks）。
- `engram_inputs_kwargs`：host 侧 `_hy41_token_history` 字典维护 n-gram 历史，生成设备上的
  `ple_input_ids`/`ple_mask`。
- `sync_sinks`：把 load 后的学习型 `sinks` 按 TP rank 切到各注意力实例的 `impl.sinks`。
- BF16 位级 E4M3 往返（`_e4m3_round_bf16` / `_fp8_round_trip`）随 5.27.1 transformers 资产内的
  `modeling_hy_v4_flash.py` 提供（见 `transformers-patch/`，非 overlay 的 `.py` 文件）。

## 准备 transformers 资产

仓库只保存 **15 个增量补丁文件**（`transformers-patch/`，1.1 MB）：
- 6 个新增文件：`transformers/models/hy_v4_flash/*`（5.27.1 模型包）+ `transformers/integrations/latent_attention.py`；
- 9 个改写文件：`transformers/__init__.py`、`modeling_utils.py`、`conversion_mapping.py`、
  `core_model_loading.py`、`dependency_versions_table.py`、`quantizers/auto.py`、`models/__init__.py`、
  `models/auto/auto_mappings.py`、`models/auto/modeling_auto.py`（加入 `hy_v4_flash` 注册与转换映射、放宽 Python 版本约束）。

运行前用脚本把它叠加到 PyPI 官方 `transformers==5.27.1` wheel（SHA-256
`fa82934c056b7cbec8f5db14b2a9ed6ea80ca9e61594f35e434ce208ed5f3ca8`）上，生成运行时需要的
`overlay/hy41_tf527_transformers.zip.b64`：

```bash
# 方式一：脚本自行下载 wheel（需访问 PyPI）
python3 prepare_transformers_asset.py
# 方式二：离线传入本地 wheel（例如 pip download --no-deps transformers==5.27.1 -d /tmp/tf527）
python3 prepare_transformers_asset.py --wheel /tmp/tf527/transformers-5.27.1-py3-none-any.whl
```

也可以不走 zip：把 wheel 解包到临时目录、覆盖 `transformers-patch/transformers/` 后，把该目录命名为
`tf527_transformers/` 放进 `overlay/`（`sitecustomize.py` 会自动识别）。

## 启动

```bash
docker run --rm --runtime runc --shm-size 32g --privileged --network host \
  --device /dev/xpuctrl --device /dev/xpu0 ... --device /dev/xpu7 \
  -e XPU_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 -e CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 \
  -e PYTHONPATH=/overlay -e HF_HUB_OFFLINE=1 -e TRANSFORMERS_OFFLINE=1 -e HF_HOME=/tmp/hf \
  -e VLLM_USE_V2_MODEL_RUNNER=0 -e USE_HUB_KERNELS=NO -e OMP_NUM_THREADS=12 \
  -v <model-dir>:/model:ro -v "$PWD/overlay":/overlay:ro \
  --entrypoint /opt/vllm_kunlun/bin/python \
  swr.cn-north-1.myhuaweicloud.com/tuner-ref/kunlun-vllm@sha256:ffd01f77b467a914d48641f2a6e9b7d3a2cc9e772c3a0763a9decf035cad2d10 \
  -m vllm.entrypoints.openai.api_server \
  --model /model --served-model-name hy41-flash --host 127.0.0.1 --port 25196 \
  --dtype bfloat16 --max-model-len 4096 --tensor-parallel-size 8 \
  --model-impl transformers --language-model-only --trust-remote-code \
  --enforce-eager --gpu-memory-utilization 0.90 --max-num-seqs 1 \
  --max-num-batched-tokens 2048 --no-enable-prefix-caching
```

多卡 rendezvous 需按主机网卡设置 `GLOO_SOCKET_IFNAME` / `TP_SOCKET_IFNAME`（本归档实跑由调度器注入，
`launch.json` 未固化接口名；共享存储机器上常见 `bond0`，容器桥接网络为 `eth0`）。

## 限制

- 仅文本路径（`--language-model-only`）：ViT（0.43B）与 DFly2.1（0.85B）权重在 checkpoint 内但不执行。
- 稀疏索引器权重保留，但已验收短提示（< `index_topk=2048`）用稠密因果注意力；>2048 token 的稀疏选择
  与 >512 token 滑动窗口未验证。
- `max_num_seqs=1`、eager、禁用前缀缓存；无吞吐/性能声明。
- 结果只证明两条固定请求上 `common_prefix=4`、首步 top-5 4/5 的正确性。

## 文件

| 文件 | 说明 |
|---|---|
| `overlay/` | 4 个 overlay Python 文件 + `frozen-reference.json`（运行时生成的 `hy41_tf527_transformers.zip.b64` 不随仓库分发） |
| `transformers-patch/` | 叠加到 transformers 5.27.1 wheel 的 15 个增量文件 |
| `prepare_transformers_asset.py` | 生成 `hy41_tf527_transformers.zip.b64` 的脚本 |
| `launch.json` / `spec.json` / `request.json` / `dependencies.json` / `model-files.json` | 启动规格、栈版本、151 文件 SHA-256 |
| `reference-result.json` / `target-result.json` / `result.json` | 冻结 CPU 参考与验收结果 |
| `LICENSE.transformers` | Apache-2.0（transformers 5.27.1 资产） |
