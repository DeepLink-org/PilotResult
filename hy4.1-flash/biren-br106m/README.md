# 壁仞 BR106M — birensupa vLLM 0.16 + transformers 5.27.1 独立栈 + 6 文件 overlay

## 结论

完整 BF16 Hy4.1-Flash 在单机 8×壁仞 BR106M 上通过 `birensupa-smartinfer-vllm:26.06.01`（vLLM 0.16.0）
+ 镜像内独立 transformers 5.27.1 栈（`/opt/hy41-stack`）+ 6 文件 overlay 跑通 OpenAI 兼容服务：
TP=8、`--enforce-eager`、`--max-model-len 4096`、`--max-num-batched-tokens 512`、
`--gpu-memory-utilization 0.90`、`--engram-config '{"cpu_offload":true}'`。服务名 `hy4.1-flash`，端口 24790。

- 目标服务验收：`qualified`，6/6 gate 通过；服务启动 230.3 s（服务阶段总计 602.8 s）。
- 与 CPU 参考对照（参考 `reference_tokens` 为 4 token）：
  - `The capital of France is` → 目标文本 ` ___.\nA. Lyon B.`（top-5 4/5；参考 `[5586, 23990, 198, 32]`，目标 `[37285, 491, 32, 13, 83280, 439, 13]`，common_prefix 0）
  - `The largest planet in our solar system is` → 目标文本 ` __________.\nA:Saturn`（top-5 3/5；common_prefix 2）
- **资源约束与例外**：本机显存不足以放下 512 路由专家全量 BF16 权重，实跑在用户授权下启用了
  **非 Engram 的 routed-expert host 侧存储**（专家权重放 host，前向按激活专家搬到设备计算）；
  同时使用冻结的原生 `--engram-config '{"cpu_offload":true}'` 把 Engram 表按 head 分片放 host 内存
  （哈希/查表/FP8 往返在 host，结果 all-reduce）。`container_cpu_fallback=false`。
  这是六平台中唯一启用 host 侧路由专家存储的；若换更大显存的卡或改切分策略，可关闭
  `HY41_EXPERTS_HOST_WEIGHTS=0` 走全设备路径。

## 镜像（`build/`）

基础镜像：`birensupa-smartinfer-vllm:26.06.01-py310-pt2.9.0-c063s001t001b24387-br1xx`
（birensupa vLLM 0.16.0，Python 3.10，torch 2.9.0+br；原栈 transformers 太旧且无 `hy_v4_flash`）。

`build/` 为派生镜像构建上下文（Dockerfile + `install.py`）。**12 个 wheel（24 MB）不入库**，构建前先下载：

```bash
cd biren-br106m/build
python3 download_wheels.py --out w310     # 从 PyPI 下载并按 WHEELS.sha256 逐文件校验
docker build -t birensupa-smartinfer-vllm:26.06.01-hy41-tf527-r3 .
```

`docker build` 的步骤：

1. 解包 `w310/transformers-5.27.1-py3-none-any.whl`（14 MB）到 `/opt/hy41-stack`，并同目录安装
   `huggingface_hub 1.31.0`、`tokenizers 0.23.3`、`safetensors 0.8.0`、`click 8.5.1`、`hf_xet` 等
   （`w310/` 共 12 个 wheel，哈希见 `WHEELS.sha256`，pip 清单见 `requirements-w310.txt`；也可用
   `pip download --only-binary=:all: --no-deps --ignore-requires-python -r requirements-w310.txt -d w310`）。
2. 用 `hy_v4_flash/` 下的 5.27.1 模型包（`configuration/modeling/modular/processing_hy_v4_flash.py`、
   `__init__.py`；相对 import 已改为绝对 `transformers.*`）替换 wheel 中缺失的 `hy_v4_flash` 包目录。
3. 覆盖 4 个注册/转换文件：`transformers/conversion_mapping.py`、`core_model_loading.py`、
   `models/auto/auto_mappings.py`、`models/auto/modeling_auto.py`（加入 `hy_v4_flash` 配置/模型/processor
   映射）。
4. 放宽 `dependency_versions_table.py`：python `>=3.11.0` → `>=3.10.0`，huggingface-hub 下限改
   `>=1.31.0`（适配镜像自带 Python 3.10 与离线 wheel 版本）。
5. 安装 `transformers/integrations/latent_attention.py`（来自 `build/latent_attention.py`）与
   `sitecustomize.py`（`USE_HUB_KERNELS=NO` + `huggingface_hub.ResolvedRevision` 兼容 shim）。
6. `ENV PYTHONPATH=/opt/hy41-stack`。

生成的派生镜像名 `birensupa-smartinfer-vllm:26.06.01-hy41-tf527-r3`（vLLM 0.16.0 + transformers 5.27.1）。

## 容器内改动清单（`overlay/`，6 文件）

运行时只读挂载到 `/overlay`，`PYTHONPATH=/overlay:/opt/hy41-stack`。`sitecustomize.py` 设
`USE_HUB_KERNELS=NO`、`VLLM_NO_USAGE_STATS=1`，补 `typing.Unpack`（Python 3.10），调用
`hy41_vllm.install()`。

### `hy41_flash_config.py`、`hy41_flash_processing.py`、`hy41_flash_model.py`（5.27.1 模型回移 + 壁仞适配）
- `config` / `processing` 与上游 5.27.1 基本一致，仅把相对 import 改为绝对（`from hy41_flash_config import ...`）。
- `hy41_flash_model.py`（约 2300 行，基于 5.27.1 `modeling_hy_v4_flash.py`）新增：
  - `_interleave2` 位置编码交错辅助；`HYV4FlashFP32Norm`（fp32 RMSNorm，规避 vendor op 类型限制）、
    `HYV4FlashRawLinear`（保持原始 `Parameter`，避免 vLLM 对 fp32 linear 做 NUMA pack）。
  - `HYV4FlashExperts`：读取 `_hy41_tp_size/rank`，`intermediate_dim = moe_intermediate_size // tp_size`，
    `host_offload` 分支按激活专家把 `gate_up_proj`/`down_proj` 分块搬到设备计算（见上"资源约束"）。
  - `HYV4FlashEngramEmbedding` / engram 分支：`_hy41_host_engram` 时按 hash head 在 TP 间分片、表在 host
    内存，查表做 `_fp8_round_trip` 后 all-reduce；非 host 路径查设备。
  - `_fp8_round_trip`（E4M3 每向量动态量化往返，匹配 QAT 语义）。
  - `_VllmIndexerCache`（单流压缩状态缓存，对应 HF `DynamicCompressedLayer`）与首步 reset。
  - `build_ple_inputs` / `prepare_inputs_for_generation`：n-gram 历史回看，缓存步只转发当前窗口。
- `hy41_latent.py`：`use_kernel_forward_from_hub`（identity 装饰器）、`conditional_kv_expansion`
  （3.10 兼容封装）。

### `hy41_vllm.py`（675 行，vLLM 0.16 模型适配器）
- `HYV4FlashVllmModel`（继承 `HYV4FlashTextModel`）：`tp_plan` 声明（MLA 投影 replicate、gate/up/down
  colwise/rowwise 等），`build_ple_inputs`，`forward`。
- `install()`：
  - `AutoConfig.register("hy_v4_flash"/"hy_v4_flash_text")`、`AutoModel.register`、
    `ModelRegistry.register_model("HYV4FlashForConditionalGeneration"/"HYV4FlashForCausalLM")`；
  - `HYV4FlashVllmForCausalLM`：`init_parameters` 按 host_engram/host_experts 决定参数/buffer 分配设备或 CPU；
    `load_weights` 做权重名转换（`convert_weight_name`）、跳过 `vit.`/`dfly_layers`/`mtp_layers`、
    TP 分片加载；`forward` 逐层调用（手工循环 42 层，处理 sinks/attention_instances/indexer_cache/
    `ple_input_ids`），首位置 0 时 `_indexer_cache.reset()`（r9 修复：KV cache decode 状态重置）；
  - `ALL_ATTENTION_FUNCTIONS["vllm"]` 自定义 `vllm_hy41_attention_forward`。
- `_patch_engram_cli()`：给 vLLM 0.16 `EngineArgs`/`AsyncEngineArgs` 增加 `--engram-config` 参数，只接受
  `{"cpu_offload": true}`（置 `HY41_ENGRAM_CPU_OFFLOAD=1`），并强制 `kv_cache_memory_bytes=64 MiB`、
  `enable_prefix_caching=False`。
- `_patch_hy41_weight_loader()` / `_hy41_weight_generator()`：`DefaultModelLoader.get_all_weights` 改为
  直接读 safetensors 切片，只加载本 rank 需要的专家/Engram 行（避免整模型在 host 展开）。

### `sitecustomize.py`（21 行）
入口：设 `USE_HUB_KERNELS=NO`、`VLLM_NO_USAGE_STATS=1`，补 `typing.Unpack`，import `hy41_vllm` 并 `install()`。

## 启动

调度器下发到目标容器的关键参数（`inference_port.py` + `heterogeneous.container_options("biren")`）：

```bash
docker run --rm --pull=never --runtime runc --read-only --init \
  --shm-size 32g --cap-drop=ALL --security-opt no-new-privileges \
  --user 0:0 --cap-add DAC_OVERRIDE \
  --mount type=bind,src=/usr/local/birensupa/driver,dst=/usr/local/birensupa/driver,readonly \
  --device /dev/biren-m \
  --device /dev/biren/card_0 ... --device /dev/biren/card_7 \
  --mount type=bind,src=<inputs>,dst=/inputs,readonly \
  --mount type=bind,src=<model-dir>,dst=/model,readonly \
  --mount type=bind,src=<artifacts>,dst=/output \
  --tmpfs /tmp:rw,nosuid,nodev,exec,mode=1777,size=16g \
  -e PYTHONPATH=/overlay:/opt/hy41-stack \
  -e SUPA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 -e CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 \
  -e HF_HUB_OFFLINE=1 -e TRANSFORMERS_OFFLINE=1 -e HF_HOME=/tmp/hf -e XDG_CACHE_HOME=/tmp/.cache \
  -e OMP_NUM_THREADS=64 -e USE_HUB_KERNELS=NO \
  -e TRITON_CACHE_DIR=/tmp/triton_cache -e TORCHINDUCTOR_CACHE_DIR=/tmp/torchinductor \
  -e TORCH_EXTENSIONS_DIR=/tmp/torch_ext \
  -e GLOO_SOCKET_IFNAME=lo -e TP_SOCKET_IFNAME=lo -e VLLM_HOST_IP=127.0.0.1 -e MASTER_ADDR=127.0.0.1 \
  --entrypoint "" birensupa-smartinfer-vllm:26.06.01-hy41-tf527-r3 \
  /usr/bin/python3 /inputs/benchmarks/inference_port/runner.py \
  --mode target --source /inputs/source --model /model --spec /inputs/spec.json \
  --output /output/result.json --reference /inputs/reference.json
```

等价的服务命令：

```bash
/usr/bin/python3 -m vllm.entrypoints.openai.api_server \
  --model /model --served-model-name hy4.1-flash --host 127.0.0.1 --port 24790 \
  --trust-remote-code --dtype bfloat16 --enforce-eager --max-model-len 4096 \
  --tensor-parallel-size 8 --max-num-batched-tokens 512 \
  --gpu-memory-utilization 0.90 --max-num-seqs 1 \
  --engram-config '{"cpu_offload":true}'
```

注意：必须保留 `/dev/biren-m` 管理节点与 `--mount /usr/local/birensupa/driver`，否则报
`BRMLError_Unknown`；`PYTHONPATH` 必须包含 `/opt/hy41-stack`（否则 `PreTrainedConfig` 导入失败）。
服务跑在默认 entrypoint（`biren_entrypoint.sh`）环境下；用 `--entrypoint ""` 直接起 runner 时需
在命令里显式 source `brsw_set_env.sh`（本归档 `job.log` 显示由 runner 启动的服务继承了正确环境）。

## 限制

- 本次实跑启用 routed-expert host 权重存储（`HY41_EXPERTS_HOST_WEIGHTS` 默认开）与 Engram
  CPU offload；单请求 8-token 验收耗时明显高于其它平台（服务阶段 603 s）。
- 稀疏索引/DFly 投机解码、多模态输入、长上下文、并发均未验证；`max_model_len=4096` 但只跑了短 prompt。
- 参考为 CPU 端 4-token 生成；正确性判据是首步 top-5 重合（4/5 与 3/5）与贪心前缀，不是逐 token 全等。
- `spec.json` 的 `model_files` 只枚举 10 个元数据文件；权重由 `_hy41_weight_files` 从
  `model.safetensors.index.json` 读取，`result.json` 的 `model_sha256` 记录实际校验的文件摘要。

## 文件

| 文件 | 说明 |
|---|---|
| `overlay/` | 6 个 Python 文件（模型回移 + vLLM 0.16 适配 + 入口） |
| `build/` | 派生镜像上下文：Dockerfile、install.py、`hy_v4_flash/`（5.27.1 模型包）、`transformers/`（注册补丁）、`latent_attention.py`、`sitecustomize.py`、`WHEELS.sha256`、`requirements-w310.txt`、`download_wheels.py`（`w310/` 由脚本下载生成，见 `.gitignore`） |
| `spec.json` | 冻结规格：overlay 列表、端口、extra_args、请求用例 |
| `result.json` / `environment.json` / `port-timings.json` / `job.log` | 验收原始结果、环境、阶段耗时、服务日志 |
| `LICENSE.transformers` | Apache-2.0（transformers 5.27.1 资产与派生模型文件） |
