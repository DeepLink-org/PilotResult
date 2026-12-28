# 昇腾 910B2 — vllm-ascend 0.35.0rc1 + 单文件 sitecustomize overlay

## 结论

完整 BF16 Hy4.1-Flash 文本服务在 8×昇腾 910B2 上通过 `vllm-ascend v0.35.0rc1` 原生 `hy_v4_flash` 路径
跑通（TP=8 + 专家并行 `--enable-expert-parallel`，`--language-model-only`，`--enforce-eager`，
`max_model_len=4096`，Engram CPU offload 原生配置）。

- 目标服务验收：`qualified`，7/7 gate 通过（多一项 `reference_model_identity`）；服务启动 344.6 s，
  16-token 单请求吞吐样本 2.10 tok/s。
- 冻结 CPU FP32 参考（同 checkpoint，upstream transformers PR #50903 `HYV4FlashForConditionalGeneration`）：
  - `Paris is the capital of` → 参考贪心 `[12749, 1]` → 目标文本 ` France" 的中文翻译是什么？`（common_prefix 2，top-5 3/5）
  - `Jupiter is the largest planet in our solar` → 参考贪心 `[1337, 13]` → 目标文本 ` system. It has a mass approximately `（common_prefix 2，top-5 5/5）

## 镜像

- 目标镜像：`quay.nju.edu.cn/ascend/vllm-ascend:v0.35.0rc1`（本地镜像 ID
  `sha256:fe8a930ba58a2ae5ffecbca33a3d8dff99257168fc4280fee01cfea604898bf0`；
  镜像内 vLLM 0.35.0 已含 `vllm/models/hy_v4_flash` 与 `vllm_ascend` 的对应算子，**未修改**）。
  基础镜像内 transformers 5.19.0 不含 `HYV4Flash*` 模型类，但 vLLM-Ascend 原生模型路径不依赖它，
  因此目标镜像不需要装 transformers 源码。
- 参考镜像：`tuner/hy41-flash-ascend:v0.35rc1-tfpr50903`（仅在 `vllm-ascend:0.35.0rc1` 上安装
  transformers PR #50903 的 5.28.0.dev0，供独立 CPU FP32 参考作业使用），构建文件为
  `cpu-reference.Dockerfile`（构建时从 GitHub 下载 PR #50903 源码包并校验 SHA-256，不入库），
  构建日志 `build-derived.log`（本仓库只保留配方，**不是**目标服务镜像）。
- 目标服务使用的 overlay 只有 1 个文件，运行时只读挂载到 `/overlay` 并 `PYTHONPATH=/overlay`。

## 容器内改动清单（`overlay/sitecustomize.py`，109 行）

### 1. IndexPool E4M3 编码（`_e4m3_round_float32` / `_indexpool_fp8`，37–68 行）
**问题**：vLLM-Ascend 0.35 的 HY4-Flash 稀疏注意力用 `fwht_quantize` 做 IndexPool key 的 E4M3
编码，其中 `.to(torch.float8_e4m3fn)` 的 copy 在 910B2 上报 `aclnnInplaceCopy` 错误 561103
（该 cast 仅 A5/950 支持）。decode 已走 Ascend Triton 融合 kernel，需要补的是 prefill/eager 回退。

**改法**：把 FP8 编码 helper 替换为 FP32 **Sylvester-Hadamard 变换**（128 维，逐级蝶形，乘
`128**-0.5`）+ **显式 E4M3 舍入**（严格按 `float8_e4m3fn` 有限值映射：max 448、最小次正规步长
2^-9、3 位尾数，round-to-nearest-even），量化前按每行 `amax` 取 2 的幂 scale。全部操作留在 NPU
张量上，不引入主机计算或回退。

替换的符号（`_install` 用 try/except 容错，模块不存在则静默跳过）：
- `vllm_ascend.ops.triton.hy_v4_flash.encode_indexpool_fp8` 模块中的
  `indexpool_fp8`、`encode_prefill_pool_fp8`、`encode_indexpool_fp8_fused`；
- `vllm_ascend.ops.triton.hy_v4_flash.attention_ops` 中的 `encode_indexpool_fp8`。

### 2. DFly 辅助权重跳过（`_install_dfly_skip`，72–109 行）
**问题**：checkpoint 带 DFly2.1 草稿头（`model.dfly_layers.*`），服务不走投机解码。上游 vLLM 0.35
的跳过白名单漏了 `logit_correction.` 子模块，直接报 `Undeclared auxiliary Flash weight`。

**改法**：仅当 config 声明了 DFly 层（`dfly_num_hidden_layers > 0`）时，在
`HYV4FlashForCausalLMMixin._target_weights` 生成的权重流中过滤
`model.dfly_layers.logit_correction.` 前缀；其余未知权重仍走原本的审计逻辑。

```python
def _target_weights(self, weights):
    declared = getattr(self.config, "dfly_num_hidden_layers", 0) > 0
    def _filtered():
        for name, value in weights:
            if declared and isinstance(name, str) and name.startswith(
                "model.dfly_layers.logit_correction."
            ):
                continue
            yield name, value
    yield from original(self, _filtered())
```

> 注：较早的 `/tmp/hy41-overlay-dir/sitecustomize.py`（72 行，无 DFly 跳过）是首个失败版本；
> 本目录收录的是最终通过版（`_install_dfly_skip` 在文件末尾同时调用）。

## 启动

容器必须使用镜像默认 entrypoint（它会 source CANN/ATB 的 `set_env.sh`；覆盖 entrypoint 会报
`ModuleNotFoundError: acl`）。任务调度器下发的容器参数（`inference_port.py` + `spec.json`）：

```bash
docker run --rm --pull=never --runtime runc --read-only --init \
  --shm-size 64g --privileged --cap-drop=ALL --security-opt no-new-privileges \
  --ulimit memlock=-1:-1 --cap-add IPC_LOCK --user $(id -u):$(id -g) \
  --tmpfs /tmp:rw,nosuid,nodev,exec,mode=1777,size=4g \
  --tmpfs /ascend/log:rw,nosuid,nodev,noexec,mode=1777,size=1g \
  --mount type=bind,src=<inputs>,dst=/inputs,readonly \
  --mount type=bind,src=<model-dir>,dst=/model,readonly \
  --mount type=bind,src=<artifacts>,dst=/output \
  --mount type=bind,src=/usr/local/Ascend/driver,dst=/usr/local/Ascend/driver,readonly \
  --mount type=bind,src=/etc/ascend_install.info,dst=/etc/ascend_install.info,readonly \
  --mount type=bind,src=/usr/local/dcmi,dst=/usr/local/dcmi,readonly \
  --mount type=bind,src=/usr/local/bin/npu-smi,dst=/usr/local/bin/npu-smi,readonly \
  --device /dev/davinci0 ... --device /dev/davinci7 \
  --device /dev/davinci_manager --device /dev/devmm_svm --device /dev/hisi_hdc \
  -e ASCEND_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 -e ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 \
  -e ASCEND_PROCESS_LOG_PATH=/tmp -e HOME=/tmp -e HF_HUB_OFFLINE=1 -e TRANSFORMERS_OFFLINE=1 \
  -e OMP_NUM_THREADS=8 -e OPENBLAS_NUM_THREADS=1 -e MKL_NUM_THREADS=1 \
  -e VLLM_USE_V2_MODEL_RUNNER=1 -e VLLM_LOGGING_LEVEL=INFO -e HCCL_BUFFSIZE=1024 \
  -e PYTHONHASHSEED=0 -e PYTORCH_NPU_ALLOC_CONF=expandable_segments:True \
  -e VLLM_ENGINE_READY_TIMEOUT_S=7200 -e VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=7200 \
  -e GLOO_SOCKET_IFNAME=lo \
  quay.nju.edu.cn/ascend/vllm-ascend:v0.35.0rc1 \
  /usr/local/python3.12.13/bin/python /inputs/benchmarks/inference_port/runner.py \
  --mode target --source /inputs/source --model /model --spec /inputs/spec.json \
  --output /output/result.json --reference /inputs/reference.json
```

`runner.py` 在容器内通过 `service_environment()` 把 overlay 目录加入 `PYTHONPATH`，并以标准 vLLM
参数启动服务（等价的服务命令）：

```bash
PYTHONPATH=<overlay> USE_HUB_KERNELS=NO ... \
  python -m vllm.entrypoints.openai.api_server \
  --model /model --served-model-name hy4-flash --host 127.0.0.1 --port 25311 \
  --trust-remote-code --dtype bfloat16 --enforce-eager --max-model-len 4096 \
  --tensor-parallel-size 8 --enable-expert-parallel \
  --max-num-seqs 1 --max-num-batched-tokens 2048 --gpu-memory-utilization 0.85 \
  --no-enable-prefix-caching --no-disable-hybrid-kv-cache-manager \
  --language-model-only --kv-cache-dtype bfloat16 \
  --engram-config '{"cpu_offload":true}' \
  --compilation-config '{"mode":0,"cudagraph_mode":"NONE"}' \
  --additional-config '{"enable_mlapo":false,"enable_fused_mc2":0,"enable_flashcomm1":false,"multistream_overlap_shared_expert":false}'
```

服务名 `hy4-flash`，端口 25311。完整环境变量见 `spec.json` 的 `service.environment` 与 `extra_args`。

## 限制

- 文本路径（`--language-model-only`）：ViT 与 DFly 权重不执行；多模态输入未验证。
- Engram 使用原生 `{"cpu_offload":true}`；`--additional-config` 关闭了 MLAPO / fused MC2 / FlashComm1 /
  multistream shared expert 等可选融合。
- 验收为 2 条固定 prompt 的贪心前缀/top-5 对照，不宣称性能或完整基准等价。

## 文件

| 文件 | 说明 |
|---|---|
| `overlay/sitecustomize.py` | 唯一运行时改动（E4M3 IndexPool 编码 + DFly 跳过） |
| `cpu-reference.Dockerfile` / `build-derived.log` | CPU 参考镜像配方与构建日志  |
| `spec.json` | 冻结规格：overlay、环境变量、额外参数、请求用例、151 个模型文件名 |
| `reference-result.json` / `result.json` / `environment.json` / `port-timings.json` | CPU 参考、目标验收、环境快照、阶段耗时 |
| `LICENSE.transformers` | Apache-2.0（transformers 派生，参考镜像使用） |
