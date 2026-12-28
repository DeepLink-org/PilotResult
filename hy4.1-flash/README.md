# Hy4.1-Flash 国产芯片推理适配改动集

本目录（`PilotResult/hy4.1-flash/`）整理了 **Tencent-Hunyuan/Hy4.1-Flash**（`hy_v4_flash`，220B MoE / 1M 上下文 / 多模态）
在六种国产 AI 加速卡上跑通 OpenAI 兼容推理服务时，容器内所做的全部适配改动。

- 模型：`Tencent-Hunyuan/Hy4.1-flash` 完整 BF16 checkpoint（132 个 safetensors 分片，151 个文件，410.28 GiB），
  ModelScope revision `8e12b6e426a4f7218dedde0b1669415dffda4445`（以各平台 `model-files.json` 中的逐文件 SHA-256 为准）。
- 规模：单机 8 卡、TP=8、BF16、eager 模式；统一通过 OpenAI 兼容的 `GET /health`、`GET /v1/models`、
  `POST /v1/completions`（普通 JSON + `stream=true` SSE）验收。
- 验收：每个平台都与独立 CPU FP32 参考做了贪心输出 / 首步 top-5 对照，六平台结果均为
  `qualified`，`service_health`、`service_ready`、`service_models`、`http_completion`、`http_sse`、
  `reference_agreement` 全部通过。

> 这些适配是针对特定基础镜像版本、特定卡数（8 卡）和固定短上下文验收请求编写的移植层（overlay），
> 不是通用生产方案。每个平台的 `README.md` 都写明了已验证范围与限制（尤其：多模态输入、DFly2.1
> 投机解码、长上下文稀疏注意力、并发与吞吐均未验证）。

## 目录结构

```
hy4.1-flash/
├── README.md                  # 本文件
├── .gitignore                 # 排除生成/下载的 transformers 资产与 wheel
├── metax-c500/                # 沐曦 C500：vLLM 0.30 Transformers backend + overlay（TP 分片 Engram/专家）
│   ├── README.md
│   ├── Dockerfile             # 构建时下载并校验 transformers PR #50903 源码包
│   ├── overlay/               # sitecustomize.py, hy41_register.py, hy41_runtime.py, hy41_vllm.py
│   ├── launch.json / spec.json / request.json / dependencies.json / model-files.json
│   ├── reference-result.json / result.json / target-result.json
│   └── pytorch-eager/         # 同一镜像上的 PyTorch eager 路径（无 HTTP 服务）的元数据与结果
├── cambricon-mlu590/          # 寒武纪 MLU590：installed-stack overlay（无 vLLM wheel，自带 OpenAI shim）
│   └── overlay/               # sitecustomize.py, hy4_mlu_patches.py, hy4_service.py, vllm/...（api_server shim）
├── kunlun-p800/               # 昆仑芯 P800：vLLM-Kunlun 0.25.1 + transformers 5.27.1 patch 集 + overlay
│   ├── transformers-patch/    # 叠加到 PyPI transformers 5.27.1 wheel 的 15 个增量文件
│   └── prepare_transformers_asset.py   # 生成运行时 overlay/hy41_tf527_transformers.zip.b64
├── ppu-zw810e/                # PPU ZW810E：vLLM 0.34 PPU + vllm_sail + 69 文件 overlay（写入 site-packages）
├── ascend-910b2/              # 昇腾 910B2：vllm-ascend 0.35.0rc1（原生 HYV4 Flash）+ 单文件 sitecustomize overlay
└── biren-br106m/              # 壁仞 BR106M：birensupa vLLM 0.16 + transformers 5.27.1 独立栈 + 6 文件 overlay
    ├── build/                 # 镜像构建上下文（hy_v4_flash 5.27.1 回移模型、注册补丁、WHEELS.sha256、download_wheels.py）
    └── overlay/               # sitecustomize.py, hy41_vllm.py, hy41_flash_{config,model,processing}.py, hy41_latent.py
```

> 轻量仓库：不存放任何 transformers 源码包或 wheel（原 72 MB）。transformers 资产按需生成/下载：
> MetaX 与 PPU 由 `Dockerfile` 从 GitHub 拉取固定 commit 并校验 SHA-256；KLX 用 `prepare_transformers_asset.py`
> 把 `transformers-patch/` 叠加到 PyPI `transformers==5.27.1` wheel；Biren 用 `build/download_wheels.py`
> 拉取 12 个固定版本 wheel（哈希见 `WHEELS.sha256`）。

每个平台目录下：

| 文件 | 含义 |
|---|---|
| `overlay/` | **核心交付**：容器内为适配 Hy4.1-Flash 而新增/替换的代码，通过只读挂载 + `PYTHONPATH=/overlay`（或安装进镜像）生效 |
| `Dockerfile`（若有） | 在厂商基础镜像上派生运行镜像的配方（安装 transformers PR #50903、写入 overlay 等） |
| `launch.json` / `spec.json` / `request.json` | 该次实跑的镜像摘要、挂载、环境变量、完整启动 argv、验收请求 |
| `dependencies.json` / `model-files.json` | 软件栈版本 / 151（或 141）个模型文件的 SHA-256 |
| `reference-result.json` / `result.json` / `target-result.json` | CPU FP32 冻结参考 / 根结果 / 目标服务原始验收结果（含逐题 token、top-5、耗时） |

## 六平台总览

| 平台 | 框架 / 镜像 | 适配方式 | 关键改动 | 验收 |
|---|---|---|---|---|
| 沐曦 C500 | vLLM 0.30.0（`vllm-metax:0.30.0`）；transformers PR #50903（5.28.0.dev0） | 4 文件 overlay，`PYTHONPATH=/overlay` | 异构配置/arch convertor、meta 构造后 buffer 物化、Engram 表按行 TP 分片、512 专家按 id TP 分片、RMSNorm eps、`hash_multipliers` 按 `lookup_table.max()+1` 重绘、chat template 渲染、完整模型（含视觉塔）加载校验 | 2 题均通过；top-5 5/5；启动 215 s |
| 寒武纪 MLU590 | 厂商 PyTorch 镜像 + torch_mlu 1.26.1（自建 Python 3.12）+ transformers PR #50903；**无 vLLM wheel** | installed-stack overlay：MLU 算子补丁 + eager 服务核心 + `vllm.entrypoints.openai.api_server` 最小 shim | int64 `remainder`/`searchsorted`、压缩索引选择、Engram n-gram 哈希、E4M3 往返、MoE 逐专家 dense batching；模型按层均衡切到 8 卡（峰值 61.84 GB/卡） | 2 题均通过；top-5 4/5；启动 114 s |
| 昆仑芯 P800 | vLLM-Kunlun 0.25.1（vLLM 0.25.1）；transformers 5.27.1（运行时由 patch 集 + PyPI wheel 生成，基础镜像自带 5.5.3） | 4 文件 overlay + `transformers-patch/`（15 文件增量） | Engram 表/专家 TP 分片、32/64 头 MLA 注意力实例、learnable sinks 同步、Engram n-gram 历史、BF16 位级 E4M3 往返、RMSNorm fuser eps、Kunlun embedding 修正 | 2 题均通过（common_prefix 4，top-5 4/5）；启动 130 s |
| PPU ZW810E | vLLM 0.34.0 PPU + vllm_sail 0.34.0；transformers PR #50903 | 69 文件 overlay，由 Dockerfile 写入 `site-packages/vllm/` | HYV4Flash 模型/配置/processor/renderer/tokenizer 注册；PPU 分支：Triton E4M3 位打包（`_f32_to_e4m3fn_bytes`）、IndexPool PyTorch 设备回退（`_ppu_indexpool_logits`）、eager iHC 边界、attention 能力判断；`--engram-config '{"cpu_offload":true}'` | 2 题贪心 8/8 一致、top-5 5/5；启动 276 s |
| 昇腾 910B2 | vllm-ascend 0.35.0rc1（镜像内 vLLM 已含 `hy_v4_flash`，transformers 5.19 不含模型类）；另建 cpu-reference 镜像（transformers PR #50903）生成参考 | 单文件 `sitecustomize.py`（109 行），`PYTHONPATH=/overlay` | IndexPool E4M3 编码改为 FP32 Sylvester-Hadamard + 显式 E4M3 舍入（绕开 `aclnnInplaceCopy` 561103）；DFly `logit_correction.*` 辅助权重跳过白名单；TP8+EP、`--language-model-only`、Engram CPU offload | 2 题均通过（common_prefix 2；top-5 3/5、5/5）；启动 344 s |
| 壁仞 BR106M | birensupa vLLM 0.16.0；transformers 5.27.1（`/opt/hy41-stack`，构建时由 wheel 解包并回移 `hy_v4_flash` 模型包） | 6 文件 overlay，`PYTHONPATH=/opt/hy41-stack` + overlay | 5.27.1 模型包回移与 `AutoConfig/AutoModel/ModelRegistry` 注册、权重名转换、离线 safetensors 按 rank 切片加载、Engram/路由专家 host 侧存储（本次实跑启用）、decode 首步 indexer cache 重置、vendor op 限制规避（FP32 norm / raw linear） | 2 题均通过（top-5 4/5、3/5）；启动 230 s |

> 各平台 `result.json` / `target-result.json` 里的数值是单次实跑记录（含哈希校验和耗时），不是性能基准声明。

## 各平台都绕不开的共性问题

1. **`hy_v4_flash` 模型类缺失**：vLLM / transformers 上游长期没有该架构。
   - MetaX、MLU、PPU 通过 Dockerfile 安装 transformers PR #50903（commit `aac86b4686cb8d29465a21ff9fb40c3c08b82098`，版本 `5.28.0.dev0`）；其中 MetaX、PPU 用归档内离线源码快照（base64），MLU 由 Dockerfile 直接下载固定 commit 源码。
   - KLX、Biren 用随仓库提供的 transformers 5.27.1 资产（wheel/zip 形式，Apache-2.0）。
   - Ascend 的 vllm-ascend 0.35.0rc1 镜像内 vLLM 已原生包含 `hy_v4_flash`，无需替换模型类。
2. **Engram 哈希表尺寸不一致**：config 写 `ple_lookup_table_size = 120818`，checkpoint 的
   `lookup_table` 实际最大行号 92619。按 transformers `from_pretrained` 语义，加载后用
   `lookup_table.max()+1 = 92620` 重绘 `hash_multipliers`（见 `metax-c500/overlay/hy41_runtime.py`、
   `biren-br106m/overlay/hy41_flash_model.py`）。不改会输出乱码。
3. **RMSNorm epsilon**：PyTorch `nn.RMSNorm(eps=None)` 语义是 float32 epsilon
   `1.1920928955078125e-07`；vLLM 融合层会回退到模型 dtype（bf16）的 epsilon。MetaX 在
   `prepare_model` 里显式赋值，KLX 在 RMSNorm fuser 补丁里按 float32 eps 构造。
4. **Engram 表与 512 路由专家的 TP 分片**：全量 BF16 下 Engram 约 63.5B 参数、每层 512 专家。
   MetaX / KLX 用 `ShardedEngramEmbedding`（按行切）与 `ShardedLatentExperts`（按 expert id 切），
   前向在设备上做 all-reduce；MLU 按层均衡切到 8 卡；Biren 把 Engram 表与路由专家放 host 侧（显存受限）。
5. **`/v1/completions` 与 chat template**：该 checkpoint 习惯用对话模板（`reasoning_effort=no_think`）。
   MetaX 在 `OnlineRenderer.render_completion` 里对文本 prompt 套模板；其余平台或直接以模板渲染后的
   字符串作为固定 prompt 做验收。各平台 `spec.json` 中的 prompt 即为实际送入的文本。
6. **短上下文下的稀疏注意力路径**：MetaX（`max_model_len=128`）、KLX（<2048）、MLU 的验收都在
   `index_topk=2048` / `sliding_window=512` 边界以内，此时稠密因果注意力与索引注意力等价，overlay
   因此旁路了 mask/indexer；**长上下文路径未验证**。校验对照均以独立 CPU FP32 贪心参考为准。

## 如何复现

每个平台目录的 `README.md` 给出：

- 需要的基础镜像（固定 SWR 摘要）、模型目录准备方式；
- 构建派生镜像（如有）与 `docker run` 启动命令（完整参数以该目录 `launch.json` / `spec.json` 为准）；
- 用 `curl` 请求 `/health`、`/v1/models`、`/v1/completions`（普通 + 流式）的示例；
- 验收结果摘要与已验证范围/限制。

通用前置条件：

1. 准备完整 Hy4.1-Flash checkpoint 到本机目录（本目录不含权重），并按 `model-files.json` 核对
   SHA-256（`model-files.json` 是 `{相对路径: sha256}` 映射；MetaX 为运行时必需的 141 个文件，
   其余平台为 151 个文件。Ascend 与 Biren 目录没有单独的 `model-files.json`：其 SHA-256 清单在
   `result.json` 的 `model_sha256` 字段以及 `spec.json` 的 `model_files` 中；Biren 的 `spec.json`
   只枚举 10 个元数据文件，权重由 `model.safetensors.index.json` 驱动按需读取）。
2. 一台 8 卡目标机 + Docker（`runc` 运行时）+ 对应厂商驱动。
3. 按平台把模型目录只读挂载到 `/model`，overlay 只读挂载到 `/overlay`
   （PPU 除外：overlay 在构建镜像时写入 site-packages；Biren 的 transformers 栈在镜像 `/opt/hy41-stack`）。
4. 准备 transformers 资产（见各平台 README）：
   - MetaX（`docker build` 时自动从 GitHub 下载 PR #50903 源码包）与 PPU（同上）；
   - KLX：`python3 kunlun-p800/prepare_transformers_asset.py` 生成 `overlay/hy41_tf527_transformers.zip.b64`；
   - Biren：`python3 biren-br106m/build/download_wheels.py --out biren-br106m/build/w310` 后再 `docker build`；
   - Ascend：目标服务不需要 transformers 资产；仅生成 CPU 参考时用 `cpu-reference.Dockerfile`（需先下载 PR #50903 源码）。
5. 离线环境变量 `HF_HUB_OFFLINE=1`、`TRANSFORMERS_OFFLINE=1`、`USE_HUB_KERNELS=NO` 建议保留。

## 来源与许可

- adapter 与 overlay 代码由 Tuner `inference-port` 流程的实跑与手工调试整理而成，原始归档见
  `tuner-examples` 仓库的 `port/metax-c500|ppu-zw810e|cambricon-mlu590|kunlun-p800/hy4*/`。
- 本目录不包含 transformers 发行物。由 transformers 派生的文件包括：`biren-br106m/overlay/hy41_flash_*.py`、
  `biren-br106m/build/hy_v4_flash/*`、`kunlun-p800/transformers-patch/*`，以及运行时从 PyPI 下载的
  `transformers==5.27.1` wheel 与从 GitHub 下载的 PR #50903 源码；它们均为 Hugging Face Transformers 代码，
  遵循 **Apache-2.0** 许可，版权归 Hugging Face / Tencent Hunyuan 团队所有（各平台目录附 `LICENSE.transformers`）。
- 目录内已做脱敏：不包含任何主机 IP、SSH 账号、密码、token 或内部路径；`spec/request/result` 中的
  `ssh_host`、`hostname`、模型路径分别以 `<ssh-host>`、`<host>`、`<model-dir>` 占位。
- 许可：本适配改动集采用 Apache-2.0（见上级 `../LICENSE`）；转发 transformers 派生文件时请保留其 Apache-2.0 声明。
