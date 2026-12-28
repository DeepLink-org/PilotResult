# PilotResult

国产 AI 加速卡上的模型推理适配成果集（Pilot / Port 成果归档）。

## 模型适配成果

| 目录 | 模型 | 平台 | 说明 |
|---|---|---|---|
| [`hy4.1-flash/`](hy4.1-flash/) | Tencent-Hunyuan/Hy4.1-Flash（220B MoE，1M 上下文，多模态） | 沐曦 C500、寒武纪 MLU590、昆仑芯 P800、PPU ZW810E、昇腾 910B2、壁仞 BR106M | 六平台推理适配改动（overlay / 镜像配方 / 启动与验收证据），详见目录内 README |

## 许可

本仓库代码与文档采用 Apache-2.0 许可，见 [LICENSE](LICENSE)。各适配目录内由 Hugging Face Transformers 派生的文件同样遵循 Apache-2.0（并附 `LICENSE.transformers`）。
