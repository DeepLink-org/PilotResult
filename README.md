# PilotResult

国产 AI 加速卡上的模型推理适配成果集（Pilot / Port 成果归档）。

[模型适配成果](#模型适配成果) · [hy4.1-flash 归档说明](hy4.1-flash/README.md)

## 模型适配成果

Port 收录通过目标设备执行和独立参考精度达标、且可独立部署运行的归档。模型清单与改动说明见 [hy4.1-flash/README.md](hy4.1-flash/README.md)。

**1 个模型** · **6 组模型与芯片组合** · **7 份归档**

🟢 7 份已通过独立参考精度验证

点击标记查看案例，数字表示同类归档数。横线表示暂无有效记录。🔴 验收异常的案例移出矩阵，不计入统计。

| 模型 | 昇腾<br>910B2 | 沐曦<br>C500 | 寒武纪<br>MLU590 | 昆仑芯<br>P800 | PPU<br>ZW810E | 壁仞<br>BR106M |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **覆盖模型数** | **1** | **1** | **1** | **1** | **1** | **1** |
| Hy4.1-Flash | [🟢](hy4.1-flash/ascend-910b2) | [🟢 2](hy4.1-flash/metax-c500) | [🟢](hy4.1-flash/cambricon-mlu590) | [🟢](hy4.1-flash/kunlun-p800) | [🟢](hy4.1-flash/ppu-zw810e) | [🟢](hy4.1-flash/biren-br106m) |

<details>
<summary>展开全部案例链接（按芯片分组）</summary>

**昇腾 910B2**

- Hy4.1-Flash — 🟢 [ascend-910b2](hy4.1-flash/ascend-910b2)

**沐曦 C500**

- Hy4.1-Flash — 🟢 [metax-c500](hy4.1-flash/metax-c500) · 🟢 [pytorch-eager](hy4.1-flash/metax-c500/pytorch-eager)

**寒武纪 MLU590**

- Hy4.1-Flash — 🟢 [cambricon-mlu590](hy4.1-flash/cambricon-mlu590)

**昆仑芯 P800**

- Hy4.1-Flash — 🟢 [kunlun-p800](hy4.1-flash/kunlun-p800)

**PPU ZW810E**

- Hy4.1-Flash — 🟢 [ppu-zw810e](hy4.1-flash/ppu-zw810e)

**壁仞 BR106M**

- Hy4.1-Flash — 🟢 [biren-br106m](hy4.1-flash/biren-br106m)

</details>

## 说明

- 每个平台目录包含该平台容器内的适配改动（`overlay/`、镜像配方）、启动与验收规格及原始验收结果；详见 [hy4.1-flash/README.md](hy4.1-flash/README.md)。
- 各平台已验证范围与限制见各目录 `README.md`（多模态输入、DFly2.1 投机解码、长上下文、并发与吞吐均未验证）。

## 许可

本仓库代码与文档采用 Apache-2.0 许可，见 [LICENSE](LICENSE)。各适配目录内由 Hugging Face Transformers 派生的文件同样遵循 Apache-2.0（并附 `LICENSE.transformers`）。
