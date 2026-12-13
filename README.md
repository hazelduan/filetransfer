# Qwen3.5 客户 EP：四场景优化方案

本分支在 NPU 适配版上引入有效 token 通信、固定路由计划、原生计算内核和重算复用。[四场景启动说明](qwen35-ep/) · [优化方案与代码阅读顺序](docs/优化方案讲解.md) · [NPU 适配说明](docs/NPU适配说明.md)

| 场景 | 原版 MFU | 优化 MFU | 原版秒/步 | 优化秒/步 | 优化步数 |
|---|---:|---:|---:|---:|---:|
| 单机 8 卡，带 padding | 5.49% | **26.62%** | 15.077 | 3.112 | 24 |
| 单机 8 卡，非 padding | 19.58% | **31.00%** | 19.225 | 12.145 | 32 |
| 双机 16 卡，带 padding | 6.99% | **25.07%** | 5.923 | 1.652 | 30 |
| 双机 16 卡，非 padding | 18.98% | **29.86%** | 9.915 | 6.302 | 24 |

四组均保留客户的 SEQ、MBS、GAS、uniform Top-8、BF16 AdamW、`ep_pad_mult=16`、`ep_nchunks=2` 及非 padding 的整层 checkpoint 配置。带 padding 仍按原容量分配逻辑处理 token，物理通信只传有效行；这会降低实际填充通信量，需要在演示时说明。

前三组对应历史 r11，双机非 padding 对应 r15。三个完全相同的优化模块已合并到 `source/common/`；两版内核中影响投影重算复用的差异保留。双机共用 r15 训练入口：带 padding 不启用整层 checkpoint，仍加载 r11 内核；其有效训练路径与 r11 一致。

数值来自归档实测，采用排除前 5 步后的完整稳态窗口。这次整理通过源码、启动参数及历史 MFU 校验，没有重跑 NPU，也没有把短测结果写成 300 步或业务质量验收。

原始代码在 [main 分支](https://github.com/hazelduan/filetransfer/tree/main/qwen35-ep)，NPU 原版在[适配分支](https://github.com/hazelduan/filetransfer/tree/codex/qwen35-ep-npu-baseline)。优化 PR 以适配分支为目标，便于逐阶段讲解。
