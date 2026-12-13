# Qwen3.5 客户 EP：NPU 原版四场景

本分支把客户 CUDA/NCCL 代码适配到 Ascend，并保留历史原版四场景的 EP 分发、容量、计算、优化器和训练语义。[运行代码与四条启动命令](qwen35-ep/) · [逐项适配说明](docs/NPU适配说明.md) · [最原始 GPU 代码](https://github.com/hazelduan/filetransfer/tree/main/qwen35-ep)

| 场景 | SEQ | GAS | 历史步数 | 秒/步 | MFU |
|---|---:|---:|---:|---:|---:|
| 单机 8 卡，带 padding | 2464 | 8 | 300 | 15.077 | **5.49%** |
| 单机 8 卡，非 padding | 10144 | 8 | 300 | 19.225 | **19.58%** |
| 双机 16 卡，带 padding | 2464 | 4 | 300 | 5.923 | **6.99%** |
| 双机 16 卡，非 padding | 10144 | 4 | 238 / 目标 300 | 9.915 | **18.98%** |

表中为归档实测结果。这次提交做代码整理和本地校验，没有重新进行 NPU 性能测量。双机非 padding 的 238 步是历史结束位置，启动脚本默认保持这一窗口。

训练入口保留单机与双机两个历史版本，各有不同的日志取值和计时位置；可执行 EP 核心已与归档源码按 AST 核对。去掉非本次场景的 DeepSpeed/VL 训练入口、FP32 master 优化器、tiny/Liger 路径、旧监控脚本和依赖源码副本。运行环境由公开镜像提供，Git 仓库只保留四场景代码、指标和说明。

下一阶段的[优化分支](https://github.com/hazelduan/filetransfer/tree/codex/qwen35-ep-optimized)以本分支为 PR 基线，直接展示计算、通信和重算的差异。
