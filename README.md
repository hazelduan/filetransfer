# Qwen3.5 客户 EP：从原始代码到 NPU 性能优化

按下面三个阶段阅读代码和 PR，可看到客户原始实现如何适配 Ascend，再如何提高四个场景的 MFU。

| 阶段 | 阅读入口 | 作用 |
|---|---|---|
| 1. 客户原始 GPU 代码 | [qwen35-ep/](qwen35-ep/) | 本分支保留原始 8 个源码/配置文件 |
| 2. NPU 原版四场景跑通 | [适配分支](https://github.com/hazelduan/filetransfer/tree/codex/qwen35-ep-npu-baseline) | 第一个 PR 对比本分支，展示 CUDA/NCCL 到 NPU/HCCL 的适配 |
| 3. NPU 四场景优化 | [优化分支](https://github.com/hazelduan/filetransfer/tree/codex/qwen35-ep-optimized) | 第二个 PR 以适配分支为基线，展示计算、通信与重算优化 |

## 客户原始版本

原始压缩包为 `mock-Qwen3.5-35B-A3B.zip`。这里按文件夹展开；源码内容与客户原始文件逐字一致，文件校验值见 [来源清单](docs/customer-original.json)。仅排除编译缓存 `__pycache__` 和空目录。未新增 ZIP。

从 [train_bench.py](qwen35-ep/train_bench.py) 阅读专家分片、BMM、chunk padding、all-to-all 与训练循环；从 [run_ep8.sh](qwen35-ep/run_ep8.sh)、[run_ep16.sh](qwen35-ep/run_ep16.sh) 阅读启动配置。

该阶段直接调用 `torch.cuda`、NCCL、CUDA Stream/Event，默认使用 `flash_attention_2`，不能直接作为 NPU 运行版本。四组“原版 MFU”对应后续 NPU 适配阶段。

## 演示顺序

先介绍原始 `EPMoeBlock` 的两条计算路径，然后查看第一个 PR 的 NPU 适配；最后查看第二个 PR 的优化模块、四场景配置与性能对照。两个 PR 按顺序衔接，优化 PR 的 Files changed 仅展示相对适配版的增量。

历史交付的优化 ZIP 和 PDF 仍保留在仓库根目录；本次演示以三个阶段的展开代码及 PR 为入口。
