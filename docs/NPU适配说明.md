# 第一步：让客户 EP 在 NPU 上运行

## 原始实现与适配边界

客户原包的 `train_bench.py` 固定 CUDA device、CUDA Stream/Event 和 NCCL，启动脚本默认启用 GPU Flash Attention。NPU 适配把这些调用转为 `torch_npu`、`torch.get_device_module("npu")` 和 HCCL，模型加载使用已验证的 Transformers Ascend 兼容层与 SDPA。线性注意力的 GDN recurrence 绑定到 Ascend C 实现。

| 原始实现 | NPU 适配 | 原因 |
|---|---|---|
| `torch.device("cuda:…")`、`torch.cuda.*` | `npu` device、NPU accelerator API | 设备、显存统计、同步和事件需要对应 NPU |
| `backend="nccl"` | `backend="hccl"` | 使用 NPU 集合通信实现 |
| 默认 `flash_attention_2` | SDPA 与 `swift.model.npu_patch.apply_all_patches()` | 采用已验证的 NPU 注意力执行路径 |
| GPU FLA/Triton 依赖 | FLA-NPU OPP 与 Ascend C GDN | 执行相同 GDN recurrence 的硬件适配 |
| CUDA stream/event | NPU stream/event | 保持 chunk 派发、共享专家计算、返回合并的同步顺序 |

本阶段没有引入有效行压缩、All-Gather 替换、专家权重重排或投影缓存。`AllToAll`、`ChunkedA2A`、`EPMoeBlock` 的客户算法继续保留，包括容量钳制、丢弃计数和专家内部 checkpoint。

## 四个场景的固定条件

带 padding 为 SEQ 2464、chunk、`ep_pad_mult=16`、`ep_nchunks=2`。非 padding 为 SEQ 10144、bmm、`--gradient_checkpointing`。均为 MBS 1、uniform Top-8、BF16 AdamW；单机 EP8/GAS8，双机 EP16/GAS4，每个优化器步全局 64 条序列。

客户采用 mock text 随机输入。每个 rank 本地生成数据，不需要手工提前生成训练数据 cache；各节点仍须具备权重、同一运行环境和本地算子/JIT 缓存目录。

## 为什么保留两个训练入口

单机结果来自 12 月 5 日版本，双机来自 12 月 7 日版本。两者在 CE/aux 标量读取、日志文件初始化和计时记录位置上略有差异。保留这两个入口能避免在整理代码时悄悄把历史计时版本替换掉。四个启动脚本分别直达对应训练文件，没有总调度脚本。

## 删减内容和验证口径

去掉 mock VL 数据及 collator、非 EP DeepSpeed 训练循环、DeepSpeed 参数注入、FP32 master 优化器、tiny 模型、Liger 和未使用的模型选择路径。原始 GPU 监控/NVLink 测试脚本、旧启动脚本、DeepSpeed JSON 也不进入四场景版本。训练方法中的原始回退逻辑保留，避免破坏容量溢出等处理。

依赖源码不复制进 PR；公开镜像提供 CANN、torch_npu、Transformers、Swift 兼容补丁、FSDPTurbo 算子与 FLA-NPU。这里使用 Swift/FSDPTurbo 的兼容层和算子，实际训练仍是 Transformers 加客户自定义 EP。

`SOURCE_PROVENANCE.json` 记录归档来源 SHA-256、整理后文件 SHA-256 和 EP 核心 AST 摘要。对比先剔除不被四场景使用的 FP32 master 分支，再核对数据集、通信、EP block、损失和训练循环；整理没有改变这些有效语句。启动校验覆盖 4 个脚本的 6 次节点调用、配置隔离和错误退出传播。

MFU 以 `tools/measure_mfu.py` 为准，统一排除前 5 个优化器步，取各 rank 完整稳态窗口中的最慢步时。旧控制台末尾的预热/均值文字不作为此表的统计口径。
