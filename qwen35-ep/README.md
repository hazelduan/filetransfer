# NPU 原版四场景复现

| 场景 | 启动脚本 | SEQ | GAS | 默认步数 | 历史秒/步 | 历史 MFU |
|---|---|---:|---:|---:|---:|---:|
| 单机 8 卡，带 padding | `launch/ep8-padded.sh` | 2464 | 8 | 300 | 15.077 | **5.49%** |
| 单机 8 卡，非 padding | `launch/ep8-unpadded.sh` | 10144 | 8 | 300 | 19.225 | **19.58%** |
| 双机 16 卡，带 padding | `launch/ep16-padded.sh` | 2464 | 4 | 300 | 5.923 | **6.99%** |
| 双机 16 卡，非 padding | `launch/ep16-unpadded.sh` | 10144 | 4 | 238 | 9.915 | **18.98%** |

带 padding 固定 `SEQ=2464`、chunk、`ep_pad_mult=16`、`ep_nchunks=2`；非 padding 固定 `SEQ=10144`、bmm 和 `--gradient_checkpointing`。MBS 1，单机 GAS 8，双机 GAS 4，每优化器步全局 64 条序列。每条脚本直接调用 `torch.distributed.run`，没有统一外层调度器。

## 1. 检出当前阶段，进入镜像

```bash
git clone --branch codex/qwen35-ep-npu-baseline https://github.com/hazelduan/filetransfer.git
cd filetransfer
```

每个节点使用 Linux ARM64 和 8 张 Ascend 950DT。镜像沿用 CANN 9.2.0、PyTorch 2.10.0、torch_npu 2.10.0 和对应的 FLA-NPU OPP。各节点需能读取同一版本的完整 Qwen3.5-35B-A3B 权重。脚本在训练时生成 mock text，权重通过只读挂载提供。

各节点拉取同一镜像。线上镜像存放在 [Docker Hub 公开仓库](https://hub.docker.com/r/xueqiduan/qwen35-ep-repro)，无需登录即可拉取。

~~~bash
export IMAGE_NAME=xueqiduan/qwen35-ep-repro:20261212-arm64
docker pull "$IMAGE_NAME"
docker image inspect --format '{{.Os}}/{{.Architecture}} {{.Id}}' "$IMAGE_NAME"
~~~

把路径改成当前节点上的模型目录和结果目录。

~~~bash
export CHECKOUT="$PWD"  # 当前目录为 filetransfer 仓库根目录
export MODEL_DIR=/data/models/Qwen3.5-35B-A3B
export WORK_DIR=/data/qwen35-ep-reproduction
export MASTER_PORT=29617
mkdir -p "$WORK_DIR"
test -r "$MODEL_DIR/config.json"
npu-smi info
~~~

双机两端都把 MASTER_ADDR 设置为 rank 0 的训练网络 IPv4，MASTER_PORT 用相同值。HCCL_SOCKET_IFNAME 填本站通往对端的网卡。单机只需配置模型和结果目录。

~~~bash
# 仅在双机时设置，替换示例 IP 和网卡
export MASTER_ADDR=10.0.0.11
export HCCL_SOCKET_IFNAME=enp35s0f2
~~~

在每个参与节点执行以下 Docker 命令进入容器。设备参数由此处的 Bash 命令生成。

~~~bash
devices=()
for dev in /dev/davinci{0..7}; do
    devices+=(--device "$dev")
done
for dev in /dev/davinci_manager /dev/devmm_svm /dev/hisi_hdc \
    /dev/hisi_soc_cache_mgmt /dev/ubmempfd /dev/ubagg \
    /dev/ummu/* /dev/ubcore/* /dev/uburma/*; do
    if [[ -c "$dev" ]]; then devices+=(--device "$dev"); fi
done
driver_mounts=(-v /usr/local/Ascend/driver:/usr/local/Ascend/driver:ro)
if [[ -f /etc/ascend_install.info ]]; then
    driver_mounts+=(-v /etc/ascend_install.info:/etc/ascend_install.info:ro)
fi

docker run --rm -it --network host --ipc host \
  --ulimit memlock=-1 --ulimit stack=67108864 \
  "${devices[@]}" "${driver_mounts[@]}" \
  -e MODEL=/models/Qwen3.5-35B-A3B \
  -e MASTER_ADDR -e MASTER_PORT -e HCCL_SOCKET_IFNAME \
  -v "$MODEL_DIR:/models/Qwen3.5-35B-A3B:ro" \
  -v "$CHECKOUT:/work/filetransfer:ro" \
  -v "$WORK_DIR:/workspace" -w /workspace \
  "$IMAGE_NAME" /bin/bash
~~~


运行下面命令时，路径位于挂载的 Git checkout。镜像提供依赖，执行的是当前分支代码。

## 2. 单机逐个启动

每次运行一条，等训练退出再运行下一条。

```bash
bash /work/filetransfer/qwen35-ep/launch/ep8-padded.sh
bash /work/filetransfer/qwen35-ep/launch/ep8-unpadded.sh
```

## 3. 双机逐个启动

两端先设置相同的 `MASTER_ADDR`（rank 0 训练网卡 IP）和 `MASTER_PORT`，以及各自的 `HCCL_SOCKET_IFNAME`。以下每一组两条命令在两台容器分别执行。

```bash
# 带 padding：rank 0 节点
bash /work/filetransfer/qwen35-ep/launch/ep16-padded.sh 0
# 带 padding：rank 1 节点
bash /work/filetransfer/qwen35-ep/launch/ep16-padded.sh 1
```

```bash
# 非 padding：rank 0 节点
bash /work/filetransfer/qwen35-ep/launch/ep16-unpadded.sh 0
# 非 padding：rank 1 节点
bash /work/filetransfer/qwen35-ep/launch/ep16-unpadded.sh 1
```

双机上一组结束后，再启动下一组。重新测试时设置新的 `BENCH_RUN_DIR`，已有日志目录会拒绝覆盖。

## 4. 日志与 MFU

脚本打印运行目录；训练输出在 `logs/train.log`，逐 rank 记录在 `logs/receipts/steps.rank*.jsonl`。默认结果目录为 `/workspace/runs/原历史脚本名/node0` 或 `node1`。将同一个双机 case 的两节点目录归集后复算。

```bash
# 换成脚本打印的实际结果目录
/opt/runtime/env/bin/python /work/filetransfer/qwen35-ep/tools/measure_mfu.py /workspace/runs/CASE/node0
/opt/runtime/env/bin/python /work/filetransfer/qwen35-ep/tools/measure_mfu.py /workspace/runs/CASE/node0 /workspace/runs/CASE/node1
```

工具要求 8/16 个 rank 齐全、步序完整和有限 loss，排除前 5 步，使用最慢 rank 的稳态墙钟跨度。有效 FLOPs/序列分别为 44,722,461,081,600（SEQ2464）和 203,272,814,592,000（SEQ10144），每卡峰值 432 BF16 TFLOP/s。`MFU = 有效 FLOPs/序列 × MBS × GAS ÷ (最慢 rank 秒/步 × 单卡峰值 FLOP/s)`。这与全局 FLOPs 除以全机峰值等价。

`CASE_RESULTS.json` 给出历史未舍入指标、场景配置与来源；`SOURCE_PROVENANCE.json` 区分归档源码和整理后源码。`performance/steady-windows.json` 给出各 rank 统计窗口和原日志摘要，便于核对口径。原包原始训练日志未重复上传到此次 PR。

## 5. 本地已有环境

可以直接进入 `qwen35-ep` 运行相同脚本。环境需具备镜像中的同版 CANN、torch_npu、Transformers、FLA-NPU OPP 和兼容/算子模块；通过 `NPU_PYTHON`、`NPU_CANN_ENV`、`NPU_FLA_PATH`、`NPU_RUNTIME_ROOT` 指定实际位置。运行时依赖的目录结构与镜像 `/opt/qwen35-ep/runtime` 一致。

这次整理未重测 NPU 性能。MFU 是历史实测结果；新机器需具备可比的硬件、网络、权重与环境，再用实际日志复算。

原版双机非 padding 历史目标为 300 步，在第 238 步结束。脚本默认 238；要测满 300，在两端加 `STEPS=300`，比较历史窗口时用 `measure_mfu.py --last-step 238`。
