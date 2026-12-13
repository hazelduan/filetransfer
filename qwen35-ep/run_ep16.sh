#!/bin/bash
# ============================================================
# EP=16 跨机训练压测 (2节点 x 8xH200, Qwen3.5-35B-A3B mock)
# 在两台机器上各执行一次:
#   第一个位置参数 = node_rank (0 或 1, 必填)
#   第二个位置参数 = 迭代次数 (可选, 覆盖 STEPS)
#   MASTER_ADDR 环境变量必填 = 节点0 的 IP (两台填同一个)
#
# 用法:
#   # 节点0 (master, rank0 日志在这台):
#   MASTER_ADDR=10.0.0.1 bash run_ep16.sh 0 300 --ep_expert chunk --ep_pad_mult 8 --ep_nchunks 2 --ep_opt bf16
#   # 节点1:
#   MASTER_ADDR=10.0.0.1 bash run_ep16.sh 1 300 --ep_expert chunk --ep_pad_mult 8 --ep_nchunks 2 --ep_opt bf16
#
# 注意: 跨机后一半 a2a 流量走 IB 网卡 (~50GB/s/卡), NVLink 计数器
# 只剩本机一半的流量 —— 本脚本测的是"跨机 EP/IB", 不是 NVLink 压测。
# 压 NVLink 请两台各自跑 run_ep8.sh。
# ============================================================
cd "$(dirname "$0")"
mkdir -p logs

MODEL=${MODEL:-/data1/models/Qwen/Qwen3.5-35B-A3B/}
SEQ=${SEQ:-3584}
STEPS=${STEPS:-300}
BS=${BS:-1}
GAS=${GAS:-1}
PORT=${MASTER_PORT:-29617}
NNODES=${NNODES:-2}

# 第一个位置参数是纯数字 -> node_rank
if [[ "${1:-}" =~ ^[0-9]+$ ]]; then
  NODE_RANK=$1
  shift
fi
# 第二个位置参数是纯数字 -> STEPS
if [[ "${1:-}" =~ ^[0-9]+$ ]]; then
  STEPS=$1
  shift
fi

if [[ -z "${NODE_RANK:-}" ]]; then
  echo "[run_ep16] 缺 node_rank: 第一个位置参数填 0 (master) 或 1"
  exit 1
fi
if [[ -z "${MASTER_ADDR:-}" ]]; then
  echo "[run_ep16] 缺 MASTER_ADDR: 两台都填节点0的IP, 例: MASTER_ADDR=10.0.0.1 bash run_ep16.sh 0"
  exit 1
fi

export PYTORCH_CUDA_ALLOC_CONF=${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}

# ---- 跨机 NCCL 网络环境 (按集群实际取消注释) ----
# export NCCL_SOCKET_IFNAME=bond0          # bootstrap/rendezvous 走的网卡
# export NCCL_IB_HCA=mlx5_0,mlx5_1         # 指定 IB HCA (多 HCA 必选)
# export NCCL_IB_GID_INDEX=3               # RoCE v2 常用
# export NCCL_DEBUG=INFO                   # 首跑建议开, 事后 grep "NET/" 确认走了 IB
# export NCCL_IB_DISABLE=1                 # 调试用: 强制走 TCP socket (慢但能验证连通性)

bash nvlink_bw.sh 2 > logs/nvlink_ep16_r${NODE_RANK}.log 2>&1 &
NL_PID=$!
nvidia-smi dmon -s pucm -d 2 > logs/dmon_ep16_r${NODE_RANK}.log 2>&1 &
DM_PID=$!
sleep 2
echo "[run_ep16] node_rank=$NODE_RANK/$NNODES master=$MASTER_ADDR:$PORT SEQ=$SEQ STEPS=$STEPS BS=$BS MODEL=$MODEL EXTRA: $*"

torchrun --nproc_per_node=8 --nnodes="$NNODES" --node_rank="$NODE_RANK" \
  --master_addr "$MASTER_ADDR" --master_port "$PORT" \
  train_bench.py \
  --ep \
  --model_name_or_path "$MODEL" \
  --dataset_type mock_text \
  --attn_implementation sdpa \
  --seq_len "$SEQ" \
  --per_device_train_batch_size "$BS" \
  --gradient_accumulation_steps "$GAS" \
  --max_steps "$STEPS" \
  "$@" 2>&1 | tee logs/train_ep16_r${NODE_RANK}.log
RC=${PIPESTATUS[0]}

kill $NL_PID $DM_PID 2>/dev/null
wait $NL_PID $DM_PID 2>/dev/null
echo "[run_ep16] done rc=$RC; logs in logs/*_ep16_r${NODE_RANK}.log"
exit $RC

