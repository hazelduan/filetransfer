#!/bin/bash
# ============================================================
# EP=8 训练压测一键启动 (8xH200, Qwen3.5-35B-A3B mock)
# 后台并行启动 nvlink_bw.sh (NVLink/NCCL 差分流量) + nvidia-smi dmon
# (功率/利用率/显存), 训练日志 tee 到 logs/train_ep8.log
#
# 用法:
#   bash run_ep8.sh                      # 默认: SEQ=3584 STEPS=50 (bmm 效率优先)
#   bash run_ep8.sh 300                  # 第一个位置参数 = 迭代次数
#   bash run_ep8.sh 300 --ep_expert chunk --ep_pad_mult 8 --ep_nchunks 2
#   STEPS=300 bash run_ep8.sh ...        # 等价的旧写法 (仍兼容, 位置参数优先)
#   SEQ=3584 bash run_ep8.sh 300         # 其余几何用环境变量覆盖
#   bash run_ep8.sh --max_steps 120 --ep_opt bf16   # 参数透传
# ============================================================
cd "$(dirname "$0")"
mkdir -p logs

MODEL=${MODEL:-/data1/models/Qwen/Qwen3.5-35B-A3B/}
SEQ=${SEQ:-3584}          # 实测最优稳定点(peak 128GiB); 4096 会触发 allocator 强弱步
STEPS=${STEPS:-50}
BS=${BS:-1}
GAS=${GAS:-1}
PORT=${MASTER_PORT:-29617}

# 第一个位置参数是纯数字 -> 迭代次数 (覆盖 STEPS 环境变量)
if [[ "${1:-}" =~ ^[0-9]+$ ]]; then
  STEPS=$1
  shift
fi

# 显存碎片整理对 allocator 停顿很关键 (ep8 验证)
export PYTORCH_CUDA_ALLOC_CONF=${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}

bash nvlink_bw.sh 2 > logs/nvlink_ep8.log 2>&1 &
NL_PID=$!
nvidia-smi dmon -s pucm -d 2 > logs/dmon_ep8.log 2>&1 &
DM_PID=$!
sleep 2
echo "[run_ep8] monitors up (nvlink logs/nvlink_ep8.log, dmon logs/dmon_ep8.log)"
echo "[run_ep8] SEQ=$SEQ STEPS=$STEPS BS=$BS GAS=$GAS PORT=$PORT MODEL=$MODEL EXTRA: $*"

torchrun --nproc_per_node=8 --master_port "$PORT" train_bench.py \
  --ep \
  --model_name_or_path "$MODEL" \
  --dataset_type mock_text \
  --attn_implementation sdpa \
  --seq_len "$SEQ" \
  --per_device_train_batch_size "$BS" \
  --gradient_accumulation_steps "$GAS" \
  --max_steps "$STEPS" \
  "$@" 2>&1 | tee logs/train_ep8.log
RC=${PIPESTATUS[0]}

kill $NL_PID $DM_PID 2>/dev/null
wait $NL_PID $DM_PID 2>/dev/null
echo "[run_ep8] done rc=$RC; logs in logs/{train,nvlink,dmon}_ep8.log"
exit $RC
