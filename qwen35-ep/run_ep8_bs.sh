#!/bin/bash
# ============================================================
# EP=8 训练压测 (8xH200, Qwen3.5-35B-A3B mock) —— BS 流量旋钮版
# 与 run_ep8.sh 的区别:
#   * 固定 --ep_expert bmm (无固定容量填充, 无 pad_mult/nchunks),
#     a2a 流量 = 真实路由行数 -> 随 BS×SEQ 线性伸缩
#   * 第一个位置参数 = BS (batch size/卡), 流量旋钮
# 后台并行启动 nvlink_bw.sh (NVLink/NCCL 差分流量) + nvidia-smi dmon
# (功率/利用率/显存), 训练日志 tee 到 logs/train_ep8_bs.log
#
# 用法:
#   bash run_ep8_bs.sh                # 默认: BS=1 SEQ=3584 STEPS=50
#   bash run_ep8_bs.sh 4              # BS=4 (其余默认)
#   bash run_ep8_bs.sh 2 100          # BS=2 STEPS=100
#   SEQ=1792 bash run_ep8_bs.sh 2     # 大 BS 搭配缩 SEQ 防爆显存
#   bash run_ep8_bs.sh 1 50 --ep_opt master   # 其余参数透传
#
# 显存参考 (bmm 档实测): SEQ=3584 BS=1 peak~128GiB;
#   BS=2 SEQ=2048 ~132.6GiB (接近上限, 更易 OOM/强弱步);
#   要拉 BS 请同步缩 SEQ, 例如 SEQ=1792 BS=2 / SEQ=896 BS=4
# ============================================================
cd "$(dirname "$0")"
mkdir -p logs

MODEL=${MODEL:-/baseHub/dhimage_ms_models_qwen/Qwen3.5-35B-A3B/master/3c13209a12362f4c3c70f02454085a294cd41d6e/}
SEQ=${SEQ:-3584}
STEPS=${STEPS:-50}
BS=${BS:-1}
GAS=${GAS:-1}
PORT=${MASTER_PORT:-29618}

# 第一个位置参数是纯数字 -> BS
if [[ "${1:-}" =~ ^[0-9]+$ ]]; then
  BS=$1
  shift
fi
# 第二个位置参数是纯数字 -> STEPS
if [[ "${1:-}" =~ ^[0-9]+$ ]]; then
  STEPS=$1
  shift
fi

# 显存碎片整理对 allocator 停顿很关键 (ep8 验证)
export PYTORCH_CUDA_ALLOC_CONF=${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}

bash nvlink_bw.sh 2 > logs/nvlink_ep8_bs.log 2>&1 &
NL_PID=$!
nvidia-smi dmon -s pucm -d 2 > logs/dmon_ep8_bs.log 2>&1 &
DM_PID=$!
sleep 2
echo "[run_ep8_bs] monitors up (nvlink logs/nvlink_ep8_bs.log, dmon logs/dmon_ep8_bs.log)"
echo "[run_ep8_bs] SEQ=$SEQ STEPS=$STEPS BS=$BS GAS=$GAS PORT=$PORT MODEL=$MODEL EXTRA: $*"

torchrun --nproc_per_node=8 --master_port "$PORT" train_bench.py \
  --ep \
  --model_name_or_path "$MODEL" \
  --dataset_type mock_text \
  --attn_implementation sdpa \
  --seq_len "$SEQ" \
  --per_device_train_batch_size "$BS" \
  --gradient_accumulation_steps "$GAS" \
  --max_steps "$STEPS" \
  --ep_expert bmm \
  --ep_opt bf16 \
  "$@" 2>&1 | tee logs/train_ep8_bs.log
RC=${PIPESTATUS[0]}

kill $NL_PID $DM_PID 2>/dev/null
wait $NL_PID $DM_PID 2>/dev/null
echo "[run_ep8_bs] done rc=$RC; logs in logs/{train,nvlink,dmon}_ep8_bs.log"
exit $RC
