#!/usr/bin/env bash
# optimized-ep16-padded | mfu30-ep16-pad-tiled
set -eo pipefail

if [[ ${1:-} == -h || ${1:-} == --help ]]; then
    printf '%s\n' 'Usage: bash launch/ep16-padded.sh 0|1' \
        'MODEL defaults to /models/Qwen3.5-35B-A3B. Override STEPS to change the measurement window.' \
        'Use BENCH_RUN_DIR for a fresh per-node output directory.'
    exit 0
fi
if [[ $# -ne 1 || ! ${1:-} =~ ^[01]$ ]]; then
    printf 'Pass node rank 0 or 1 as the only argument.\n' >&2
    exit 2
fi
node_rank=$1
master_addr=${MASTER_ADDR:?Set MASTER_ADDR to the rank 0 host IP on both nodes}

root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P)
case_id=optimized-ep16-padded
steps=${STEPS:-30}
if [[ ! $steps =~ ^[1-9][0-9]*$ ]]; then
    printf 'STEPS must be a positive integer.\n' >&2
    exit 2
fi
model=${MODEL:-/models/Qwen3.5-35B-A3B}
if [[ ! -r "$model/config.json" ]]; then
    printf 'Missing model config: %s/config.json\n' "$model" >&2
    exit 2
fi
model=$(cd -- "$model" && pwd -P)
python=${NPU_PYTHON:-/opt/runtime/env/bin/python}
python=$(command -v "$python") || { printf 'Set NPU_PYTHON to a usable executable.\n' >&2; exit 2; }
cann_env=${NPU_CANN_ENV:-/usr/local/Ascend/cann/set_env.sh}
if [[ ! -r "$cann_env" ]]; then
    printf 'Set NPU_CANN_ENV to the Ascend CANN set_env.sh.\n' >&2
    exit 2
fi
source "$cann_env"
export ASCEND_HOME_PATH="${NPU_ASCEND_HOME:-${ASCEND_HOME_PATH:-/usr/local/Ascend/cann}}"
fla=${NPU_FLA_PATH:-/opt/customer/fla-npu}
export ASCEND_CUSTOM_OPP_PATH="${NPU_FLA_OPP_PATH:-$fla/fla_npu/opp/vendors/fla_npu_transformer}"
if [[ ! -d "$ASCEND_CUSTOM_OPP_PATH" ]]; then
    printf 'Missing FLA-NPU custom OPP: %s\n' "$ASCEND_CUSTOM_OPP_PATH" >&2
    exit 2
fi
export PATH="$(dirname -- "$python"):$PATH"
runtime=${NPU_RUNTIME_ROOT:-/opt/qwen35-ep/runtime}
compat="$runtime/compat"
export PYTHONPATH="$root/source/common:$root/source/v1-r11:$runtime/deepspeed:$compat/deps/mindspeed-ops:$fla:$compat/source/ms-swift:$compat/source/FSDPTurbo-ceaux-20261203${NPU_TRANSFORMERS_SITE:+:$NPU_TRANSFORMERS_SITE}${PYTHONPATH:+:$PYTHONPATH}"
export ASCEND_RT_VISIBLE_DEVICES="${ASCEND_RT_VISIBLE_DEVICES:-0,1,2,3,4,5,6,7}"
export DS_ACCELERATOR=npu PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
export HCCL_CONNECT_TIMEOUT=120 HCCL_EXEC_TIMEOUT=180
export HCCL_HOST_SOCKET_PORT_RANGE=auto HCCL_NPU_SOCKET_PORT_RANGE=auto
if [[ -n ${HCCL_SOCKET_IFNAME:-} ]]; then
    export HCCL_SOCKET_IFNAME GLOO_SOCKET_IFNAME="${GLOO_SOCKET_IFNAME:-$HCCL_SOCKET_IFNAME}"
fi
unset BENCH_TINY USE_LIGER USE_COMPILE DS_PROFILE BENCH_OPTIMIZATIONS BENCH_EP_SPEED
unset BENCH_EP_V1_TUNING BENCH_EP_V1_REPLAY BENCH_EP_PAD_TRANSPORT BENCH_EP_GDN_CHECKPOINT
export BENCH_NATIVE_GDN=1 BENCH_OPT_AUDIT=0
export BENCH_OPTIMIZATIONS=gdn,gmm,ce,nockpt BENCH_EP_SPEED=packed-tiled-head
export BENCH_EP_V1_TUNING=merged BENCH_EP_V1_REPLAY=none
export BENCH_EP_PAD_TRANSPORT=coalesced BENCH_EP_GDN_CHECKPOINT=0

run_dir=${BENCH_RUN_DIR:-"$PWD/runs/$case_id/node$node_rank"}
cache=${NPU_BENCH_CACHE_DIR:-"$PWD/cache"}
mkdir -p -- "$run_dir/logs/receipts" "$run_dir/logs/ascend" "$cache/tmp"
run_dir=$(cd -- "$run_dir" && pwd -P)
cache=$(cd -- "$cache" && pwd -P)
if [[ -e "$run_dir/logs/train.log" ]] || compgen -G "$run_dir/logs/receipts/steps.rank*.jsonl" >/dev/null; then
    printf 'This run directory already has training evidence. Set a new BENCH_RUN_DIR.\n' >&2
    exit 2
fi
export BENCH_RECEIPT_DIR="$run_dir/logs/receipts" ASCEND_PROCESS_LOG_PATH="$run_dir/logs/ascend"
export HF_HOME="$cache/hf" TRITON_CACHE_DIR="$cache/triton" TORCH_EXTENSIONS_DIR="$cache/extensions" TMPDIR="$cache/tmp"
cd -- "$run_dir"
printf '[%s] node=%s/2 SEQ=2464 GAS=4 steps=%s\n' "$case_id" "$node_rank" "$steps"
"$python" -m torch.distributed.run --nproc_per_node 8 --nnodes 2 --node_rank "$node_rank" \
    --master_addr "$master_addr" --master_port "${MASTER_PORT:-29617}" \
    "$root/source/two-node/train_bench.py" --ep --ep_routing uniform --ep_opt bf16 \
    --model_name_or_path "$model" --dataset_type mock_text --attn_implementation sdpa \
    --seq_len 2464 --per_device_train_batch_size 1 --gradient_accumulation_steps 4 \
    --max_steps "$steps" --ep_expert chunk --ep_pad_mult 16 --ep_nchunks 2 2>&1 | tee "$run_dir/logs/train.log"
