#!/bin/bash
# ============================================================
# NVLink 带宽实时监控（针对 H200，8 卡，18 link/GPU）
# 原理: nvidia-smi nvlink -gt d 返回累计 KiB 计数器，
#       两次采样做差分 / 间隔时间 = 实际带宽
# 用法:
#   bash nvlink_bw.sh                # 每 2 秒刷新，无限循环
#   bash nvlink_bw.sh 5              # 每 5 秒刷新
#   bash nvlink_bw.sh 2 10           # 每 2 秒采样，共 10 次后退出
#   bash nvlink_bw.sh 0.5 60         # 细窗抓瞬时尖峰（训练跑起来后另开终端）
# ============================================================

INTERVAL=${1:-2}
COUNT=${2:-0}        # 0 = 无限循环
PEAK_GB=900          # H200 NVLink 双向聚合峰值 (GB/s)，Util% 基准

sample() {
    nvidia-smi nvlink -gt d | awk '
        /^GPU/ {gpu=$2; gsub(/:/,"",gpu); next}
        /Data Tx:/ {tx[gpu]+=$5}
        /Data Rx:/ {rx[gpu]+=$5}
        END {for (g in tx) printf "%d %d %d\n", g, tx[g], rx[g]}
    ' | sort -n
}

n=0
while :; do
    S1=$(sample); T1=$(date +%s.%N)
    sleep "$INTERVAL"
    S2=$(sample); T2=$(date +%s.%N)
    EL=$(awk -v a="$T1" -v b="$T2" 'BEGIN{printf "%.2f", b-a}')

    declare -A TX RX
    while read -r g t r; do TX[$g]=$t; RX[$g]=$r; done <<< "$S1"

    printf "\n[%s] 间隔 %.2fs   %-4s %10s %10s %10s %8s\n" \
        "$(date +%H:%M:%S)" "$EL" "GPU" "TX_GB/s" "RX_GB/s" "TOT_GB/s" "Util%"
    sum=0
    while read -r g t r; do
        dt=$(( t - TX[$g] )); dr=$(( r - RX[$g] ))
        read tb rb sb up <<< "$(awk -v dt=$dt -v dr=$dr -v el="$EL" -v p=$PEAK_GB \
            'BEGIN{tb=dt/1048576/el; rb=dr/1048576/el; sb=tb+rb;
                   printf "%.1f %.1f %.1f %.0f", tb, rb, sb, sb/p*100}')"
        printf "                     %-4s %10s %10s %10s %7s%%\n" "$g" "$tb" "$rb" "$sb" "$up"
        sum=$(awk -v a=$sum -v b=$sb 'BEGIN{printf "%.1f", a+b}')
    done <<< "$S2"
    printf "                     %-4s %10s %10s %10s %7s%%\n" "SUM" "" "" "$sum" \
        "$(awk -v s=$sum -v p=$PEAK_GB 'BEGIN{printf "%.0f", s/p*100}')"
    unset TX RX

    n=$((n+1))
    [ "$COUNT" -gt 0 ] && [ "$n" -ge "$COUNT" ] && break
done
