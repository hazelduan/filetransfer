#!/bin/bash
# combined sampler: avg power / avg util / avg mem% / nvlink GB/s (per interval, per gpu avg)
# usage: monitor.sh <interval_sec> <count> <tag>
INTERVAL=${1:-5}
COUNT=${2:-60}
TAG=${3:-run}
OUT=$(dirname "$0")/mon_${TAG}.log
PEAK_GB=900

sample_nvlink() {
    nvidia-smi nvlink -gt d | awk '
        /^GPU/ {gpu=$2; gsub(/:/,"",gpu); next}
        /Data Tx:/ {tx[gpu]+=$5}
        /Data Rx:/ {rx[gpu]+=$5}
        END {for (g in tx) printf "%d %d %d\n", g, tx[g], rx[g]}
    ' | sort -n
}

N1=$(sample_nvlink)
T1=$(date +%s.%N)
n=0
echo "time elapsed_s avg_power_W avg_util_% avg_mem% nvlink_GBps_per_gpu" > "$OUT"
while [ $n -lt $COUNT ]; do
    sleep "$INTERVAL"
    N2=$(sample_nvlink)
    T2=$(date +%s.%N)
    P=$(nvidia-smi --query-gpu=power.draw,utilization.gpu,memory.used --format=csv,noheader,nounits | awk '{p+=$1;u+=$2;m+=$3} END {printf "%.0f %.0f %.1f", p/8, u/8, m/8/143771*100}')
    EL=$(awk -v a="$T1" -v b="$T2" 'BEGIN{printf "%.1f", b-a}')
    T1=$T2
    declare -A TX
    while read -r g t r; do TX[$g]=$t; done <<< "$N1"
    tot=0
    while read -r g t r; do
        dt=$(( t - TX[$g] ))
        tb=$(awk -v dt=$dt -v el="$EL" 'BEGIN{printf "%.1f", dt/1048576/el}')
        tot=$(awk -v a=$tot -v b=$tb 'BEGIN{printf "%.1f", a+b}')
    done <<< "$N2"
    avg=$(awk -v t=$tot 'BEGIN{printf "%.1f", t/8}')
    unset TX
    echo "$(date +%H:%M:%S) $EL $P $avg" >> "$OUT"
    N1=$N2
    n=$((n+1))
done
echo "monitor done: $OUT"
