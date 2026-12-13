#!/usr/bin/env python3
"""Reproduce the customer EP useful-model MFU from all rank receipts."""

import argparse
import json
import math
from pathlib import Path
import re


USEFUL_FLOPS_PER_SEQUENCE = {2464: 44722461081600.0, 10144: 203272814592000.0}
PEAK_BF16_TFLOPS = 432
WARMUP = 5


def load_steps(directories):
    ranks = {}
    for directory in directories:
        direct = directory / 'logs' / 'receipts'
        for path in (direct if direct.is_dir() else directory).glob('steps.rank*.jsonl'):
            rank = int(re.fullmatch(r'steps\.rank(\d+)\.jsonl', path.name)[1])
            if rank in ranks:
                raise ValueError(f'Duplicate rank {rank}. Pass each node directory once.')
            ranks[rank] = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    return ranks


def measure(rank_steps, last_step=None):
    if not rank_steps or any(not steps for steps in rank_steps.values()):
        raise ValueError('Each rank needs step receipts.')
    world = next(iter(rank_steps.values()))[0]['world']
    if world not in (8, 16) or set(rank_steps) != set(range(world)):
        raise ValueError(f'Expected all {world} ranks, found {sorted(rank_steps)}.')
    last_common = min(map(len, rank_steps.values()))
    if last_step is not None and last_step > last_common:
        raise ValueError(f'Requested step {last_step} exceeds the last common step {last_common}.')
    end = last_common if last_step is None else last_step
    if end <= WARMUP:
        raise ValueError(f'At least {WARMUP + 1} common completed steps are required.')
    first = rank_steps[0][0]
    seq, gas = first['sequence'], first['gas']
    if seq not in USEFUL_FLOPS_PER_SEQUENCE or gas * world != 64:
        raise ValueError(f'Unsupported benchmark geometry: SEQ {seq}, GAS {gas}, {world} ranks.')
    for rank, rows in rank_steps.items():
        rows = rows[:end]
        if [r['step'] for r in rows] != list(range(1, end + 1)):
            raise ValueError(f'Non-contiguous or duplicated steps on rank {rank}.')
        if any((r['sequence'],r['gas'],r['world']) != (seq,gas,world) for r in rows):
            raise ValueError(f'Input geometry changed on rank {rank}.')
        if any(not all(math.isfinite(r[k]) for k in ('ce','aux','epoch')) for r in rows):
            raise ValueError(f'Non-finite receipt on rank {rank}.')
        if any(b['epoch'] <= a['epoch'] for a,b in zip(rows, rows[1:])):
            raise ValueError(f'Non-increasing timestamps on rank {rank}.')
    timed = end - WARMUP
    elapsed = max(r[end-1]['epoch'] - r[WARMUP-1]['epoch'] for r in rank_steps.values())
    step_time = elapsed / timed
    model_flops_per_step = USEFUL_FLOPS_PER_SEQUENCE[seq] * 64
    peak = max(r['peak_bytes'] for rows in rank_steps.values() for r in rows[:end])
    return {
        'cards':world, 'seq':seq, 'gas':gas, 'mbs':1, 'last_common_step':last_common,
        'end_step':end, 'steady_steps':timed, 'steady_seconds_per_step':step_time,
        'global_input_tokens_per_second':seq * 64 / step_time, 'peak_allocated_gib_per_card':peak / 2**30,
        'mfu_percent':100 * model_flops_per_step / (world * PEAK_BF16_TFLOPS * 1e12 * step_time),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('rank_dirs', nargs='+', type=Path, help='One run directory per node.')
    parser.add_argument('--last-step', type=int, help='Common endpoint for an exact historical window.')
    args = parser.parse_args()
    try:
        result = measure(load_steps(args.rank_dirs), args.last_step)
    except (KeyError, TypeError, ValueError) as exc:
        parser.error(str(exc))
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == '__main__':
    main()
