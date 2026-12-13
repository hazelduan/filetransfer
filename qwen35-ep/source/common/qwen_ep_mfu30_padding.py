"""Use larger collectives for the two logical padding chunks when every row fits."""

from dataclasses import dataclass
import json
import os
from pathlib import Path
from types import MethodType

import torch

import qwen_ep_v1_fast as ep


@dataclass(frozen=True)
class Dispatch:
    source: ep.Plan
    positions: torch.Tensor
    weights: torch.Tensor
    experts: ep.LocalExperts
    gather: ep.GatherLayout | None


def make_dispatch(block, tokens):
    original = ep.make_plan(block, tokens)
    if original is None or original.merged is None:
        return None
    world = block.ep_size
    # Each peer's occupied rows in each logical chunk form two adjoining parts
    # of one message. The original capacity and logical assignment apply first.
    positions = torch.cat([c.positions.view(world, -1) for c in original.chunks], dim=1)
    weights = torch.cat([c.weights.view(world, -1) for c in original.chunks], dim=1)
    ids = torch.cat([c.local.local_experts[c.local.inverse].view(world, -1)
                     for c in original.chunks], dim=1)
    local = ep.local_plan(block, ids.flatten(), ('coalesced-padding', len(tokens)))
    if not ep.no_overflow(block, local):
        return None
    gather = None
    if block._padding_gather:
        gather = ep.gather_layout(block, positions, local.order, len(tokens), block.gate.top_k)
        if gather is None or gather.pack is not None:
            raise ValueError('The padded All-Gather recipe requires one assignment to every peer per token')
    return Dispatch(original, positions.flatten(), weights.flatten(), local, gather)


def record(block, plan):
    ep.record_plan(block, plan.source)
    path = Path(os.environ['BENCH_RECEIPT_DIR']) / f'transport.rank{block.rank}.json'
    receipt = json.loads(path.read_text(encoding='utf-8'))
    receipt.update(token_collectives='all_gather/reduce_scatter' if plan.gather else 'all_to_all',
                   padding_collectives_per_phase=1, logical_chunk_capacity_preserved=True)
    path.write_text(json.dumps(receipt) + '\n', encoding='utf-8')
    if block.rank == 0:
        print(f"[customer-ep-padding] collective={receipt['token_collectives']} logical_chunks={len(plan.source.chunks)}",
              flush=True)


def forward(block, hidden):
    batch, sequence, size = hidden.shape
    tokens = hidden.reshape(batch * sequence, size)
    key = (tokens.shape, tokens.device, tokens.dtype, block.ep_size, block.rank,
           block.num_experts, block.gate.top_k, block.nchunks, block.pad_mult)
    if key not in block._padding_dispatches:
        plan = make_dispatch(block, tokens)
        block._padding_dispatches[key] = plan
        if plan is not None:
            record(block, plan)
    plan = block._padding_dispatches[key]
    if plan is None:
        return block._padding_original(hidden)

    block.last_probs, block.last_topk = plan.source.probs, plan.source.topk
    _, _, accelerator, communication_stream, exchange = block._v1_fast_ops
    if plan.gather is not None:
        events = []
        received = ep._GatherTokens.apply(tokens, block.group, block.ep_size, accelerator, communication_stream, events)
    shared = block.shared_expert(tokens)
    shared = torch.sigmoid(block.shared_expert_gate(tokens)) * shared

    if plan.gather is not None:
        accelerator.current_stream().wait_event(events[0])
        local = plan.experts
        expert_out = block._bucket_bmm(received[plan.gather.order], local.local_experts, local.local_counts)
        weighted = expert_out[plan.gather.restore] * (1.0 / block.gate.top_k)
        output = ep._ReduceTokens.apply(weighted, block.group, len(tokens))
    else:
        width = plan.source.wire_width * len(plan.source.chunks)
        splits = [width] * block.ep_size
        received = exchange.apply(tokens[plan.positions], splits, splits, block.group)
        local = ep.apply_experts(block, received, plan.experts)
        returned = exchange.apply(local, splits, splits, block.group)
        output = torch.zeros_like(tokens)
        output.index_add_(0, plan.positions, returned * plan.weights.unsqueeze(-1))
    return (output + shared).view(batch, sequence, size)


def activate(blocks):
    pattern = os.environ.get('BENCH_EP_PAD_TRANSPORT', 'chunk')
    if pattern == 'chunk':
        return
    dispatches = {}
    for block in blocks:
        if block.expert_impl == 'chunk' and block.routing == 'uniform':
            block._padding_gather = pattern == 'gather'
            block._padding_dispatches = dispatches
            block._padding_original = block.forward
            block.forward = MethodType(forward, block)
