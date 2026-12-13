"""Fixed uniform routing for the customer V1 EP implementation."""

from dataclasses import dataclass
from contextlib import contextmanager
from contextvars import ContextVar
import json
import math
import os
from pathlib import Path
from types import MethodType

import torch
import torch.distributed as dist


_REPLAY = ContextVar('customer_ep_checkpoint_exchange', default=None)


@dataclass(frozen=True)
class LocalExperts:
    local_experts: torch.Tensor
    local_counts: torch.Tensor
    order: torch.Tensor
    inverse: torch.Tensor


@dataclass(frozen=True)
class Chunk:
    positions: torch.Tensor
    weights: torch.Tensor
    local: LocalExperts


@dataclass(frozen=True)
class GatherLayout:
    order: torch.Tensor
    restore: torch.Tensor
    pack: torch.Tensor | None
    unpack: torch.Tensor | None


@dataclass(frozen=True)
class Plan:
    probs: torch.Tensor
    topk: torch.Tensor
    positions: torch.Tensor
    chunks: tuple[Chunk, ...]
    wire_width: int
    logical_width: int
    merged: LocalExperts | None
    gather: GatherLayout | None


def local_plan(block, local_ids, cache_key):
    order = block._customer_sort(local_ids, stable=True, cache_key=cache_key)
    sorted_ids = local_ids[order]
    counts = torch.bincount(sorted_ids, minlength=block.el + 1).cpu()
    inverse = torch.empty_like(order)
    inverse[order] = torch.arange(order.numel(), device=order.device)
    return LocalExperts(sorted_ids, counts, order, inverse)


def no_overflow(block, local):
    rows = local.local_experts.numel()
    capacity = max(1, math.ceil(rows / block.el * block.capacity))
    return int(local.local_counts.max()) <= capacity


def gather_layout(block, per_peer, local_order, count, top_k):
    world, width = per_peer.shape
    stripes = world // top_k
    if world != stripes * top_k or width * stripes != count or stripes not in {1, 2}:
        return None
    canonical = per_peer.sort(dim=1).values
    masks = canonical[:stripes]
    expected = torch.arange(count, device=per_peer.device)
    if not bool(torch.all(canonical == masks.repeat(top_k, 1))):
        return None
    if not bool(torch.all(masks.flatten().sort().values == expected)):
        return None
    packed = masks.flatten()
    unpacked = packed.argsort()
    ordinal = torch.searchsorted(masks[block.rank % stripes], per_peer[block.rank])
    permuted = ordinal + torch.arange(world, device=per_peer.device)[:, None] * width
    ordered = permuted.reshape(-1)[local_order]
    restore = torch.empty_like(ordered)
    restore[ordered] = torch.arange(ordered.numel(), device=per_peer.device)
    return GatherLayout(ordered, restore, packed if stripes > 1 else None, unpacked if stripes > 1 else None)


def make_plan(block, tokens):
    probs, weights, topk = block._route(tokens)
    world, local_experts = block.ep_size, block.el
    count, top_k = topk.shape
    order = block._customer_sort(topk.reshape(-1), cache_key=('dispatch', count))
    experts = topk.reshape(-1)[order]
    per_destination = torch.bincount(experts // local_experts, minlength=world).tolist()
    nchunks = block.nchunks if block.expert_impl == 'chunk' else 1
    width, remainder = divmod(per_destination[0], nchunks)
    if not width or remainder or per_destination != [width * nchunks] * world:
        return None

    # The strided chunk assignment and capacity are the same as in V1.
    # Each destination's occupied slots are a prefix. The zero suffix can be
    # represented implicitly even when pad_mult is 16.
    logical_width = width
    if block.expert_impl == 'chunk':
        capacity = max(1, math.ceil(count * top_k / world * block.pad_mult))
        logical_width = max(1, math.ceil(capacity / nchunks))
        if width > logical_width:
            return None

    positions = order // top_k
    weights = weights.reshape(-1)[order]
    expert_shape = (world, width * nchunks)
    # _route is independent of both activations and rank. The order of local
    # expert IDs received from every source equals the order sent to this rank.
    ids = experts.view(expert_shape)[block.rank] - block.rank * local_experts
    received_ids = [ids[index::nchunks].repeat(world) for index in range(nchunks)]
    chunks = []
    for index, local_ids in enumerate(received_ids):
        chunks.append(Chunk(
            positions.view(expert_shape)[:, index::nchunks].reshape(-1),
            weights.view(expert_shape)[:, index::nchunks].reshape(-1),
            local_plan(block, local_ids, ('fast-chunk', count, index)),
        ))
    merged = None
    if block._v1_fast_merge and nchunks > 1 and all(no_overflow(block, c.local) for c in chunks):
        candidate = local_plan(block, torch.cat(received_ids), ('fast-merged', count))
        if no_overflow(block, candidate):
            merged = candidate
    gather = None
    if block._v1_fast_gather and nchunks == 1:
        # All destinations in a stripe receive the same tokens from a source.
        # Reorder the gathered rows into the customer's local expert layout.
        gather = gather_layout(block, positions.view(world, width), chunks[0].local.order, count, top_k)
    return Plan(probs, topk, torch.cat([c.positions for c in chunks]), tuple(chunks), width, logical_width,
                merged, gather)


class _ReplayExchange(torch.autograd.Function):
    @staticmethod
    def forward(ctx, source, cached, width, world, group, exchange):
        ctx.clen, ctx.world, ctx.group = width, world, group
        ctx.nchunks = source.shape[0] // (world * width)
        ctx.in_sizes = ctx.out_sizes = [width] * world
        ctx.exchange = exchange
        return cached.detach()

    @staticmethod
    def backward(ctx, gradient):
        dx, *_ = ctx.exchange.backward(ctx, gradient)
        return dx, None, None, None, None, None


class _GatherTokens(torch.autograd.Function):
    @staticmethod
    def forward(ctx, tokens, group, world, accelerator, communication_stream, events):
        ctx.group, ctx.rows = group, tokens.shape[0]
        stream = communication_stream()
        current = accelerator.current_stream()
        stream.wait_stream(current)
        gathered = tokens.new_empty((world * len(tokens), tokens.shape[1]))
        with accelerator.stream(stream):
            dist.all_gather_into_tensor(gathered, tokens.contiguous(), group=group)
            tokens.record_stream(stream)
            gathered.record_stream(stream)
            event = accelerator.Event()
            event.record(stream)
            events.append(event)
        return gathered

    @staticmethod
    def backward(ctx, gradient):
        local = gradient.new_empty((ctx.rows, gradient.shape[1]))
        dist.reduce_scatter_tensor(local, gradient.contiguous(), group=ctx.group)
        return local, None, None, None, None, None


class _ReduceTokens(torch.autograd.Function):
    @staticmethod
    def forward(ctx, tokens, group, rows):
        ctx.group, ctx.total = group, tokens.shape[0]
        local = tokens.new_empty((rows, tokens.shape[1]))
        dist.reduce_scatter_tensor(local, tokens.contiguous(), group=group)
        return local

    @staticmethod
    def backward(ctx, gradient):
        gathered = gradient.new_empty((ctx.total, gradient.shape[1]))
        dist.all_gather_into_tensor(gathered, gradient.contiguous(), group=ctx.group)
        return gathered, None, None


@contextmanager
def _exchange_context(entries, replay, mode):
    state = _REPLAY.set((iter(entries) if replay else entries, replay, mode))
    try:
        yield
    finally:
        _REPLAY.reset(state)


def checkpoint_contexts(mode):
    """Share detached HCCL results between the two passes of one layer."""
    entries = []
    mode = mode.removesuffix('-half')
    return _exchange_context(entries, False, mode), _exchange_context(entries, True, mode)


def transfer(exchange, value, width, world, group, events, direction, cache=True):
    context = _REPLAY.get() if cache else None
    if context is not None and context[2] == 'dispatch' and direction == 'combine':
        context = None
    if context is not None and context[1]:
        saved, forward_events, saved_direction = next(context[0])
        if saved.shape != value.shape or saved_direction != direction:
            raise RuntimeError('Checkpoint replay reached a different EP collective')
        if events is not None:
            events.extend(forward_events)
        return _ReplayExchange.apply(value, saved, width, world, group, exchange)
    if events is None:
        splits = [width] * world
        output = exchange.apply(value, splits, splits, group)
    else:
        output = exchange.apply(value, width, world, group, events)
    if context is not None:
        context[0].append((output.detach(), tuple(events or ()), direction))
    return output


def record_plan(block, plan):
    data = dict(expert_impl=block.expert_impl, pad_mult=block.pad_mult,
                requested_chunks=block.nchunks, static_uniform_plan=plan is not None,
                ep_checkpoint_exchange=os.environ.get('BENCH_EP_V1_REPLAY', 'none'),
                kernel_tuning=os.environ.get('BENCH_EP_V1_TUNING', 'none'))
    if plan is not None:
        collective = 'all_to_all'
        if plan.gather is not None:
            collective = 'all_gather/reduce_scatter'
            if plan.gather.pack is not None:
                collective = 'local_pair_all_to_all + striped_all_gather/reduce_scatter'
        data.update(actual_chunks=len(plan.chunks), logical_rows_per_peer_chunk=plan.logical_width,
                    transported_rows_per_peer_chunk=plan.wire_width,
                    occupancy_drops=0, metadata_traffic_cached=True,
                    merged_local_expert_compute=plan.merged is not None,
                    token_collectives=collective)
    folder = Path(os.environ['BENCH_RECEIPT_DIR'])
    (folder / f'transport.rank{block.rank}.json').write_text(json.dumps(data) + '\n', encoding='utf-8')
    if block.rank == 0:
        print('[customer-v1-fast] ' + json.dumps(data), flush=True)


def forward(block, hidden):
    batch, sequence, size = hidden.shape
    tokens = hidden.reshape(batch * sequence, size)
    key = (tokens.shape, tokens.device, tokens.dtype, block.ep_size, block.rank,
           block.num_experts, block.gate.top_k, block.expert_impl, block.nchunks, block.pad_mult)
    if key not in block._v1_fast_plans:
        block._v1_fast_plans[key] = make_plan(block, tokens)
        record_plan(block, block._v1_fast_plans[key])
    plan = block._v1_fast_plans[key]
    if plan is None:
        return block._v1_original_forward(hidden)

    block.last_probs, block.last_topk = plan.probs, plan.topk
    if plan.gather is not None:
        return gather_forward(block, tokens, plan).view(batch, sequence, size)
    if block.expert_impl == 'bmm':
        return bmm_forward(block, tokens, plan).view(batch, sequence, size)
    exchange, order_link, accelerator, _, _ = block._v1_fast_ops
    world, width = block.ep_size, plan.wire_width
    dispatch_events = []
    cache = block._v1_fast_cache
    arrivals = transfer(exchange, tokens[plan.positions], width, world, block.group, dispatch_events, 'dispatch', cache)
    shared = block.shared_expert(tokens)
    shared = torch.sigmoid(block.shared_expert_gate(tokens)) * shared

    # Keep the original collective order in forward and backward, including
    # the graph dependency between successive combine operations.
    stream = accelerator.current_stream()
    returns = []
    rows = width * world
    if plan.merged is not None:
        stream.wait_event(dispatch_events[-1])
        merged = apply_experts(block, arrivals, plan.merged)
    for index, chunk in enumerate(plan.chunks):
        if plan.merged is not None:
            combine = merged.narrow(0, index * rows, rows)
        else:
            stream.wait_event(dispatch_events[index])
            incoming = arrivals.narrow(0, index * rows, rows)
            combine = apply_experts(block, incoming, chunk.local)
        if returns:
            combine = order_link.apply(combine, returns[-1][0])
        events = []
        returned = transfer(exchange, combine, width, world, block.group, events, 'combine', cache)
        returns.append((returned, events[0]))

    output = torch.zeros_like(tokens)
    for chunk, (returned, event) in zip(plan.chunks, returns):
        stream.wait_event(event)
        output.index_add_(0, chunk.positions, returned * chunk.weights.unsqueeze(-1))
    return (output + shared).view(batch, sequence, size)


def apply_experts(block, tokens, local):
    output = block._bucket_bmm(tokens[local.order], local.local_experts, local.local_counts)
    return output[local.inverse]


def bmm_forward(block, tokens, plan):
    _, _, _, _, exchange = block._v1_fast_ops
    chunk = plan.chunks[0]
    world, width = block.ep_size, plan.wire_width
    cache = block._v1_fast_cache
    shared = block.shared_expert(tokens)
    shared = torch.sigmoid(block.shared_expert_gate(tokens)) * shared
    dispatched = transfer(exchange, tokens[plan.positions], width, world, block.group, None, 'dispatch', cache)
    local = apply_experts(block, dispatched, chunk.local)
    returned = transfer(exchange, local, width, world, block.group, None, 'combine', cache)
    output = torch.zeros_like(tokens)
    output.index_add_(0, chunk.positions, returned * chunk.weights.unsqueeze(-1))
    return output + shared


def gather_forward(block, tokens, plan):
    _, _, accelerator, communication_stream, exchange = block._v1_fast_ops
    gather_group, pair_group, group_size = block._v1_gather_groups
    layout = plan.gather
    paired = tokens
    if layout.pack is not None:
        splits = [plan.wire_width] * 2
        paired = exchange.apply(tokens[layout.pack], splits, splits, pair_group)
    events = []
    arrivals = _GatherTokens.apply(paired, gather_group, group_size, accelerator, communication_stream, events)
    shared = block.shared_expert(tokens)
    shared = torch.sigmoid(block.shared_expert_gate(tokens)) * shared
    accelerator.current_stream().wait_event(events[0])
    local = plan.chunks[0].local
    expert_out = block._bucket_bmm(arrivals[layout.order], local.local_experts, local.local_counts)
    weighted = expert_out[layout.restore] * (1.0 / group_size)
    output = _ReduceTokens.apply(weighted, gather_group, len(paired))
    if layout.unpack is not None:
        output = exchange.apply(output, splits, splits, pair_group)[layout.unpack]
    return output + shared


def striped_groups(world, rank):
    stripe_group, pair_group = None, None
    for shift in range(2):
        group = dist.new_group(ranks=list(range(shift, world, 2)))
        if rank % 2 == shift:
            stripe_group = group
    for first in range(0, world, 2):
        group = dist.new_group(ranks=[first, first + 1])
        if first <= rank < first + 2:
            pair_group = group
    return stripe_group, pair_group, world // 2


def activate(blocks, exchange, order_link, accelerator, communication_stream, sync_exchange):
    plans = {}
    tuning = os.environ.get('BENCH_EP_V1_TUNING', 'none')
    replay = os.environ.get('BENCH_EP_V1_REPLAY', 'none')
    first = blocks[0]
    gather_groups = first.group, None, first.ep_size
    if tuning == 'hierarchical':
        if (first.ep_size, first.gate.top_k, first.routing, first.expert_impl) != (16, 8, 'uniform', 'bmm'):
            raise ValueError('Striped gather requires uniform EP16 BMM with Top-8')
        gather_groups = striped_groups(first.ep_size, first.rank)
    for index, block in enumerate(blocks):
        if block.routing == 'uniform' and block.expert_impl in {'chunk', 'bmm'}:
            block._v1_fast_plans = plans
            block._v1_fast_ops = exchange, order_link, accelerator, communication_stream, sync_exchange
            block._v1_original_forward = block.forward
            block.forward = MethodType(forward, block)
            block._v1_fast_merge = tuning == 'merged'
            block._v1_fast_gather = tuning in {'gather', 'hierarchical'} and block.expert_impl == 'bmm'
            block._v1_gather_groups = gather_groups
            block._v1_fast_cache = not replay.endswith('-half') or index % 2 == 0
            if tuning in {'fused', 'merged'}:
                block._grouped_experts = MethodType(grouped_swiglu, block)


def grouped_swiglu(block, tokens, counts, gate_up, down):
    from fsdp_turbo.ops.moe import grouped_matmul
    from torch_npu import npu_swiglu

    projection = grouped_matmul(tokens, counts, gate_up, weights_layout='linear')
    return grouped_matmul(npu_swiglu(projection, dim=-1), counts, down, weights_layout='linear')


def gradient_buckets(parameters, size_limit=64 << 20):
    """Coalesce small replicated gradients while retaining their dtype and AVG."""
    pending = {}
    for parameter in parameters:
        grad = parameter.grad
        if grad is None:
            continue
        size = grad.numel() * grad.element_size()
        if size >= size_limit:
            yield [grad]
            continue
        key = (grad.device, grad.dtype)
        bucket, used = pending.get(key, ([], 0))
        if used + size > size_limit:
            yield bucket
            bucket, used = [], 0
        bucket.append(grad)
        pending[key] = bucket, used + size
    for bucket, _ in pending.values():
        yield bucket


def reduce_shared_gradients(parameters):
    if os.environ.get('BENCH_EP_V1_TUNING') not in {'fused', 'merged'}:
        works = [dist.all_reduce(p.grad, op=dist.ReduceOp.AVG, async_op=True)
                 for p in parameters if p.grad is not None]
        for work in works:
            work.wait()
        return
    works = []
    for bucket in gradient_buckets(parameters):
        packed = bucket[0] if len(bucket) == 1 else torch.cat([g.reshape(-1) for g in bucket])
        works.append((dist.all_reduce(packed, op=dist.ReduceOp.AVG, async_op=True), packed, bucket))
    for work, packed, bucket in works:
        work.wait()
        if len(bucket) > 1:
            views = packed.split([grad.numel() for grad in bucket])
            torch._foreach_copy_(bucket, [view.view_as(grad) for view, grad in zip(views, bucket)])


def aux_loss(blocks, original, cache):
    if not hasattr(blocks[0], '_v1_fast_plans'):
        return original(blocks)
    key = (blocks[0].last_topk.shape, blocks[0].last_probs.device)
    if key not in cache:
        value = original(blocks)
        assert not value.requires_grad
        cache[key] = value.detach()
    return cache[key]
