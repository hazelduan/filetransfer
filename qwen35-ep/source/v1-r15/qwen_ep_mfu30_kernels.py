"""Internal NPU kernels for the fixed-configuration customer EP benchmark."""

import json
import os
from contextlib import contextmanager, nullcontext
from contextvars import ContextVar
from pathlib import Path
from types import MethodType

import torch
from torch import nn
import torch.nn.functional as F


_PROJECTION_REPLAY_REPORTED = False
_GDN_PROJECTIONS = ContextVar('gdn_checkpoint_projections', default=None)


@contextmanager
def combined_context(first, second):
    with first, second:
        yield


@contextmanager
def projection_context(entries, replay):
    state = _GDN_PROJECTIONS.set((iter(entries) if replay else entries, replay))
    try:
        yield
    finally:
        _GDN_PROJECTIONS.reset(state)


def checkpoint_contexts(replay):
    from qwen_ep_v1_fast import checkpoint_contexts as exchange_contexts

    entries = []
    compute = projection_context(entries, False), projection_context(entries, True)
    communication = exchange_contexts(replay) if replay != 'none' else (nullcontext(), nullcontext())
    return tuple(combined_context(transport, ops) for transport, ops in zip(communication, compute, strict=True))


class SavedProjection(torch.autograd.Function):
    @staticmethod
    def forward(ctx, hidden, weight, state):
        global _PROJECTION_REPLAY_REPORTED
        ctx.save_for_backward(hidden, weight)
        entries, replay = state
        if replay:
            result = next(entries)
            if result.shape != (*hidden.shape[:-1], weight.shape[0]):
                raise RuntimeError('Checkpoint replay reached an incompatible GDN projection')
            if not _PROJECTION_REPLAY_REPORTED and os.environ.get('RANK') == '0':
                print('[customer-ep-kernels] packed projection reused during checkpoint replay', flush=True)
                _PROJECTION_REPLAY_REPORTED = True
            return result.detach()
        result = F.linear(hidden, weight)
        entries.append(result.detach())
        return result

    @staticmethod
    def backward(ctx, grad_output):
        hidden, weight = ctx.saved_tensors
        rows = grad_output.reshape(-1, grad_output.shape[-1])
        dx = (rows @ weight).view_as(hidden)
        dw = rows.transpose(0, 1) @ hidden.reshape(-1, hidden.shape[-1])
        return dx, dw, None


def project(layer, hidden):
    state = _GDN_PROJECTIONS.get()
    return (F.linear(hidden, layer.weight, layer.bias) if state is None
            else SavedProjection.apply(hidden, layer.weight, state))


def pack_linears(module, names, new_name):
    linears = [getattr(module, name) for name in names]
    assert all(layer.bias is None and layer.in_features == linears[0].in_features for layer in linears)
    widths = tuple(layer.out_features for layer in linears)
    weights = [layer.weight.detach() for layer in linears]
    packed = nn.Linear(linears[0].in_features, sum(widths), bias=False, device='meta', dtype=weights[0].dtype)
    packed.weight = nn.Parameter(torch.cat(weights, dim=0), requires_grad=linears[0].weight.requires_grad)
    for name in names:
        delattr(module, name)
    setattr(module, new_name, packed)
    return widths


def packed_gdn(module, hidden_states, cache_params=None, attention_mask=None, **kwargs):
    from fsdp_turbo.ops.causal_conv1d import causal_conv1d
    from fsdp_turbo.ops.gdn import chunk_gdn
    from transformers.models.qwen3_5_moe.modeling_qwen3_5_moe import apply_mask_to_padding_states

    assert cache_params is None and kwargs.get('past_key_values') is None
    hidden_states = apply_mask_to_padding_states(hidden_states, attention_mask)
    batch, length, _ = hidden_states.shape
    projected = project(module.packed_qkv_gate, hidden_states)
    mixed, gate = projected.split(module.gdn_projection_widths, dim=-1)
    beta, decay = module.packed_decay(hidden_states).chunk(2, dim=-1)
    beta = beta.sigmoid()
    g = -module.A_log.float().exp() * F.softplus(decay.float() + module.dt_bias)
    mixed, _ = causal_conv1d(mixed.contiguous(), module.conv1d.weight.squeeze(1).transpose(0, 1),
                            module.conv1d.bias, activation=module.activation, implementation='ascendc',
                            head_num=mixed.shape[-1] // 128)
    q, k, v = mixed.split((module.key_dim, module.key_dim, module.value_dim), dim=-1)
    q = q.reshape(batch, length, -1, module.head_k_dim)
    k = k.reshape(batch, length, -1, module.head_k_dim)
    v = v.reshape(batch, length, -1, module.head_v_dim)
    result, _ = chunk_gdn(q, k, v, g=g, beta=beta, use_qk_l2norm_in_kernel=True,
                          output_final_state=False, implementation='ascendc')
    result = module.norm(result.reshape(-1, module.head_v_dim), gate.reshape(-1, module.head_v_dim))
    return project(module.out_proj, result.reshape(batch, length, -1))


def one_centered_norm(module, hidden):
    from torch_npu import npu_rms_norm

    result, _ = npu_rms_norm(hidden.float(), 1.0 + module.weight.float(), epsilon=module.eps)
    return result.to(hidden.dtype)


def gated_norm(module, hidden, gate=None):
    from torch_npu import npu_rms_norm

    norm, _ = npu_rms_norm(hidden.float(), module.unit_norm_scale, epsilon=module.variance_epsilon)
    return (module.weight * norm.to(hidden.dtype) * F.silu(gate.float())).to(hidden.dtype)


def packed_shared_expert(module, hidden):
    from torch_npu import npu_swiglu

    return module.down_proj(npu_swiglu(project(module.packed_gate_up, hidden), dim=-1))


def input_major_grouped(block, tokens, counts, gate_up, down):
    from fsdp_turbo.ops.moe import grouped_matmul
    from torch_npu import npu_swiglu

    projected = grouped_matmul(tokens, counts, gate_up, weights_layout='input_major')
    return grouped_matmul(npu_swiglu(projected, dim=-1), counts, down, weights_layout='input_major')


def input_major_bmm(block, tokens, gate_up, down):
    gate, up = torch.bmm(tokens, gate_up).chunk(2, dim=-1)
    return torch.bmm(block.act_fn(gate) * up, down)


def pack_expert_weights(block):
    for name in ('gate_up_proj', 'down_proj'):
        current = block.experts_local[name]
        weight = current.detach().transpose(1, 2).contiguous()
        block.experts_local[name] = nn.Parameter(weight, requires_grad=current.requires_grad)
    block._grouped_experts = MethodType(input_major_grouped, block)
    block._experts_bmm = MethodType(input_major_bmm, block)


class HeadLoss(torch.autograd.Function):
    """Compute full-vocabulary CE using larger token chunks and reuse the first head gradient."""

    @staticmethod
    def forward(ctx, hidden, weight, labels, limit):
        hidden_gradient = torch.empty_like(hidden)
        weight_gradient = None
        loss = hidden.new_zeros((), dtype=torch.float32)
        classifier = weight.detach().requires_grad_(True)
        for start in range(0, len(labels), limit):
            stop = start + limit
            with torch.enable_grad():
                features = hidden[start:stop].detach().requires_grad_(True)
                logits = F.linear(features, classifier).float()
                piece = F.cross_entropy(logits, labels[start:stop], reduction='sum') / len(labels)
                dx, dw = torch.autograd.grad(piece, (features, classifier))
            hidden_gradient[start:stop].copy_(dx)
            if weight_gradient is None:
                weight_gradient = dw
            else:
                weight_gradient.add_(dw)
            loss.add_(piece.detach())
            del logits, piece, dx, dw
        ctx.save_for_backward(hidden_gradient, weight_gradient)
        return loss

    @staticmethod
    def backward(ctx, scale):
        dx, dw = ctx.saved_tensors
        return dx * scale, dw * scale, None, None


class TiledHeadLoss(torch.autograd.Function):
    """Keep the projection in BF16 and turn it into the CE adjoint in place."""

    @staticmethod
    def forward(ctx, hidden, weight, labels, limit):
        import triton
        from fsdp_turbo.ops.triton.chunkloss_cce_kernels import _bwd_tile_kernel, _fwd_tile_kernel

        normalizer = labels.numel()
        hidden_gradient = torch.empty_like(hidden)
        weight_gradient = None
        loss = hidden.new_zeros((), dtype=torch.float32)
        for start in range(0, normalizer, limit):
            features = hidden[start:start + limit]
            targets = labels[start:start + limit]
            logits = F.linear(features, weight).contiguous()
            rows, vocabulary = logits.shape
            max_logit = logits.new_full((rows,), -float('inf'), dtype=torch.float32)
            partition = torch.zeros_like(max_logit)
            correct = torch.zeros_like(max_logit)
            tiles = [logits[:, offset:offset + 32768] for offset in range(0, vocabulary, 32768)]
            grid = (triton.cdiv(rows, 32),)
            for index, tile in enumerate(tiles):
                _fwd_tile_kernel[grid](tile, targets, max_logit, partition, correct, rows, tile.shape[1],
                                       index * 32768, tile.stride(0), IGNORE_INDEX=-100, BR=32, BV=256, num_warps=8)
            lse = max_logit + partition.log()
            loss.add_(torch.where(targets == -100, 0.0, lse - correct).sum() / normalizer)
            for index, tile in enumerate(tiles):
                _bwd_tile_kernel[grid](tile, targets, lse, rows, tile.shape[1], index * 32768, tile.stride(0),
                                       IGNORE_INDEX=-100, BR=32, BV=256, num_warps=8)
            hidden_gradient[start:start + limit].copy_(torch.mm(logits, weight) / normalizer)
            dw = torch.mm(logits.transpose(0, 1), features) / normalizer
            if weight_gradient is None:
                weight_gradient = dw
            else:
                weight_gradient.add_(dw)
            del tiles, tile, logits, dw
        ctx.save_for_backward(hidden_gradient, weight_gradient)
        return loss

    backward = staticmethod(HeadLoss.backward)


def customer_head_loss(hidden, labels, head, chunk, reference):
    recipe = os.environ.get('BENCH_EP_SPEED', 'packed-head')
    if (recipe not in {'packed-head', 'head', 'fused-head', 'gather-fused', 'packed-head-major', 'packed-tiled-head'}
            or not hidden.requires_grad or not head.weight.requires_grad):
        return reference(hidden, labels, head, chunk)
    targets = labels[:, 1:].reshape(-1).contiguous()
    features = hidden[:, :-1, :].reshape(-1, hidden.shape[-1])
    if recipe == 'packed-tiled-head':
        return TiledHeadLoss.apply(features, head.weight, targets, 4096)
    if recipe == 'fused-head':
        from fsdp_turbo.memory.chunk_loss.chunkloss_cce_fused import chunk_loss_cce_fused

        return chunk_loss_cce_fused(features, head.weight, targets, vt=8192, seq_chunk_size=4096) / targets.numel()
    return HeadLoss.apply(features, head.weight, targets, 4096)


def activate(model, blocks):
    recipe = os.environ.get('BENCH_EP_SPEED', 'packed-head')
    text = model.model.language_model
    cache_projections = os.environ.get('BENCH_EP_GDN_CHECKPOINT', '0') == '1'
    packed_gdn_count = shared_count = norm_count = gated_norm_count = 0
    if recipe in {'packed-head', 'packed', 'gather-fused', 'packed-head-major', 'packed-tiled-head'}:
        for layer in text.layers:
            if hasattr(layer, 'linear_attn'):
                gdn = layer.linear_attn
                gdn.gdn_projection_widths = pack_linears(gdn, ('in_proj_qkv', 'in_proj_z'), 'packed_qkv_gate')
                pack_linears(gdn, ('in_proj_b', 'in_proj_a'), 'packed_decay')
                gdn.forward = MethodType(packed_gdn, gdn)
                if hasattr(gdn.norm, 'variance_epsilon'):
                    gdn.norm.register_buffer('unit_norm_scale', torch.ones_like(gdn.norm.weight, dtype=torch.float32),
                                             persistent=False)
                    gdn.norm.forward = MethodType(gated_norm, gdn.norm)
                    gated_norm_count += 1
                packed_gdn_count += 1
        for block in blocks:
            shared = block.shared_expert
            if shared.config.hidden_act == 'silu':
                pack_linears(shared, ('gate_proj', 'up_proj'), 'packed_gate_up')
                shared.forward = MethodType(packed_shared_expert, shared)
                shared_count += 1
        norms = [text.norm]
        for layer in text.layers:
            norms.extend((layer.input_layernorm, layer.post_attention_layernorm))
            if hasattr(layer, 'self_attn'):
                norms.extend((layer.self_attn.q_norm, layer.self_attn.k_norm))
                if cache_projections and layer.self_attn.q_proj.bias is None:
                    query = layer.self_attn.q_proj
                    query.forward = MethodType(project, query)
        for module in norms:
            assert hasattr(module, 'eps') and module.weight.ndim == 1
            module.forward = MethodType(one_centered_norm, module)
            norm_count += 1
    if recipe == 'gather-fused':
        from qwen_ep_v1_fast import grouped_swiglu

        for block in blocks:
            block._grouped_experts = MethodType(grouped_swiglu, block)
    if recipe in {'packed-head-major', 'packed-tiled-head'}:
        for block in blocks:
            assert block.expert_impl in {'chunk', 'bmm'}
            pack_expert_weights(block)
    receipt = dict(recipe=recipe, packed_gdn_layers=packed_gdn_count, packed_shared_experts=shared_count,
                   native_rmsnorms=norm_count, native_gated_rmsnorms=gated_norm_count,
                   expert_weights_input_major=recipe in {'packed-head-major', 'packed-tiled-head'},
                   projection_checkpoint=(['gdn_input', 'gdn_output', 'shared_expert_gate_up', 'attention_query']
                                          if cache_projections else []))
    directory = Path(os.environ['BENCH_RECEIPT_DIR'])
    rank = int(os.environ['RANK'])
    (directory / f'kernels.rank{rank}.json').write_text(json.dumps(receipt) + '\n', encoding='utf-8')
    if rank == 0:
        print('[customer-ep-kernels] ' + json.dumps(receipt), flush=True)
