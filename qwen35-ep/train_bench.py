import argparse
import json
import math
import os
import time
import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader, DistributedSampler
from deepspeed.accelerator import get_accelerator
import deepspeed
from transformers import (AutoConfig, AutoModelForCausalLM, Qwen3VLForConditionalGeneration,
                          Qwen3VLMoeForConditionalGeneration)

# ===================== Dataset =====================
class MockTextDataset(Dataset):
    def __init__(self, num_samples=2000, seq_len=4096, vocab_size=151936):
        self.num_samples = num_samples
        self.seq_len = seq_len
        self.vocab_size = vocab_size
    def __len__(self):
        return self.num_samples
    def __getitem__(self, idx):
        return {
            "input_ids": torch.randint(0, self.vocab_size, (self.seq_len,)),
            "attention_mask": torch.ones(self.seq_len, dtype=torch.bool),
            "labels": torch.randint(0, self.vocab_size, (self.seq_len,))
        }

class MockVLDataset(Dataset):
    """Mock VL dataset emitting tensors in the format Qwen3-VL expects:
    - pixel_values: (t*h*w, C*temporal_patch_size*patch_size*patch_size) flattened patches
    - image_grid_thw: (num_images, 3) = [[t, h, w]] in patch units
    - input_ids: contains (h/merge)*(w/merge) image placeholder tokens
    """
    def __init__(self, num_samples=2000, seq_len=4096, img_size=384,
                 patch_size=16, temporal_patch_size=2, merge_size=2,
                 image_token_id=151655, vocab_size=151936):
        assert img_size % patch_size == 0, \
            f"img_size {img_size} must be divisible by patch_size {patch_size}"
        assert (img_size // patch_size) % merge_size == 0, \
            f"patch grid must be divisible by merge_size {merge_size}"
        self.num_samples = num_samples
        self.seq_len = seq_len
        self.img_size = img_size
        self.patch_size = patch_size
        self.temporal_patch_size = temporal_patch_size
        self.merge_size = merge_size
        self.image_token_id = image_token_id
        self.vocab_size = vocab_size

        self.grid_h = img_size // patch_size   # patches along H
        self.grid_w = img_size // patch_size   # patches along W
        self.num_patches = self.grid_h * self.grid_w  # t=1 for a static image
        self.patch_dim = 3 * temporal_patch_size * patch_size * patch_size
        self.num_image_tokens = (self.grid_h // merge_size) * (self.grid_w // merge_size)
        # random text tokens must stay below the vision special tokens (image_token_id etc.)
        self.text_token_high = min(image_token_id, vocab_size)
        assert self.num_image_tokens < seq_len

    def __len__(self):
        return self.num_samples
    def __getitem__(self, idx):
        input_ids = torch.randint(0, self.text_token_high, (self.seq_len,))
        input_ids[: self.num_image_tokens] = self.image_token_id
        return {
            "input_ids": input_ids,
            "attention_mask": torch.ones(self.seq_len, dtype=torch.bool),
            "labels": input_ids.clone(),
            "pixel_values": torch.randn((self.num_patches, self.patch_dim), dtype=torch.bfloat16),
            "image_grid_thw": torch.tensor([[1, self.grid_h, self.grid_w]], dtype=torch.long),
        }

def vl_collate_fn(batch):
    """Qwen-VL convention: pixel_values / image_grid_thw are concatenated across
    the batch (flat, no batch dim), while text tensors are stacked."""
    return {
        "input_ids": torch.stack([b["input_ids"] for b in batch]),
        "attention_mask": torch.stack([b["attention_mask"] for b in batch]),
        "labels": torch.stack([b["labels"] for b in batch]),
        "pixel_values": torch.cat([b["pixel_values"] for b in batch], dim=0),
        "image_grid_thw": torch.cat([b["image_grid_thw"] for b in batch], dim=0),
    }

# ===================== Expert Parallelism (EP) =====================
# --ep 模式: world_size 张卡组成一个 EP 组 (ep_size = world_size). 每卡持有
# num_experts/world 个本地专家 (3D 融合权重按 dim0 切片); attention / router /
# shared-expert / embedding / lm_head 全卡复制，优化器边界对复制参数梯度 all-reduce
# (AVG)。token 在卡间经 all_to_all dispatch/combine 迁移 —— 这是 NVLink 流量的
# 主要来源（fwd+bwd 每步 4 次 payload a2a，~50 GB/s/卡 均值 + ~700 GB/s 突发）。
A2A_BYTES = 0  # 每 rank a2a payload 字节数 (tx 侧, fwd+bwd, 含梯度)


class AllToAll(torch.autograd.Function):
    """变长切分 all_to_all 的 autograd 封装 (backward = 交换 split 再做 a2a)。"""
    @staticmethod
    def forward(ctx, x, out_sizes, in_sizes, group):
        global A2A_BYTES
        ctx.in_sizes, ctx.out_sizes, ctx.group = in_sizes, out_sizes, group
        out = x.new_empty((sum(out_sizes),) + tuple(x.shape[1:]))
        dist.all_to_all_single(out, x.contiguous(), out_sizes, in_sizes, group=group)
        A2A_BYTES += x.numel() * x.element_size()
        return out

    @staticmethod
    def backward(ctx, grad_out):
        global A2A_BYTES
        grad_in = grad_out.new_empty((sum(ctx.in_sizes),) + tuple(grad_out.shape[1:]))
        dist.all_to_all_single(grad_in, grad_out.contiguous(), ctx.in_sizes,
                               ctx.out_sizes, group=ctx.group)
        A2A_BYTES += grad_out.numel() * grad_out.element_size()
        return grad_in, None, None, None


_OVF = None  # GPU 侧容量丢弃计数器 (每个 log 周期读一次, 避免每层 host sync)

def _ovf_add(n):
    global _OVF
    if _OVF is None:
        _OVF = torch.zeros(1, dtype=torch.int64, device="cuda")
    _OVF += n

def _ovf_read_reset():
    global _OVF
    if _OVF is None:
        return 0
    v = int(_OVF.item())
    _OVF.zero_()
    return v


# ===================== v5-chunk: 固定容量填充 + comm 流背靠背 a2a =====================
# 思路 (继承自 mockA3BTest/train_bench_ep.py v5):
#   a2a 微基准单发 2.15GiB/rank 只要 5.5ms = 366GiB/s/方向/卡 (峰值 82%) ——
#   线本身不慢, 慢的是"一层 5.5ms a2a 夹心 120ms 计算"的占空比。
#   1) 每目标 rank 容量固定为 pad_mult × 平均行数, 空槽填哨兵 -> 容量与算力解耦,
#      pad_mult 是纯 NVLink 负载旋钮 (哨兵行排序沉底, 专家 GEMM 零算力)。
#   2) a2a 切成 nchunks 份在专用 comm stream 上背靠背发出, 默认流先用事件延迟、
#      把 shared-expert 计算塞进 dispatch 的飞行窗口 -> 线在 MoE 阶段近连续忙。
#   3) 层内只有 dispatch/combine 两个 autograd Function -> 集合通信顺序 =
#      程序顺序 (逐 chunk 独立 Function 在 backward 时各 rank 可能乱序 -> 挂死)。
_COMM_STREAMS = {}

def _comm_stream():
    dev = torch.cuda.current_device()
    s = _COMM_STREAMS.get(dev)
    if s is None:
        s = torch.cuda.Stream(device=dev)
        _COMM_STREAMS[dev] = s
    return s


class _OrderLink(torch.autograd.Function):
    """纯图依赖边: forward 原样返回 y, anchor 只参与建图 (绝不读其数据)。
    用于强制逐 chunk 集合通信的 autograd 执行顺序 (跨 rank 一致), anchor 是
    上一个 chunk 的通信输出 -> 上一个 combine 的 backward 一定排在本 chunk 之后。
    不能用 y + anchor.sum()*0: 默认流会在 anchor (comm 流产出) 落地前读到
    未初始化/NaN 字节, 0×NaN=NaN 污染。"""
    @staticmethod
    def forward(ctx, y, anchor):
        return y
    @staticmethod
    def backward(ctx, g):
        return g, None


class ChunkedA2A(torch.autograd.Function):
    """固定容量 (nchunks, world, clen) 布局的分块 all_to_all。
    forward: 把 nchunks 个子 a2a 在 comm stream 上背靠背排队, 逐 chunk 完成事件
             按顺序塞进 evbox, 默认流只在调用方显式 wait_event 时等待 (交叠由调用方控制)。
    backward: 反序反向 a2a (通信顺序 = 程序顺序, 各 rank 一致)。"""

    @staticmethod
    def forward(ctx, x, clen, world, group, evbox):
        global A2A_BYTES
        nchunks = x.shape[0] // (world * clen)
        s = _comm_stream()
        out = torch.empty_like(x)
        ev0 = torch.cuda.Event()
        ev0.record()                     # 默认流: 输入数据就绪
        s.wait_event(ev0)
        with torch.cuda.stream(s):
            for c in range(nchunks):
                sl = slice(c * world * clen, (c + 1) * world * clen)
                dist.all_to_all_single(out[sl], x[sl], [clen] * world,
                                       [clen] * world, group=group)
                if evbox is not None:
                    ev = torch.cuda.Event()
                    ev.record(s)
                    evbox.append(ev)
            x.record_stream(s)
            out.record_stream(s)
        A2A_BYTES += x.numel() * x.element_size()
        ctx.clen, ctx.world, ctx.group, ctx.nchunks = clen, world, group, nchunks
        return out

    @staticmethod
    def backward(ctx, g):
        global A2A_BYTES
        g = g.contiguous()
        w, clen = ctx.world, ctx.clen
        s = _comm_stream()
        gi = torch.empty_like(g)
        ev0 = torch.cuda.Event()
        ev0.record()
        s.wait_event(ev0)
        with torch.cuda.stream(s):
            for c in range(ctx.nchunks):
                sl = slice(c * w * clen, (c + 1) * w * clen)
                dist.all_to_all_single(gi[sl], g[sl], [clen] * w,
                                       [clen] * w, group=ctx.group)
            g.record_stream(s)
            gi.record_stream(s)
            ev1 = torch.cuda.Event()
            ev1.record(s)
        torch.cuda.current_stream().wait_event(ev1)
        A2A_BYTES += gi.numel() * gi.element_size()
        return gi, None, None, None, None


class EPMoeBlock(nn.Module):
    """把一个 Qwen3_5 MoE block (gate/experts/shared_expert) 改造成 EP 版本。
    forward: 本地算 shared expert + 路由 -> 按目标 rank all_to_all 派发 ->
    本地专家 batched GEMM (bmm, 容量钳制 + 内部重算) -> all_to_all 送还 ->
    加权合并。shared/router 参数保持复制语义 (外层负责梯度 all-reduce)。"""
    def __init__(self, mlp, ep_size, group, routing="uniform",
                 expert_impl="bmm", capacity=1.5, pad_mult=4.0, nchunks=4):
        super().__init__()
        num_experts = mlp.experts.num_experts
        assert num_experts % ep_size == 0, \
            f"{num_experts} experts not divisible by EP={ep_size}"
        self.num_experts = num_experts
        self.el = num_experts // ep_size      # 本地专家数
        self.ep_size = ep_size
        self.rank = dist.get_rank(group)
        self.group = group
        self.routing = routing
        self.expert_impl = expert_impl
        self.capacity = capacity
        self.pad_mult = pad_mult
        self.nchunks = nchunks
        self.act_fn = mlp.experts.act_fn
        # 复制部分 (保持引用, 不做切分)
        self.gate = mlp.gate
        self.shared_expert = mlp.shared_expert
        self.shared_expert_gate = mlp.shared_expert_gate
        # 本地专家分片
        r0, r1 = self.rank * self.el, (self.rank + 1) * self.el
        self.experts_local = nn.ParameterDict({
            "gate_up_proj": nn.Parameter(mlp.experts.gate_up_proj.data[r0:r1].clone()),
            "down_proj": nn.Parameter(mlp.experts.down_proj.data[r0:r1].clone()),
        })
        self.last_probs = None
        self.last_topk = None

    def _route(self, t):
        if self.routing == "real":
            return self.gate(t)   # (probs(T,E), weights(T,k), topk(T,k))
        # uniform: 确定性完美均衡路由 —— 每个专家恰好命中 T*k/E 次、每个目标
        # rank 恰好 T*k/world 行 (demo 压测标准做法; mock 随机数据上真实 router
        # 会塌缩, 时序/负载不稳)
        T, k, E = t.shape[0], self.gate.top_k, self.num_experts
        j = torch.arange(k, device=t.device)
        topk = (torch.arange(T, device=t.device).unsqueeze(1) + j * (E // k)) % E
        weights = torch.full((T, k), 1.0 / k, dtype=t.dtype, device=t.device)
        probs = torch.full((T, E), 1.0 / E, dtype=torch.float32, device=t.device)
        return probs, weights, topk

    def _experts_bmm(self, xb, gu, dn):
        g, u = torch.bmm(xb, gu.transpose(1, 2)).chunk(2, dim=-1)
        return torch.bmm(self.act_fn(g) * u, dn.transpose(1, 2))

    def _bucket_bmm(self, x_loc, e_loc, cnt_cpu=None):
        """固定容量分桶 + batched GEMM (bmm 与 chunk 两条路径共用)。
        输入: 按本地专家 id 升序的 (x_loc, e_loc); 输出逐行 y_loc。
        槽位 cap 专门承接被丢弃的行 -> 不污染合法行, 掉落行输出/梯度精确为 0。
        cnt_cpu: 可选预取的专家计数 (len el+1, CPU), 省去 host sync。"""
        H = x_loc.shape[-1]
        if cnt_cpu is None:
            cnt_cpu = torch.bincount(e_loc.clamp(max=self.el),
                                     minlength=self.el + 1).cpu()   # 1 host sync
        counts = cnt_cpu[:self.el].tolist()
        total = sum(counts)
        off, acc = [], 0
        for v in counts:
            off.append(acc)
            acc += v
        cap = max(1, math.ceil(total / self.el * self.capacity))
        starts = torch.tensor(off, device=x_loc.device)
        posi = torch.arange(total, device=x_loc.device) - starts[e_loc]
        valid = posi < cap
        _ovf_add((~valid).sum())
        posc = posi.clamp(max=cap)
        xb = x_loc.new_zeros((self.el, cap + 1, H))
        xb[e_loc, posc] = x_loc
        yb = torch.utils.checkpoint.checkpoint(
            self._experts_bmm, xb, self.experts_local["gate_up_proj"],
            self.experts_local["down_proj"], use_reentrant=False)
        y_loc = yb[e_loc, posc]
        return torch.where(valid.unsqueeze(-1), y_loc, torch.zeros_like(y_loc))

    def forward(self, x):
        if self.expert_impl == "chunk":
            return self._forward_chunk(x)
        B, S, H = x.shape
        t = x.reshape(B * S, H)
        sh = self.shared_expert(t)
        sh = torch.sigmoid(self.shared_expert_gate(t)) * sh

        probs, weights, topk = self._route(t)
        self.last_probs, self.last_topk = probs, topk
        T, k = topk.shape

        # ---- 按目标 rank 排序分组, 交换每 rank 的行数 ----
        flat_e = topk.reshape(-1)
        pos = torch.arange(T, device=x.device).repeat_interleave(k)
        order = flat_e.argsort()
        e_sorted, pos_sorted = flat_e[order], pos[order]
        x_sorted, w_sorted = t[pos_sorted], weights.reshape(-1)[order]
        send_n = torch.bincount(e_sorted // self.el, minlength=self.ep_size)
        recv_n = torch.empty_like(send_n)
        dist.all_to_all_single(recv_n, send_n, group=self.group)
        sl, rl = send_n.tolist(), recv_n.tolist()

        # ---- dispatch: (rows,H) payload + 专家 id ----
        x_in = AllToAll.apply(x_sorted, rl, sl, self.group)
        e_in = torch.empty(sum(rl), dtype=torch.long, device=x.device)
        dist.all_to_all_single(e_in, e_sorted, rl, sl, group=self.group)

        # ---- 按本地专家 id 排序 ----
        loc = e_in - self.rank * self.el
        lorder = loc.argsort(stable=True)
        e_loc, x_loc = loc[lorder], x_in[lorder]

        if self.expert_impl == "bmm":
            y_loc = self._bucket_bmm(x_loc, e_loc)
        else:  # 串行逐专家 (零额外显存, 慢 ~9x, 仅对照)
            cnt = torch.bincount(e_loc, minlength=self.el)
            off = F.pad(cnt.cumsum(0), (1, 0)).tolist()
            y_loc = torch.empty_like(x_loc)
            gu, dn = self.experts_local["gate_up_proj"], self.experts_local["down_proj"]
            for i in range(self.el):
                s0, s1 = off[i], off[i + 1]
                if s1 == s0:
                    continue
                g, u = F.linear(x_loc[s0:s1], gu[i]).chunk(2, dim=-1)
                y_loc[s0:s1] = F.linear(self.act_fn(g) * u, dn[i])

        # ---- combine: 送还源 rank, 按 (token,k) 加权聚合 ----
        y_in = torch.empty_like(y_loc)
        y_in[lorder] = y_loc
        y_back = AllToAll.apply(y_in, sl, rl, self.group)
        out = torch.zeros_like(t)
        out.index_add_(0, pos_sorted, y_back * w_sorted.unsqueeze(-1))
        return (out + sh).view(B, S, H)

    def _forward_chunk(self, x):
        """v5-chunk: 固定容量填充 + comm 流背靠背 a2a。pad_mult 放大流量,
        哨兵行零算力; shared-expert 计算塞进 dispatch 飞行窗口。"""
        B, S, H = x.shape
        t = x.reshape(B * S, H)
        dev = x.device
        world, el, group = self.ep_size, self.el, self.group

        probs, weights, topk = self._route(t)
        self.last_probs, self.last_topk = probs, topk
        T, k = topk.shape
        N = T * k

        # ---- 固定容量: 每目标 rank C_dest 槽 (pad_mult × 平均), 切成 nchunks 段 ----
        C_raw = max(1, math.ceil(N / world * self.pad_mult))
        clen = max(1, math.ceil(C_raw / self.nchunks))
        C_dest = clen * self.nchunks

        flat_e = topk.reshape(-1)
        pos = torch.arange(T, device=dev).repeat_interleave(k)
        order = flat_e.argsort()
        e_sorted, pos_sorted = flat_e[order], pos[order]
        x_sorted, w_sorted = t[pos_sorted], weights.reshape(-1)[order]
        dest_ids = e_sorted // el
        send_n = torch.bincount(dest_ids, minlength=world)
        dst_start = F.pad(send_n.cumsum(0), (1, 0))
        rank_in_dest = torch.arange(N, device=dev) - dst_start[dest_ids]
        keep = rank_in_dest < C_dest          # 超出总容量的真实行, 干净丢弃
        _ovf_add((~keep).sum())
        e_sorted, pos_sorted = e_sorted[keep], pos_sorted[keep]
        x_sorted, w_sorted = x_sorted[keep], w_sorted[keep]
        dest_ids, rank_in_dest = dest_ids[keep], rank_in_dest[keep]

        # ---- 打包: (nchunks, world, clen) 布局, 空槽哨兵 id=el ----
        # R-lattice 条带: chunk = 位次 % nchunks (非连续切片) —— 每个 chunk 均匀
        # 覆盖所有专家; 连续切片会让 chunk 与专家 id 相关, 分桶容量被击穿
        chunk_of = rank_in_dest % self.nchunks
        inner = rank_in_dest // self.nchunks               # chunk 内 dest 块行号
        src_slot = dest_ids * clen + inner
        slot = chunk_of * (world * clen) + dest_ids * clen + inner
        x_pad = t.new_zeros((self.nchunks * world * clen, H))
        x_pad[slot] = x_sorted
        e_pad = torch.full((self.nchunks * world * clen,), el,
                           dtype=torch.long, device=dev)
        e_pad[slot] = e_sorted - dest_ids * el   # 目标侧本地专家 id; 空槽哨兵=el

        # ---- dispatch 在 comm 流背靠背发出; 默认流趁机算 shared expert ----
        x_evs, e_evs, y_evs = [], [], []
        x_in = ChunkedA2A.apply(x_pad, clen, world, group, x_evs)
        e_in = ChunkedA2A.apply(e_pad, clen, world, group, e_evs)

        sh = self.shared_expert(t)
        sh = torch.sigmoid(self.shared_expert_gate(t)) * sh

        # ---- e ids 先落地 (量小), 打包一次 host sync 取回全部 chunk 计数 ----
        torch.cuda.current_stream().wait_event(e_evs[-1])
        lcs, cnt_pack = [], []
        for c in range(self.nchunks):
            e_c = e_in[c * (world * clen):(c + 1) * (world * clen)]
            lcs.append(e_c.argsort(stable=True))         # 哨兵(el)沉底
            cnt_pack.append(torch.bincount(e_c.clamp(max=el), minlength=el + 1))
        cnt_cpu = torch.stack(cnt_pack).cpu()            # 唯一 host sync/层

        # ---- 流水线: 分桶 c (默认流) 与 combine c-1 / dispatch c+1 (comm 流) 交叠 ----
        y_outs, y_evs, y_prev = [], [], None
        for c in range(self.nchunks):
            torch.cuda.current_stream().wait_event(x_evs[c])   # chunk c 一到即开工
            sl = slice(c * (world * clen), (c + 1) * (world * clen))
            n_real = int(cnt_cpu[c, :el].sum())
            y_back = t.new_zeros((world * clen, H))
            if n_real > 0:                               # 纯填充段: 不上线算力
                lc = lcs[c]
                x_loc = x_in[sl][lc[:n_real]]
                y_back[lc[:n_real]] = self._bucket_bmm(
                    x_loc, e_in[sl][lc[:n_real]], cnt_cpu[c])
            if y_prev is not None:
                # 纯图依赖边 (不读数据): 强制 combine 的 autograd 顺序
                # = fwd 程序顺序 (跨 rank 集合通信序确定性)
                y_back = _OrderLink.apply(y_back, y_prev)
            evbox_c = []
            y_c = ChunkedA2A.apply(y_back, clen, world, group, evbox_c)
            y_outs.append(y_c)
            y_evs.append(evbox_c)
            y_prev = y_c

        # ---- 回源: chunk 落地即聚合, 权重在前面已经备好 ----
        out = torch.zeros_like(t)
        for c in range(self.nchunks):
            torch.cuda.current_stream().wait_event(y_evs[c][-1])
            m = chunk_of == c
            out.index_add_(0, pos_sorted[m],
                           y_outs[c][src_slot[m]] * w_sorted[m].unsqueeze(-1))
        return (out + sh).view(B, S, H)


def load_balance_aux_loss(blocks):
    """Switch 风格负载均衡 aux loss: (E/k) * sum(f * P), 均衡时 = 1。"""
    E = blocks[0].num_experts
    k = blocks[0].last_topk.shape[1]
    total = None
    for blk in blocks:
        probs, topk = blk.last_probs, blk.last_topk
        T = probs.shape[0]
        f = torch.zeros(T, E, device=probs.device, dtype=torch.float32)
        f.scatter_(1, topk, 1.0)
        f = f.sum(0) / T
        P = probs.float().mean(0)
        term = (E / k) * (f * P).sum()
        total = term if total is None else total + term
    return total / len(blocks)


class FP32MasterAdamW:
    """fp32 master 权重 + fp32 m/v (显存最大, 是把 HBM 压上去的主力);
    bf16 参数每次 step 后从 master 重新拷贝。"""
    def __init__(self, params, lr=1e-6, betas=(0.9, 0.95), eps=1e-8, weight_decay=0.1):
        self.params = [p for p in params if p.requires_grad]
        self.master = [p.detach().float().clone() for p in self.params]
        self.m = [torch.zeros_like(x) for x in self.master]
        self.v = [torch.zeros_like(x) for x in self.master]
        self.lr, self.betas, self.eps, self.wd = lr, betas, eps, weight_decay
        self.t = 0
    @torch.no_grad()
    def step(self):
        self.t += 1
        b1, b2 = self.betas
        bc1, bc2 = 1.0 - b1 ** self.t, 1.0 - b2 ** self.t
        for p, ma, m, v in zip(self.params, self.master, self.m, self.v):
            if p.grad is None:
                continue
            g = p.grad.float()
            m.mul_(b1).add_(g, alpha=1.0 - b1)
            v.mul_(b2).addcmul_(g, g, value=1.0 - b2)
            denom = v.sqrt().div_(math.sqrt(bc2)).add_(self.eps)
            ma.mul_(1.0 - self.lr * self.wd).addcdiv_(m, denom, value=self.lr / bc1)
            p.copy_(ma)
    def zero_grad(self):
        for p in self.params:
            p.grad = None


def run_ep(model, hf_config, args, device, local_rank, world):
    """EP=world_size 训练回路 (不使用 deepspeed)。"""
    rank = int(os.getenv("RANK", "0"))
    rank0 = rank == 0
    text_cfg = getattr(hf_config, "text_config", hf_config)
    num_experts = int(text_cfg.num_experts)
    top_k = int(text_cfg.num_experts_per_tok)
    vocab = int(text_cfg.vocab_size)

    # 文本训练: 冻结视觉塔
    if hasattr(model, "model") and hasattr(model.model, "visual"):
        model.model.visual.requires_grad_(False)
    text = model.model.language_model if hasattr(model.model, "language_model") else model.model

    # ---- MoE block 全部替换为 EP 版本 ----
    ep_blocks = []
    for layer in text.layers:
        blk = EPMoeBlock(layer.mlp, world, dist.group.WORLD,
                         routing=args.ep_routing, expert_impl=args.ep_expert,
                         capacity=args.ep_capacity,
                         pad_mult=args.ep_pad_mult, nchunks=args.ep_nchunks)
        layer.mlp = blk
        ep_blocks.append(blk)
    model = model.to(device)
    model.train()

    expert_ids = {id(blk.experts_local["gate_up_proj"]) for blk in ep_blocks} | \
                 {id(blk.experts_local["down_proj"]) for blk in ep_blocks}
    trainable = [p for p in model.parameters() if p.requires_grad]
    shared = [p for p in trainable if id(p) not in expert_ids]
    n_train = sum(p.numel() for p in trainable)
    n_expert = sum(p.numel() for p in trainable if id(p) in expert_ids)
    if rank0:
        extra = (f" pad_mult={args.ep_pad_mult} nchunks={args.ep_nchunks}"
                 if args.ep_expert == "chunk" else "")
        print(f"[EP] world={world} experts/layer/rank={num_experts // world} "
              f"moe_blocks={len(ep_blocks)} routing={args.ep_routing} "
              f"impl={args.ep_expert}{extra}")
        print(f"[EP] trainable/rank {n_train / 1e9:.2f}B (local experts {n_expert / 1e9:.2f}B "
              f"+ replicated {(n_train - n_expert) / 1e9:.2f}B grads-allreduce)")
        from transformers.utils.import_utils import (
            is_flash_linear_attention_available, is_causal_conv1d_available)
        print(f"[attn] fla={'OK' if is_flash_linear_attention_available() else 'MISSING->slow!'}"
              f" causal_conv1d={'OK' if is_causal_conv1d_available() else 'fallback(小开销)'}"
              f" full-attn={args.attn_implementation}", flush=True)

    aux_coef = args.aux_coef
    if aux_coef is None:
        aux_coef = getattr(text_cfg, "router_aux_loss_coef", None) or 0.001
    lr = args.lr if args.lr is not None else 1e-6
    if args.ep_opt == "master":
        opt = FP32MasterAdamW(trainable, lr=lr, betas=(0.9, 0.95), weight_decay=0.1)
    else:
        opt = torch.optim.AdamW(trainable, lr=lr, betas=(0.9, 0.95),
                                weight_decay=0.1, fused=True)
    if rank0:
        print(f"[opt] {args.ep_opt} lr={lr} aux_coef={aux_coef} clip={args.clip}")

    if args.gradient_checkpointing:
        text.gradient_checkpointing_enable(
            gradient_checkpointing_kwargs={"use_reentrant": False})

    # ---- mock 数据: DistributedSampler 保证每 rank 不同 micro-batch (真实 DPxEP 语义) ----
    torch.manual_seed(args.seed)
    ds = MockTextDataset(num_samples=args.samples, seq_len=args.seq_len, vocab_size=vocab)
    sampler = DistributedSampler(ds, num_replicas=world, rank=rank,
                                 shuffle=True, seed=args.seed)
    loader = DataLoader(ds, batch_size=args.per_device_train_batch_size,
                        sampler=sampler, num_workers=2, pin_memory=True,
                        drop_last=True, persistent_workers=True)
    it, epoch = iter(loader), 0

    gas = args.gradient_accumulation_steps
    toks_per_micro = args.seq_len * args.per_device_train_batch_size
    global_tokens_per_step = toks_per_micro * world * gas
    ce_chunk = 2048
    step_times, completed, micro = [], 0, 0
    torch.cuda.synchronize()
    t_start, t_log, bytes_log, win_steps = time.time(), None, 0, 0
    t_prev = t_start

    for step in range(1, args.max_steps * gas + 1):
        try:
            batch = next(it)
        except StopIteration:
            epoch += 1
            sampler.set_epoch(epoch)
            it = iter(loader)
            batch = next(it)
        ids = batch["input_ids"].to(device, non_blocking=True)
        labels = batch["labels"].to(device, non_blocking=True)

        hidden = text(input_ids=ids, use_cache=False).last_hidden_state
        logits = model.lm_head(hidden[:, :-1, :]).reshape(-1, vocab)
        tgt = labels[:, 1:].reshape(-1)
        N = tgt.numel()
        ce_sum = logits.new_zeros((), dtype=torch.float32)
        for i in range(0, N, ce_chunk):   # 分块 fp32 CE, 避免全词表 fp32 中间量
            ce_sum = ce_sum + F.cross_entropy(
                logits[i:i + ce_chunk].float(), tgt[i:i + ce_chunk], reduction="sum")
        ce = ce_sum / N
        aux = load_balance_aux_loss(ep_blocks)
        loss = (ce + aux_coef * aux) / gas
        loss.backward()
        micro += 1

        if micro % gas != 0:
            continue
        # ---- 优化器边界: 复制参数梯度 all-reduce (专家梯度每卡自己完整, 不通信) ----
        if world > 1:
            reqs = [dist.all_reduce(p.grad, op=dist.ReduceOp.AVG, async_op=True)
                    for p in shared if p.grad is not None]
            for r in reqs:
                r.wait()
        torch.nn.utils.clip_grad_norm_(trainable, args.clip)
        opt.step()
        opt.zero_grad()
        completed += 1
        win_steps += 1

        # ---- 日志: 每个 optimizer step 打耗时行; 首个与每 5 个 step 打详细行 ----
        torch.cuda.synchronize()
        now = time.time()
        if rank0:
            print(f"[it {completed:03d}] {now - t_prev:.3f}s", flush=True)
        t_prev = now
        if completed == 1 or completed % 5 == 0:
            elapsed = now - (t_log if t_log is not None else t_start)
            dt = elapsed / win_steps if win_steps else elapsed
            wire_gbs = (A2A_BYTES - bytes_log) / elapsed / 1e9
            drop = _ovf_read_reset()
            denom = win_steps * gas * toks_per_micro * top_k * len(ep_blocks)
            drop_pct = drop / denom * 100 if denom else 0.0
            t_log, bytes_log, win_steps = now, A2A_BYTES, 0
            if completed > 2:   # 跳过编译/分配预热
                step_times.append(dt)
            if rank0:
                mem = torch.cuda.memory_allocated(device) / 2**30
                peak = torch.cuda.max_memory_allocated(device) / 2**30
                print(f"[Step {completed:03d}] s/it={dt:.3f} "
                      f"tok/s/gpu={toks_per_micro / dt:,.0f} ce={ce.item():.3f} "
                      f"aux={aux.item():.3f} drop={drop_pct:.2f}% "
                      f"mem={mem:.1f}GiB peak={peak:.1f}GiB a2a~{wire_gbs:.0f}GB/s",
                      flush=True)
        if completed >= args.max_steps:
            break

    torch.cuda.synchronize()
    if rank0:
        peak = torch.cuda.max_memory_allocated(device) / 2**30
        print("\n===== EP BENCHMARK FINAL RESULT =====")
        print(f"World size (EP={world})    : experts/layer/rank={num_experts // world}")
        if step_times:
            avg = sum(step_times) / len(step_times)
            print(f"Average step time        : {avg:.3f} s  (跳过前3步预热)")
            print(f"Global tokens/sec        : {global_tokens_per_step / avg:,.1f}")
            print(f"Per-GPU tokens/sec       : {global_tokens_per_step / avg / world:,.1f}")
            print(f"A2A wire est             : {A2A_BYTES / completed / avg / 1e9:.1f} GB/s/rank "
                  f"(payload fwd+bwd, tx 侧)")
        print(f"Peak GPU Mem(GiB)        : {peak:.1f}")
    dist.barrier()

# ===================== Main =====================
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_name_or_path", type=str, required=True)
    parser.add_argument("--dataset_type", type=str, choices=["mock_text","mock_vl"], required=True)
    parser.add_argument("--seq_len", type=int, default=4096)
    parser.add_argument("--image_size", type=int, default=384)
    parser.add_argument("--per_device_train_batch_size", type=int, default=1)
    parser.add_argument("--gradient_accumulation_steps", type=int, default=2)
    parser.add_argument("--max_steps", type=int, default=50)
    parser.add_argument("--gradient_checkpointing", action="store_true")
    # attention backend for the full-attention layers (flash_attention_2 much faster at seq 4k+,
    # head_dim 256 is supported on sm90); linear-attention layers always use fla triton kernels
    parser.add_argument("--attn_implementation", type=str, default="flash_attention_2",
                        choices=["flash_attention_2", "sdpa", "eager"])
    # ---- EP (expert parallelism) 模式: 见上方 EP 区块; 不走 deepspeed ----
    parser.add_argument("--ep", action="store_true",
                        help="EP 模式: ep_size=world_size, 每卡 num_experts/world 个专家, "
                             "all_to_all dispatch/combine, 复制参数梯度 all-reduce")
    parser.add_argument("--ep_routing", type=str, default="uniform", choices=["uniform", "real"],
                        help="uniform=确定性完美均衡路由(压测稳定); real=真实 router(随机数据会塌缩)")
    parser.add_argument("--ep_expert", type=str, default="bmm", choices=["bmm", "loop", "chunk"],
                        help="bmm=批量 GEMM+容量钳制+内部重算(快9x); loop=串行逐专家(省显存, 对照); "
                             "chunk=v5 固定容量填充+comm 流背靠背 a2a(NVLink 流量旋钮)")
    parser.add_argument("--ep_pad_mult", type=float, default=4.0,
                        help="chunk: 每目标 rank 容量 = pad_mult × 平均行数; 空槽哨兵零算力 -> "
                             "纯 NVLink 负载乘数 (mult=1 时等价 bmm 流量)")
    parser.add_argument("--ep_nchunks", type=int, default=4,
                        help="chunk: a2a 切分段数 (comm 流背靠背粒度)")
    parser.add_argument("--ep_capacity", type=float, default=1.5,
                        help="专家容量钳制倍数 (相对平均行数; uniform 路由不触发丢弃)")
    parser.add_argument("--ep_opt", type=str, default="master", choices=["master", "bf16"],
                        help="master=fp32 master权重+fp32 m/v(显存主力~98GiB); bf16=纯bf16 AdamW(省显存)")
    parser.add_argument("--lr", type=float, default=None, help="EP 学习率 (默认 1e-6)")
    parser.add_argument("--aux_coef", type=float, default=None,
                        help="负载均衡 aux loss 系数 (默认取 config.router_aux_loss_coef)")
    parser.add_argument("--clip", type=float, default=1.0, help="梯度裁剪阈值 (EP)")
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--samples", type=int, default=2000, help="mock 样本数 (EP)")
    # injected by the deepspeed launcher into each rank's argv
    parser.add_argument("--local_rank", type=int, default=None,
                        help="Local rank passed by the launcher (falls back to LOCAL_RANK env)")

    # 关键：注入deepspeed参数，支持 --deepspeed_config / --deepspeed
    parser = deepspeed.add_config_arguments(parser)
    args = parser.parse_args()

    # rank/world_size from launcher (accelerator has no local_rank()/world_size())
    local_rank = args.local_rank if args.local_rank is not None else int(os.getenv("LOCAL_RANK", "0"))
    world_size = int(os.getenv("WORLD_SIZE", "1"))
    # device = get_accelerator().device(local_rank)
    # get_accelerator().set_device(device)
    device = torch.device(f"cuda:{local_rank}")
    torch.cuda.set_device(device)

    # reset peak memory
    torch.cuda.reset_peak_memory_stats(device)

    # Pre-init torch.distributed WITHOUT device_id. DeepSpeed 0.18's comm layer would
    # otherwise pass device_id to init_process_group, which triggers torch 2.10's eager
    # NCCL connect (eager_connect_single_device) -- this fails with "Connection refused"
    # against this cluster's NCCL RDMA/SHARP net plugin. Lazy (first-collective) NCCL
    # setup works fine, and DeepSpeed skips its own init when dist is already up.
    if not torch.distributed.is_initialized():
        torch.distributed.init_process_group(backend="nccl")

    # optional liger fused kernels (USE_LIGER=1): fused RMSNorm/SwiGLU +
    # fused-linear-cross-entropy (avoids materializing full-vocab logits: big win
    # for both memory and kernel-launch count).
    # NOTE: the patch function must match the model_type -- patches are per-architecture.
    if os.getenv("USE_LIGER") == "1":
        from liger_kernel.transformers.monkey_patch import (
            apply_liger_kernel_to_qwen3_5,
            apply_liger_kernel_to_qwen3_5_moe,
            apply_liger_kernel_to_qwen3_vl,
            apply_liger_kernel_to_qwen3_vl_moe,
        )
        _pre_cfg = AutoConfig.from_pretrained(args.model_name_or_path)
        _mt = getattr(_pre_cfg, "model_type", "")
        _patch = {
            "qwen3_5": apply_liger_kernel_to_qwen3_5,
            "qwen3_5_moe": apply_liger_kernel_to_qwen3_5_moe,
            "qwen3_vl": apply_liger_kernel_to_qwen3_vl,
            "qwen3_vl_moe": apply_liger_kernel_to_qwen3_vl_moe,
        }.get(_mt)
        if _patch is None:
            raise ValueError(f"[liger] no patch available for model_type={_mt!r}")
        _patch()   # class-level patch before from_pretrained; fused-CE swaps the class forward
        if local_rank == 0:
            print(f"[liger] fused kernels enabled for model_type={_mt}: rms_norm/swiglu/fused-linear-ce")

    # load model
    hf_config = AutoConfig.from_pretrained(args.model_name_or_path)
    model_type = getattr(hf_config, "model_type", "")

    # ==================== EP 分支 ====================
    if args.ep:
        assert args.dataset_type == "mock_text", "EP 模式当前只支持 mock_text"
        assert world_size > 1, "EP 模式需要多卡 (torchrun --nproc_per_node=8)"
        num_experts = int(getattr(hf_config, "text_config", hf_config).num_experts)
        assert num_experts % world_size == 0, \
            f"{num_experts} experts 不能被 EP={world_size} 整除"
        import transformers
        model_cls = getattr(transformers, hf_config.architectures[0])
        try:
            model = model_cls.from_pretrained(
                args.model_name_or_path, torch_dtype=torch.bfloat16,
                attn_implementation=args.attn_implementation,
                low_cpu_mem_usage=True)
        except Exception as e:
            if local_rank == 0:
                print(f"[warn] attn_implementation={args.attn_implementation} 加载失败 "
                      f"({e}), 回退 sdpa", flush=True)
            model = model_cls.from_pretrained(
                args.model_name_or_path, torch_dtype=torch.bfloat16,
                attn_implementation="sdpa", low_cpu_mem_usage=True)
        torch.cuda.reset_peak_memory_stats(device)
        run_ep(model, hf_config, args, device, local_rank, world_size)
        return

    if local_rank == 0:
        from transformers.utils.import_utils import (
            is_flash_linear_attention_available, is_causal_conv1d_available)
        fla_ok = is_flash_linear_attention_available()
        cc1d_ok = is_causal_conv1d_available()
        print(f"[attn] fla(fused linear-attn)={'OK' if fla_ok else 'MISSING->slow torch fallback!'}"
              f" causal_conv1d={'OK' if cc1d_ok else 'missing->conv1d fallback'}"
              f" full-attn={args.attn_implementation}")
        if not fla_ok:
            print("[attn][WARN] pip install flash-linear-attention -- the 48/64 linear-attn layers "
                  "run a ~10x slower pure-torch fallback without it (low GPU power/util)")
    if args.dataset_type == "mock_vl":
        if model_type == "qwen3_vl_moe":
            model = Qwen3VLMoeForConditionalGeneration.from_pretrained(
                args.model_name_or_path, torch_dtype=torch.bfloat16,
                attn_implementation=args.attn_implementation
            ).to(device)
        else:
            model = Qwen3VLForConditionalGeneration.from_pretrained(
                args.model_name_or_path, torch_dtype=torch.bfloat16,
                attn_implementation=args.attn_implementation
            ).to(device)
    else:
        model = AutoModelForCausalLM.from_pretrained(
            args.model_name_or_path, torch_dtype=torch.bfloat16,
            attn_implementation=args.attn_implementation
        ).to(device)

    if args.gradient_checkpointing:
        model.gradient_checkpointing_enable()

    # from_pretrained() returns the model in eval mode. Switch to train mode so that
    # 1) GradientCheckpointingLayer actually checkpoints activations (requires self.training),
    #    otherwise full activations are kept and we OOM.
    # 2) dropout/config paths behave like real training.
    model.train()
    # from_pretrained returns the model in eval mode -- GradientCheckpointingLayer only
    # checkpoints when self.training is True, so without train() the fp32 linear-attention
    # intermediates of all 64 layers are retained and we OOM.
    model.train()

    # dataset & dataloader
    if args.dataset_type == "mock_text":
        ds = MockTextDataset(seq_len=args.seq_len)
    else:
        vision_cfg = getattr(hf_config, "vision_config", None)
        text_cfg = getattr(hf_config, "text_config", hf_config)
        ds = MockVLDataset(
            seq_len=args.seq_len,
            img_size=args.image_size,
            patch_size=getattr(vision_cfg, "patch_size", 16),
            temporal_patch_size=getattr(vision_cfg, "temporal_patch_size", 2),
            merge_size=getattr(vision_cfg, "spatial_merge_size", 2),
            image_token_id=getattr(hf_config, "image_token_id", 151655),
            vocab_size=getattr(text_cfg, "vocab_size", 151936),
        )
    train_loader = DataLoader(
        ds, batch_size=args.per_device_train_batch_size, shuffle=True,
        collate_fn=vl_collate_fn if args.dataset_type == "mock_vl" else None,
        num_workers=int(os.getenv("DS_NUM_WORKERS", "0")),
        persistent_workers=bool(int(os.getenv("DS_NUM_WORKERS", "0"))),
    )

    # deepspeed init. The json only controls parallelism (zero stage, comm, optimizer);
    # batch geometry (micro batch / grad accum) is taken from the CLI so the two can
    # never drift apart silently. DeepSpeed reads batch size fields ONLY from the json
    # dict (it ignores per_device_train_batch_size/gradient_accumulation_steps on args),
    # so inject them here before initialize().
    ds_config = {}
    ds_config_path = getattr(args, "deepspeed_config", None) or getattr(args, "deepspeed", None)
    if ds_config_path:
        with open(ds_config_path) as f:
            ds_config = json.load(f)
    ds_config["train_micro_batch_size_per_gpu"] = args.per_device_train_batch_size
    ds_config["gradient_accumulation_steps"] = args.gradient_accumulation_steps
    ds_config.pop("train_batch_size", None)  # derived: micro * gas * world_size
    # we pass the config dict ourselves -- clear it on args or deepspeed.initialize()
    # asserts on "configs in both args and function call"
    args.deepspeed_config = None
    if hasattr(args, "deepspeed"):
        args.deepspeed = None
    model, optimizer, _, _ = deepspeed.initialize(args=args, model=model,
                                                  model_parameters=model.parameters(),
                                                  config=ds_config)

    # optional torch.compile via the DeepSpeed-sanctioned path (USE_COMPILE=1):
    # compile AFTER engine init (params already ZeRO-3-partitioned, gather hooks in place).
    # NOTE: compile must happen after initialize -- wrapping the model before init breaks
    # ZeRO-3's parameter-dict injection (`_in_forward` AttributeError in engine.forward).
    # DeepCompile (compile.deepcompile=true) is blocked on torch>=2.9, so this is the
    # plain-inductor fallback on the engine module.
    if os.getenv("USE_COMPILE") == "1":
        model.compile()
        if local_rank == 0:
            print("[engine.compile()] enabled (post-init inductor; DeepCompile z3 path blocked on torch>=2.9)")

    step_times = []
    tokens_per_micro_step = args.seq_len * args.per_device_train_batch_size
    gas = model.gradient_accumulation_steps()
    if local_rank == 0 and gas != args.gradient_accumulation_steps:
        print(f"[WARN] --gradient_accumulation_steps={args.gradient_accumulation_steps} != DeepSpeed config "
              f"gradient_accumulation_steps={gas}; using {gas} for token accounting.")
    global_tokens_per_step = tokens_per_micro_step * world_size * gas

    completed_steps = 0
    t_step_start = None

    # optional torch.profiler, enabled with DS_PROFILE=1 (profiles 3 optimizer steps after warmup)
    profiler = None
    if os.getenv("DS_PROFILE") == "1" and local_rank == 0:
        from torch.profiler import profile, ProfilerActivity
        profiler = profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA])

    for step, batch in enumerate(train_loader):
        # start timing on the first micro-batch of each optimizer step
        if t_step_start is None:
            t_step_start = time.time()

        if profiler is not None and step == 24:   # ~12 optimizer steps in, steady state
            profiler.start()
        if profiler is not None and step == 30:   # 3 optimizer steps (6 micro) captured
            profiler.stop()

        for k, v in batch.items():
            batch[k] = v.to(device)

        outputs = model(**batch, use_cache=False)
        loss = outputs.loss
        model.backward(loss)
        # Engine.step() only applies the optimizer update (and zero_grad)
        # when a gradient-accumulation boundary is reached.
        model.step()

        # one optimizer step = gradient_accumulation_steps micro-batches
        if model.global_steps > completed_steps:
            completed_steps = model.global_steps
            step_cost = time.time() - t_step_start
            t_step_start = None

            # warmup: skip first 10 optimizer steps
            if completed_steps > 10:
                step_times.append(step_cost)
                tps = global_tokens_per_step / step_cost
                if local_rank == 0:
                    print(f"[Step {completed_steps:02d}] step_time={step_cost:.3f}s, global_tps={tps:.2f}")

            if completed_steps >= args.max_steps:
                break

    if profiler is not None:
        profiler.export_chrome_trace("ds_moe_trace.json")
        print("trace saved to ds_moe_trace.json")

    if os.getenv("DS_MEMSTATS") == "1" and local_rank == 0:
        ms = torch.cuda.memory_stats(device)
        keys = ["allocated_bytes.all.peak", "reserved_bytes.all.peak",
                "num_alloc_retries", "num_ooms", "num_device_alloc", "num_device_free",
                "segment.all.current"]
        print("\n===== ALLOCATOR STATS =====")
        for k in keys:
            if k in ms:
                v = ms[k]
                print(f"{k:34s}: {v/2**30:8.2f} GiB" if "bytes" in k else f"{k:34s}: {v:8d}")

    # summary
    peak_mem_mb = torch.cuda.max_memory_allocated(device) / 1024 /1024
    if local_rank == 0:
        avg_step = sum(step_times) / len(step_times)
        avg_global_tps = global_tokens_per_step / avg_step
        avg_per_gpu_tps = avg_global_tps / world_size
        print("\n===== BENCHMARK FINAL RESULT =====")
        print(f"Average step time      : {avg_step:.3f} s")
        print(f"Global tokens/sec      : {avg_global_tps:.2f}")
        print(f"Per-GPU tokens/sec     : {avg_per_gpu_tps:.2f}")
        print(f"World size (GPU count) : {world_size}")
        print(f"Peak GPU Mem(MB)       : {peak_mem_mb:.2f}")

if __name__ == "__main__":
    main()
