"""Isolated customer-config candidates. Preserve EP routing and wire geometry.

Only full-GDN math implementation, local expert GEMM implementation, and LM
head/CE storage strategy are selectable. The customer's optimizer, gradient
reduction/clipping, GAS, global checkpointing and communication padding remain.
"""
import json
import math
import os
from pathlib import Path
from types import MethodType
import torch
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint


def grouped_gdn_forward(self, hidden_states, cache_params=None, attention_mask=None, **kwargs):
    from transformers.models.qwen3_5_moe.modeling_qwen3_5_moe import apply_mask_to_padding_states
    from fsdp_turbo.ops.causal_conv1d import causal_conv1d
    from fsdp_turbo.ops.gdn import chunk_gdn
    assert cache_params is None and kwargs.get('past_key_values') is None
    assert hidden_states.device.type == 'npu'
    hidden_states = apply_mask_to_padding_states(hidden_states, attention_mask)
    batch, length, _ = hidden_states.shape
    mixed = self.in_proj_qkv(hidden_states)
    z = self.in_proj_z(hidden_states).reshape(batch,length,-1,self.head_v_dim)
    beta = self.in_proj_b(hidden_states).sigmoid()
    a = self.in_proj_a(hidden_states)
    g = -self.A_log.float().exp()*F.softplus(a.float()+self.dt_bias)
    mixed,_ = causal_conv1d(mixed,self.conv1d.weight.squeeze(1).transpose(0,1),self.conv1d.bias,
        activation=self.activation,implementation='ascendc',head_num=mixed.shape[-1]//128)
    q,k,v = torch.split(mixed,[self.key_dim,self.key_dim,self.value_dim],dim=-1)
    q=q.reshape(batch,length,-1,self.head_k_dim)
    k=k.reshape(batch,length,-1,self.head_k_dim)
    v=v.reshape(batch,length,-1,self.head_v_dim)
    out,_=chunk_gdn(q,k,v,g=g,beta=beta,use_qk_l2norm_in_kernel=True,
        output_final_state=False,implementation='ascendc')
    out=self.norm(out.reshape(-1,self.head_v_dim),z.reshape(-1,self.head_v_dim))
    return self.out_proj(out.reshape(batch,length,-1))


def _grouped_experts(self,x,counts,gu,dn):
    from fsdp_turbo.ops.moe import grouped_matmul
    projected=grouped_matmul(x,counts,gu,weights_layout='linear')
    gate,up=projected.chunk(2,dim=-1)
    # Retain the customer's activation expression for the first GEMM candidate.
    activated=self.act_fn(gate)*up
    return grouped_matmul(activated,counts,dn,weights_layout='linear')


def bucket_grouped(self,x_loc,e_loc,cnt_cpu=None):
    if cnt_cpu is None:
        cnt_cpu=torch.bincount(e_loc.clamp(max=self.el),minlength=self.el+1).cpu()
    counts=tuple(cnt_cpu[:self.el].tolist())
    total=sum(counts)
    assert total==x_loc.shape[0]
    capacity=max(1,math.ceil(total/self.el*self.capacity))
    if max(counts,default=0)>capacity:
        # Preserve exact original overflow/drop behavior, including its counter.
        return self._original_customer_bucket(x_loc,e_loc,cnt_cpu)
    if counts not in self._group_count_cache:
        self._group_count_cache[counts]=torch.tensor(counts,dtype=torch.int64,device=x_loc.device)
    inputs=(x_loc,self._group_count_cache[counts],self.experts_local['gate_up_proj'],self.experts_local['down_proj'])
    if self._customer_expert_checkpoint:
        return checkpoint(self._grouped_experts,*inputs,use_reentrant=False)
    # Optional later memory/performance ablation. The CLI whole-layer GC flag
    # is retained; only this internal expert rematerialization is removed.
    return self._grouped_experts(*inputs)


def sort_expert_ids(self,ids,stable=False,cache_key=None):
    # Only expert IDs (0..255 here), not token offsets, are converted. Float32
    # represents these integers exactly. Retain the requested stable-sort flag.
    self._sort_calls+=1
    key=(cache_key,ids.numel(),stable)
    if self._uniform_sort_cache_enabled and key in self._sort_cache:
        self._sort_cache_hits+=1
        return self._sort_cache[key]
    values=ids.float() if self._float_expert_sort else ids
    result=values.argsort(stable=stable)
    if self._uniform_sort_cache_enabled:
        assert cache_key is not None
        self._sort_cache[key]=result
    return result


def activate(model,args,blocks):
    flags=set(filter(None,os.environ.get('BENCH_OPTIMIZATIONS','').split(',')))
    assert flags and flags <= {'sort','routecache','gdn','gmm','ce','nockpt'},flags
    assert 'nockpt' not in flags or {'gmm','ce'} <= flags
    assert args.ep_routing=='uniform','This validation plan preserves the customer uniform route only.'
    text=model.model.language_model
    for block in blocks:
        assert block.num_experts<=2**24
        block._float_expert_sort='sort' in flags
        block._uniform_sort_cache_enabled='routecache' in flags
        block._sort_cache={}
        block._sort_calls=0
        block._sort_cache_hits=0
        block._customer_expert_checkpoint='nockpt' not in flags
        block._customer_sort=MethodType(sort_expert_ids,block)
    gdn_count=0
    if 'gdn' in flags:
        for layer in text.layers:
            if hasattr(layer,'linear_attn'):
                layer.linear_attn.forward=MethodType(grouped_gdn_forward,layer.linear_attn)
                gdn_count+=1
        assert gdn_count==30 or os.environ.get('BENCH_TINY')=='1'
    if 'gmm' in flags:
        for block in blocks:
            block._original_customer_bucket=block._bucket_bmm
            block._group_count_cache={}
            block._grouped_experts=MethodType(_grouped_experts,block)
            block._bucket_bmm=MethodType(bucket_grouped,block)
    rank=int(os.environ['RANK'])
    receipt=dict(flags=sorted(flags),gdn_layers=gdn_count,expert_blocks=len(blocks),
        sequence=args.seq_len,gas=args.gradient_accumulation_steps,
        expert_impl=args.ep_expert,pad_mult=args.ep_pad_mult,nchunks=args.ep_nchunks,
        checkpointing=args.gradient_checkpointing,expert_checkpointing_preserved='nockpt' not in flags,
        expert_sort_key_dtype='float32' if 'sort' in flags else 'original_integer',
        uniform_sort_permutation_cache='routecache' in flags,
        routing_optimizer_and_clip_unchanged=True, transport_recorded_separately=True)
    directory=Path(os.environ['BENCH_RECEIPT_DIR']);directory.mkdir(parents=True,exist_ok=True)
    (directory/f'optimization.rank{rank}.json').write_text(json.dumps(receipt),encoding='utf-8')
    if rank==0:print('[customer-opt] '+json.dumps(receipt),flush=True)
    return flags


def record_runtime(blocks,rank):
    path=Path(os.environ['BENCH_RECEIPT_DIR'])/f'optimization-runtime.rank{rank}.json'
    path.write_text(json.dumps(dict(rank=rank,blocks=[dict(layer=i,sort_calls=b._sort_calls,
        sort_cache_hits=b._sort_cache_hits,sort_cache_entries=len(b._sort_cache)) for i,b in enumerate(blocks)])),encoding='utf-8')


def chunked_customer_ce(hidden,labels,head,chunk_size):
    from fsdp_turbo.memory.chunk_loss.chunk_loss import calculate_lm_loss,chunk_loss
    targets=labels[:,1:]
    denominator=torch.tensor(targets.numel(),device=hidden.device,dtype=torch.float32)
    return chunk_loss(hidden[:,:-1,:],head.weight,None,calculate_lm_loss,
        [dict(shift_labels=targets,alpha=denominator,reduction='sum',ignore_index=-100)],chunk_size)
