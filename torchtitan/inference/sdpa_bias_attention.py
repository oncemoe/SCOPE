import functools
from typing import Optional
import torch
import numpy as np
import time
import math
import pytest
import torch.nn.functional as F
from torchtitan.inference.flash_bias_triton import flash_bias_func
from transformers.models.llama.modeling_llama import repeat_kv

def get_alibi_slope(num_heads):
    x = (2 ** 8) ** (1 / num_heads)
    return (
        torch.tensor([1 / x ** (i + 1) for i in range(num_heads)])
        .unsqueeze(0)
        .unsqueeze(0)
        .unsqueeze(-1)
    )

# https://github.com/thuml/FlashBias/blob/main/1_Language_Model/attention_with_alibi_bias.py
# flash_bias_func is not designed for decoding and chunked inference...
# leave for future...
def sdpa_attention_forward(
    module: torch.nn.Module,
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    attention_mask: Optional[torch.Tensor] = None,
    dropout: float = 0.0,
    scaling: Optional[float] = None,
    is_causal: Optional[bool] = None,
    **kwargs,
) -> tuple[torch.Tensor, None]:

    if hasattr(module, "num_key_value_groups"):
        key = repeat_kv(key, module.num_key_value_groups)
        value = repeat_kv(value, module.num_key_value_groups)
    
    # query: [Batch, Heads, Q_Len, Dim]
    # key:   [Batch, Heads, KV_Len, Dim]
    B, H_Q, Q_Len, D = query.shape
    _, H_KV, KV_Len, _ = key.shape

    # In case we are testing GQA where H_Q != H_KV
    if H_Q != H_KV:
        n_rep = H_Q // H_KV
        key = repeat_kv(key, n_rep)
        value = repeat_kv(value, n_rep)
    
    if not query.is_contiguous(): query = query.contiguous()
    if not key.is_contiguous(): key = key.contiguous()
    if not value.is_contiguous(): value = value.contiguous()

    pos_index = torch.arange(KV_Len).float().to(query.device)[None, :, None, None].repeat(1, 1, H_Q, 1)
    q_bias = torch.concat([torch.ones(1, KV_Len, H_Q, 1).to(query.device), pos_index], dim=-1) * get_alibi_slope(H_Q)
    k_bias = torch.concat([-KV_Len, torch.ones(1, KV_Len, H_Q, 1).to(query.device)], dim=-1)

    attn_output = flash_bias_func(
        query, 
        key, 
        value, 
        q_bias=q_bias, 
        k_bias=k_bias, 
        mask=attention_mask, # 这里的 mask 最好是 Boolean Mask 或者 float mask
        causal=is_causal if is_causal is not None else False,
        softmax_scale=scaling
    )
    attn_output = attn_output.transpose(1, 2).contiguous()
    return attn_output, None