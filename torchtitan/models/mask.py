# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.
#
# Copyright (c) Meta Platforms, Inc. All Rights Reserved.

import functools
from collections.abc import Callable
from typing import ClassVar
import math
import torch
import torch.nn.functional as F
from torch.nn.attention import sdpa_kernel, SDPBackend
from torch.nn.attention.flex_attention import (
    _mask_mod_signature,
    _score_mod_signature,
    AuxOutput,
    BlockMask,
    create_block_mask,
    flex_attention,
)


__all__ = [
    "get_scope_mask_mod",
    "power_of_two_sequence",
    "power_within_max_sequence",
    "power_of_three_sequence",
]

class FlexAttentionWrapper(torch.nn.Module):
    """Wrapper around `flex_attention` to make it torch.compile and CP compatible.

    This wrapper serves two purposes:
    1) Invoke `torch.compile` with a valid mode "max-autotune-no-cudagraphs" to
       achieve good performance.
    2) Being a wrapper allows us to apply _ContextParallel to it.

    Note:
        The forward function must have q, k, v as the first three arguments, and
        block_mask as a keyword argument to be compatible with _ContextParallel.
    """

    _compiled_flex_attn: ClassVar[Callable] = torch.compile(
        flex_attention, mode="max-autotune-no-cudagraphs"
    )

    def forward(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        *,
        block_mask: BlockMask,
        scale: float | None = None,
        bias: torch.Tensor | None = None,
    ) -> torch.Tensor | tuple[torch.Tensor, AuxOutput]:
        # 1. _compiled_flex_attn has to be a class variable, otherwise there will
        #    be multiple compiled flex_attention instances, which can be slow.
        # 2. `self._compiled_flex_attn` is not correct, `self` will be passed in
        #    as the first argument, which will cause an error.
        #    `FlexAttentionWrapper._compiled_flex_attn` is correct.

        def alibi_score_mod(
            score: torch.Tensor,
            b: torch.Tensor,
            h: torch.Tensor,
            q_idx: torch.Tensor,
            kv_idx: torch.Tensor,
        ):
            alibi_bias = (kv_idx - q_idx).float() * bias[h]
            return score + alibi_bias.to(score.dtype)
        if bias is None:
            return FlexAttentionWrapper._compiled_flex_attn(
                q, k, v, block_mask=block_mask, scale=scale
            )
        else:
            return FlexAttentionWrapper._compiled_flex_attn(
                q, k, v, block_mask=block_mask, scale=scale, score_mod=alibi_score_mod
            )
        




def get_scope_mask_mod(scopes) -> _mask_mod_signature:
    """Creates a scope mask that restricts attention within defined scopes."""
    def scope_mask(
        b: torch.Tensor, h: torch.Tensor, q_idx: torch.Tensor, kv_idx: torch.Tensor
    ):
        return (q_idx - kv_idx) <= scopes[h]
    return scope_mask

def fibonacci_sequence(n):
    if n <= 0:
        return []
    if n == 1:
        return [1]
    
    result = [2, 3]
    for _ in range(2, n):
        result.append(result[-1] + result[-2])
    return [x - 1 for x in result]

def power_of_two_sequence(n):
    return [2 ** i - 1 for i in range(1, n+1)]

def power_of_three_sequence(n):
    return [3 ** i for i in range(n)]

def power_of_k_sequence(k, n):
    #assert k > 1.5
    arr = [math.ceil(k)]
    for _ in range(n-1):
        arr.append(math.ceil(arr[-1] * k))
    return [(x - 1) for x in arr]
    
def uniform_within_max_sequence(n, max_value):    
    s = max_value / n
    return [int(s * i) for i in range(1, n+1)]

def power_within_max_sequence(n, max_value):    
    return [int(max_value ** (i/n)) for i in range(1, n+1)]

@functools.lru_cache(4)
def get_alibi_bias(n_heads):
    exponents = torch.arange(1, n_heads + 1, dtype=torch.float32) * (-8.0 / n_heads)
    bias = torch.pow(2.0, exponents)
    return bias
    #return torch.full_like(bias, bias.min().item())


def apply_sinusoidal_bias(x: torch.Tensor):
    """
    Add to q & k is far better than add to x. (No noise to v!)
    https://github.com/facebookresearch/fairseq/blob/main/fairseq/modules/sinusoidal_positional_embedding.py#L48
    """
    if x.ndim == 3:
        T, C = x.size(1), x.size(2) # SinuA
    else:
        T, C = x.size(2), x.size(3) # SinuB
    half_dim = C // 2
    emb = math.log(10000) / (half_dim - 1)
    emb = torch.exp(torch.arange(half_dim, dtype=torch.float, device=x.device) * -emb)
    emb = torch.arange(T, dtype=torch.float, device=x.device).unsqueeze(
        1
    ) * emb.unsqueeze(0)
    emb = torch.cat([torch.sin(emb), torch.cos(emb)], dim=1).view(
        T, -1
    )
    if x.ndim == 3:
        return x + emb.unsqueeze(0).to(x)
    else:
        return x + emb.unsqueeze(0).unsqueeze(0).to(x)
    
