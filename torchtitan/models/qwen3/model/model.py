# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.
#
# Copyright (c) Meta Platforms, Inc. All Rights Reserved.


import torch
import torch.nn.functional as F
from torch import nn
from torch.nn.attention.flex_attention import and_masks, BlockMask

from torchtitan.components.tokenizer import BaseTokenizer
from torchtitan.models.attention import (
    create_attention_mask,
    FlexAttentionWrapper,
    get_causal_mask_mod,
    get_document_mask_mod,
    ScaledDotProductAttentionWrapper,
)
from torchtitan.models.mask import (
    get_scope_mask_mod,
    fibonacci_sequence,
    power_of_two_sequence,
    power_within_max_sequence,
    power_of_k_sequence,
    uniform_within_max_sequence,
    FlexAttentionWrapper,  # override the default wrapper
    get_alibi_bias,
    apply_sinusoidal_bias,
)
import math
from torchtitan.models.moe import MoE
from torchtitan.protocols.model import AttentionMasksType
from torchtitan.protocols.train_spec import ModelProtocol

from .args import Qwen3ModelArgs


# Adapted from https://github.com/pytorch/torchtune/blob/main/torchtune/models/qwen2/_positional_embeddings.py
def precompute_rope_cache(
    dim: int, max_seq_len: int, base: float = 1_000_000.0
) -> torch.Tensor:
    freqs = 1.0 / (base ** (torch.arange(0, dim, 2)[: (dim // 2)].float() / dim))
    # Create position indexes `[0, 1, ..., max_seq_len - 1]`
    t = torch.arange(max_seq_len, dtype=freqs.dtype, device=freqs.device)

    # Outer product of theta and position index; output tensor has
    # a shape of [max_seq_len, dim // 2]
    idx_theta = torch.outer(t, freqs).float()

    # We cache the cos and sin embeddings instead of the IDs. This helps
    # ensure we have correct behavior when training with bf16
    # Size: [max_seq_len, (dim * 2)]
    freqs = torch.cat([idx_theta, idx_theta], dim=-1)
    rope_cache = torch.cat([freqs.cos(), freqs.sin()], dim=-1)
    return rope_cache



def precompute_rope_cache_yarn(
    dim: int, 
    max_seq_len: int, 
    base: float = 1_000_000.0,
    rope_scaling: dict = None,  # 新增参数接收 YaRN 配置
    device: torch.device = None
) -> torch.Tensor:
    """
    计算 RoPE Cache，支持标准模式和 YaRN 模式。
    
    Args:
        dim: head_dim
        max_seq_len: 当前需要计算的最大长度
        base: RoPE base theta
        rope_scaling: 包含 YaRN 参数的字典，例如:
                      {
                        "type": "yarn",
                        "factor": 8.0,
                        "original_max_position_embeddings": 32768,
                        "beta_fast": 32,
                        "beta_slow": 1,
                        "mscale": 1.0,
                        "mscale_all_dim": 1.0
                      }
    """

    # 1. 基础频率计算 (Extrapolation / High Frequency)
    # shape: [dim // 2]
    inv_freq = 1.0 / (base ** (torch.arange(0, dim, 2)[: (dim // 2)].float() / dim))

    device = inv_freq.device

    # 默认缩放因子 (Standard RoPE)
    mscale = 1.0

    # 2. YaRN 逻辑介入
    if rope_scaling is not None and rope_scaling.get("type") == "yarn":
        factor = rope_scaling.get("factor", 1.0)
        original_max_pos = rope_scaling.get("original_max_position_embeddings", max_seq_len)
        beta_fast = rope_scaling.get("beta_fast", 32)
        beta_slow = rope_scaling.get("beta_slow", 1)
        
        # 2.1 计算幅度缩放因子 (Magnitude Scaling Factor)
        # YaRN 论文核心：不仅修改频率，还要修改 embedding 的模长以维持熵不变
        def get_mscale_func(scale, mscale_base=1):
            if scale <= 1: return 1.0
            return 0.1 * mscale_base * math.log(scale) + 1.0

        mscale_val = rope_scaling.get("mscale")         # 如果配置里没有，这里是 None
        mscale_all_dim = rope_scaling.get("mscale_all_dim") # 如果配置里没有，这里是 None
        
        # 严格对齐 Transformers 的逻辑: if mscale and mscale_all_dim
        # 只有当两个参数都存在且非零时，才使用除法逻辑
        if mscale_val and mscale_all_dim:
            mscale = float(get_mscale_func(factor, mscale_val) / get_mscale_func(factor, mscale_all_dim))
        else:
            # 否则使用标准的 factor 缩放
            mscale = float(get_mscale_func(factor, 1.0))

        # 2.2 计算混合频率 (Frequency Mixing)
        # 插值频率 (Interpolation / Low Frequency)
        inv_freq_interpolation = 1.0 / (factor * (base ** (torch.arange(0, dim, 2, device=device).float() / dim)))
        
        # 辅助函数：根据旋转次数反解维度索引
        def yarn_find_correction_dim(num_rotations, dim, base, max_pos):
            return (dim * math.log(max_pos / (num_rotations * 2 * math.pi))) / (2 * math.log(base))

        # 辅助函数：计算 Ramp 范围
        low_dim = yarn_find_correction_dim(beta_fast, dim, base, original_max_pos)
        high_dim = yarn_find_correction_dim(beta_slow, dim, base, original_max_pos)
        
        # 限制范围
        low_dim = max(math.floor(low_dim), 0)
        high_dim = min(math.ceil(high_dim), dim - 1)

        # 生成线性 Ramp Mask
        def yarn_linear_ramp_mask(min_v, max_v, size):
            if min_v == max_v: max_v += 0.001
            linear_func = (torch.arange(size, dtype=torch.float32, device=device) - min_v) / (max_v - min_v)
            return torch.clamp(linear_func, 0, 1)

        ramp_mask = yarn_linear_ramp_mask(low_dim, high_dim, dim // 2)

        # 混合频率: 
        inv_freq_mask = (1.0 - ramp_mask) # 此时 1 代表高频(保留), 0 代表低频(插值)
        
        # 最终频率
        inv_freq = inv_freq_interpolation * (1 - inv_freq_mask) + inv_freq * inv_freq_mask

    # 3. 生成 Cache (通用逻辑)
    # Create position indexes `[0, 1, ..., max_seq_len - 1]`
    t = torch.arange(max_seq_len, dtype=inv_freq.dtype, device=device)

    # Outer product: [max_seq_len, dim // 2]
    idx_theta = torch.outer(t, inv_freq).float()

    # 4. 拼接与生成 Cos/Sin
    # Qwen/Llama implementation: cat([x, x]) to match rotary application style
    freqs = torch.cat([idx_theta, idx_theta], dim=-1)
    
    # 5. 应用 mscale (这是 YaRN 的关键步骤，如果是标准 RoPE，mscale 为 1.0)
    # [max_seq_len, dim * 2]
    rope_cache = torch.cat([freqs.cos() * mscale, freqs.sin() * mscale], dim=-1)
    
    return rope_cache


def rotate_half(x: torch.Tensor) -> torch.Tensor:
    """Rotates half the hidden dims of the input."""
    x1 = x[..., : x.shape[-1] // 2]
    x2 = x[..., x.shape[-1] // 2 :]
    return torch.cat((-x2, x1), dim=-1)


def reshape_for_broadcast(rope_cache: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
    """
    Reshape frequency tensor (represented by cos, sin) for broadcasting it with another tensor.

    This function reshapes the frequency tensor to have the same shape as the target tensor 'x'
    for the purpose of broadcasting the frequency tensor during element-wise operations.

    The input freqs_cis tensor is assumed to be of shape (max_seqlen, head_dim * 2),
    and the first seqlen elements will be sliced, but dim must match x.

    Args:
        rope_cache (torch.Tensor): RoPE tensor (cos and sin) to be reshaped.
        x (torch.Tensor): Target tensor for broadcasting compatibility.

    Returns:
        torch.Tensor: Reshaped frequency tensor.
    """
    ndim = x.ndim
    assert ndim > 1
    _, seqlen, _, head_dim = x.shape
    rope_cache = rope_cache[0:seqlen]
    # The shape of rope_cache is (seqlen, head_dim * 2) because we concate cos and sin
    assert rope_cache.shape == (seqlen, head_dim * 2)
    shape = [-1, seqlen, 1, head_dim * 2]
    return rope_cache.view(*shape)


def apply_rotary_emb(
    xq: torch.Tensor, xk: torch.Tensor, rope_cache: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    # input tensor x has shape [bsz, seq_len, num_heads, head_dim]
    head_dim = xq.shape[-1]

    # reshape for broadcast
    rope_cache = reshape_for_broadcast(rope_cache, xq)

    # [bsz, seq_len, 1, head_dim]
    cos = rope_cache[..., :head_dim].to(dtype=xq.dtype, device=xq.device)
    sin = rope_cache[..., head_dim:].to(dtype=xq.dtype, device=xq.device)

    # xq:  [bsz, seq_len, num_heads, head_dim]
    # xk:  [bsz, seq_len, num_kv_heads, head_dim]
    xq_out = (xq * cos) + (rotate_half(xq) * sin)
    xk_out = (xk * cos) + (rotate_half(xk) * sin)
    return xq_out.type_as(xq), xk_out.type_as(xk)


def repeat_kv(x: torch.Tensor, n_rep: int) -> torch.Tensor:
    """torch.repeat_interleave(x, dim=2, repeats=n_rep)"""
    bs, slen, n_kv_heads, head_dim = x.shape
    if n_rep == 1:
        return x
    return (
        torch.unsqueeze(x, dim=3)
        .expand(bs, slen, n_kv_heads, n_rep, head_dim)
        .reshape(bs, slen, n_kv_heads * n_rep, head_dim)
    )


class Attention(nn.Module):
    """
    Multi-head attention module.

    Args:
        model_args (TransformerModelArgs): Model configuration arguments.

    Attributes:
        n_kv_heads (int): Number of key and value heads.
        n_heads (int): Number of query heads.
        n_rep (int): Number of repetitions for local heads.
        head_dim (int): Dimension size of each attention head.
        wq (Linear): Linear transformation for queries.
        wk (Linear): Linear transformation for keys.
        wv (Linear): Linear transformation for values.
        wo (Linear): Linear transformation for output.

    """

    def __init__(self, model_args: Qwen3ModelArgs):
        super().__init__()
        self.n_heads = model_args.n_heads
        self.n_kv_heads = (
            model_args.n_heads
            if model_args.n_kv_heads is None
            else model_args.n_kv_heads
        )
        self.n_rep = self.n_heads // self.n_kv_heads
        self.head_dim = model_args.head_dim
        self.scaling = self.head_dim**-0.5
        self.use_flex_attn = getattr(model_args, "use_flex_attn", False)

        # RMSNorm added here to the here to include the q-k norm
        # This is one of the main differences between Llama3 and Qwen3
        if model_args.qk_norm:
            self.q_norm = nn.RMSNorm(
                self.head_dim, eps=model_args.norm_eps, elementwise_affine=True
            )
            self.k_norm = nn.RMSNorm(
                self.head_dim, eps=model_args.norm_eps, elementwise_affine=True
            )
        else:
            self.q_norm = None
            self.k_norm = None

        self.wq = nn.Linear(
            model_args.dim, model_args.n_heads * self.head_dim, bias=False
        )
        self.wk = nn.Linear(model_args.dim, self.n_kv_heads * self.head_dim, bias=False)
        self.wv = nn.Linear(model_args.dim, self.n_kv_heads * self.head_dim, bias=False)
        self.wo = nn.Linear(
            model_args.n_heads * self.head_dim, model_args.dim, bias=False
        )
        self.pe_class_name = getattr(model_args, "pe_class_name", "RoPE")

        if self.use_flex_attn:
            self.inner_attention = FlexAttentionWrapper()
        else:
            self.inner_attention = ScaledDotProductAttentionWrapper()
            
    def init_weights(self, init_std: float):
        for linear in (self.wq, self.wk, self.wv):
            nn.init.trunc_normal_(linear.weight, mean=0.0, std=0.02)
        nn.init.trunc_normal_(self.wo.weight, mean=0.0, std=init_std)
        if self.q_norm is not None:
            self.q_norm.reset_parameters()
        if self.k_norm is not None:
            self.k_norm.reset_parameters()

    def forward(
        self,
        x: torch.Tensor,
        rope_cache: torch.Tensor,
        attention_masks: AttentionMasksType | None,
    ):
        """
        Forward pass of the attention module.

        Args:
            x (torch.Tensor): Input tensor.

        Returns:
            torch.Tensor: Output tensor after attention.

        """

        bs, seqlen, _ = x.shape
        xq, xk, xv = self.wq(x), self.wk(x), self.wv(x)

        # Use -1 instead of `n_heads` (or `n_kv_heads`) to infer the actual
        # local heads from sizes of xq, xk, and xv as TP may have sharded them
        # after the above linear ops.
        xq = xq.view(bs, seqlen, -1, self.head_dim)
        xk = xk.view(bs, seqlen, -1, self.head_dim)
        xv = xv.view(bs, seqlen, -1, self.head_dim)

        # Adding the q_norm and k_norm here
        # Last layer of adding q-k norm
        if self.q_norm:
            xq = self.q_norm(xq)
        if self.k_norm:
            xk = self.k_norm(xk)

        # Apply rotary embedding
        if self.pe_class_name in ["RoPE", "R-ScoPE"]:
            xq, xk = apply_rotary_emb(xq, xk, rope_cache)

        # repeat k/v heads if n_kv_heads < n_heads
        keys = repeat_kv(xk, self.n_rep)  # (bs, seqlen, n_local_heads, head_dim)
        values = repeat_kv(xv, self.n_rep)  # (bs, seqlen, n_local_heads, head_dim)

        xq = xq.transpose(1, 2)  # (bs, n_local_heads, seqlen, head_dim)
        xk = keys.transpose(1, 2)  # (bs, n_local_heads, seqlen, head_dim)
        xv = values.transpose(1, 2)  # (bs, n_local_heads, seqlen, head_dim)

        if self.use_flex_attn:
            assert isinstance(attention_masks, BlockMask), attention_masks
            if self.pe_class_name == "ALiBi":
                bias = get_alibi_bias(self.n_heads)
                output = self.inner_attention(xq, xk, xv, block_mask=attention_masks, bias=bias.to(x))
            else:
                output = self.inner_attention(xq, xk, xv, block_mask=attention_masks)
        else:
            assert attention_masks is None
            output = self.inner_attention(xq, xk, xv)

        output = output.transpose(
            1, 2
        ).contiguous()  # (bs, seqlen, n_local_heads, head_dim)

        output = output.view(bs, seqlen, -1)
        return self.wo(output)


class FeedForward(nn.Module):
    """
    FeedForward module

    Args:
        dim (int): Input dimension.
        hidden_dim (int): Hidden dimension of the feedforward layer.
        multiple_of (int): Value to ensure hidden dimension is a multiple of this value.
        ffn_dim_multiplier (float | None): Custom multiplier for hidden dimension. Defaults to None.

    Attributes:
        w1 (Linear): Linear transformation for the first layer.
        w2 (Linear): Linear transformation for the second layer.
        w3 (Linear): Linear transformation for the third layer.

    """

    def __init__(
        self,
        dim: int,
        hidden_dim: int,
    ):
        super().__init__()

        # Hidden dimension is directly added from the model argsS
        self.w1 = nn.Linear(dim, hidden_dim, bias=False)
        self.w2 = nn.Linear(hidden_dim, dim, bias=False)
        self.w3 = nn.Linear(dim, hidden_dim, bias=False)

    def forward(self, x):
        return self.w2(F.silu(self.w1(x)) * self.w3(x))

    def init_weights(self, init_std: float):
        nn.init.trunc_normal_(self.w1.weight, mean=0.0, std=0.02)
        for linear in (self.w2, self.w3):
            nn.init.trunc_normal_(linear.weight, mean=0.0, std=init_std)


class TransformerBlock(nn.Module):
    """
    TransformerBlock Module

    Args:
        layer_id (int): Identifier for the layer.
        model_args (TransformerModelArgs): Model configuration arguments.

    Attributes:
        n_heads (int): Number of attention heads.
        dim (int): Dimension size of the model.
        head_dim (int): Dimension size of each attention head.
        attention (Attention): Attention module.
        feed_forward (FeedForward): FeedForward module.
        layer_id (int): Identifier for the layer.
        attention_norm (RMSNorm): Layer normalization for attention output.
        ffn_norm (RMSNorm): Layer normalization for feedforward output.

    """

    def __init__(self, layer_id: int, model_args: Qwen3ModelArgs):
        super().__init__()
        self.n_heads = model_args.n_heads
        self.dim = model_args.dim

        self.attention = Attention(model_args)

        self.moe_enabled = model_args.moe_enabled
        if self.moe_enabled:
            self.moe = MoE(
                model_args.moe_args,
                dim=model_args.dim,
                hidden_dim=model_args.moe_inter_dim,
            )
        else:
            self.feed_forward = FeedForward(
                dim=model_args.dim, hidden_dim=model_args.hidden_dim
            )
        self.attention_norm = nn.RMSNorm(model_args.dim, eps=model_args.norm_eps)
        self.ffn_norm = nn.RMSNorm(model_args.dim, eps=model_args.norm_eps)

        if model_args.depth_init:
            self.weight_init_std = 0.02 / (2 * (layer_id + 1)) ** 0.5
        else:
            self.weight_init_std = 0.02 / (2 * model_args.n_layers) ** 0.5

    def forward(
        self,
        x: torch.Tensor,
        rope_cache: torch.Tensor,
        attention_masks: AttentionMasksType | None,
    ):
        """
        Perform a forward pass through the TransformerBlock.

        Args:
            x (torch.Tensor): Input tensor.
            freqs_cis (torch.Tensor): Precomputed cosine and sine frequencies.

        Returns:
            torch.Tensor: Output tensor after applying attention and feedforward layers.

        """
        x = x + self.attention(self.attention_norm(x), rope_cache, attention_masks)

        if self.moe_enabled:
            x = x + self.moe(self.ffn_norm(x))
        else:
            x = x + self.feed_forward(self.ffn_norm(x))
        return x

    def init_weights(self, buffer_device: torch.device):
        for norm in (self.attention_norm, self.ffn_norm):
            norm.reset_parameters()
        self.attention.init_weights(self.weight_init_std)
        if self.moe_enabled:
            self.moe.init_weights(self.weight_init_std, buffer_device)
        else:
            self.feed_forward.init_weights(self.weight_init_std)


class Qwen3Model(nn.Module, ModelProtocol):
    """
    Qwen3Model Module

    Args:
        model_args (TransformerModelArgs): Model configuration arguments.

    Attributes:
        model_args (TransformerModelArgs): Model configuration arguments.
        vocab_size (int): Vocabulary size.
        n_layers (int): Number of layers in the model.
        tok_embeddings (ParallelEmbedding): Token embeddings.
        layers (torch.nn.ModuleList): List of Transformer blocks.
        norm (RMSNorm): Layer normalization for the model output.
        output (ColumnParallelLinear): Linear layer for final output.
        freqs_cis (torch.Tensor): Precomputed cosine and sine frequencies.

    """

    def __init__(self, model_args: Qwen3ModelArgs):
        super().__init__()
        self.model_args = model_args
        self.vocab_size = model_args.vocab_size
        self.n_layers = model_args.n_layers
        self.eos_id = model_args.eos_id
        self.head_dim = model_args.head_dim

        self.tok_embeddings = nn.Embedding(model_args.vocab_size, model_args.dim)

        self.register_buffer(
            "rope_cache", self._precompute_rope_cache(), persistent=False
        )
        self.register_buffer("scope", torch.empty(0), persistent=False)
        self.pe_class_name = getattr(model_args, "pe_class_name", "RoPE")

        self.layers = torch.nn.ModuleDict()
        for layer_id in range(model_args.n_layers):
            self.layers[str(layer_id)] = TransformerBlock(layer_id, model_args)
        self.norm = nn.RMSNorm(model_args.dim, eps=model_args.norm_eps)

        self.output = nn.Linear(model_args.dim, model_args.vocab_size, bias=False)

    def init_weights(
        self,
        buffer_device: torch.device | None = None,
    ):
        """
        [Note: On ``init_weights`` vs. ``reset_parameters``]
        Modules may define ``reset_parameters`` to initialize parameter values.
        ``reset_parameters`` is meant to only initialize directly owned
        parameters/buffers, not those of their child modules, and it can be
        used to give the initial values for these tensors.
        Separately, users may want custom initialization for their modules,
        different from that in ``reset_parameters``. For this, we define
        ``init_weights``. We only call it in the constructor of this
        ``Transformer`` root module to avoid reinitializing tensors.
        """
        buffer_device = buffer_device or self.rope_cache.device
        with torch.device(buffer_device):
            self.rope_cache = self._precompute_rope_cache()
            n_heads = self.model_args.n_heads
            max_seq_len = self.model_args.max_seq_len
            fib_seq = fibonacci_sequence(n_heads)
            sco_seq = power_within_max_sequence(n_heads, max_seq_len)
            bin_seq = power_of_two_sequence(n_heads)
            
            if self.pe_class_name == "ScoPE" or self.pe_class_name == "R-ScoPE":
                self.scope = torch.tensor(sco_seq, dtype=torch.float32)
            if self.pe_class_name == "MAPE":
                self.scope = torch.tensor(bin_seq, dtype=torch.float32)
            if self.pe_class_name == "FAPE":
                self.scope = torch.tensor(fib_seq, dtype=torch.float32)
            
            if self.pe_class_name in ["ScoPE-1.2", "ScoPE-1.3", "ScoPE-1.4", "ScoPE-1.5", "ScoPE-a", "ScoPE-b", "ScoPE-c", "ScoPE-d", "ScoPE-e", "ScoPE-f", "ScoPE-g"]:
                coef = {
                    "ScoPE-1.2": 1.2,
                    "ScoPE-1.3": 1.3,
                    "ScoPE-1.4": 1.4,
                    "ScoPE-1.5": 1.5,
                    "ScoPE-a": 1.8,
                    "ScoPE-b": 1.9,
                    "ScoPE-c": 2.0,
                    "ScoPE-d": 2.1,
                    "ScoPE-e": 2.2,
                    "ScoPE-f": 2.5,
                    "ScoPE-g": 3.0,
                }
                self.scope = torch.tensor(power_of_k_sequence(coef[self.pe_class_name], n_heads), dtype=torch.float32)

            if self.pe_class_name in ["ScoPE-u"]:
                self.scope = torch.tensor(uniform_within_max_sequence(n_heads, max_seq_len), dtype=torch.float32)
                
            if self.pe_class_name in ["ScoPE-x"]:
                self.scope = torch.tensor([1, 113, 227, 341, 455, 568, 682, 796, 910, 1024], dtype=torch.float32)
            
            if self.pe_class_name in ["ScoPE-x" + str(i) for i in range(1,200)]:
                val = int(self.pe_class_name[7:])
                self.scope = torch.tensor([val] + [1024]*9, dtype=torch.float32)

            self.scope = torch.where(self.scope < 1, 1, self.scope).long()
        if self.tok_embeddings is not None:
            nn.init.normal_(self.tok_embeddings.weight)
        for layer in self.layers.values():
            if layer is not None:
                layer.init_weights(buffer_device)
        if self.norm is not None:
            self.norm.reset_parameters()
        final_out_std = self.model_args.dim**-0.5
        cutoff_factor = 3

        # If weight tying is enabled, we don't need to initialize the output layer
        if self.output is not None:
            nn.init.trunc_normal_(
                self.output.weight,
                mean=0.0,
                std=final_out_std,
                a=-cutoff_factor * final_out_std,
                b=cutoff_factor * final_out_std,
            )

    def _precompute_rope_cache(self) -> torch.Tensor:
        if self.model_args.rope_scaling_type is None:
            return precompute_rope_cache(
                self.model_args.head_dim,
                self.model_args.max_seq_len,
                self.model_args.rope_theta,
            )
        else:
            scaling_args = {
                "type": "yarn",
                "factor": self.model_args.rope_scaling_factor,
                "original_max_position_embeddings": self.model_args.original_max_seq_len,
                "beta_fast": self.model_args.beta_fast,
                "beta_slow": self.model_args.beta_slow,
                "mscale": self.model_args.mscale,
                "mscale_all_dim": self.model_args.mscale_all_dim,
            }
            return precompute_rope_cache_yarn(
                self.model_args.head_dim,
                self.model_args.max_seq_len,
                self.model_args.rope_theta,
                scaling_args,
            )
    def get_attention_masks(
        self,
        input_batch: torch.Tensor,
        tokenizer: BaseTokenizer,
        extra_inputs: dict[str, torch.Tensor] | None = None,
    ) -> AttentionMasksType:
        mask_mods = [get_causal_mask_mod()]
        match self.model_args.attn_mask_type:
            case "causal":
                B = 1
            case "block_causal":
                B = input_batch.shape[0]
                mask_mods.append(get_document_mask_mod(input_batch, tokenizer.eos_id))
            case _:
                raise ValueError(
                    f"Unknown attention mask type: {self.model_args.attn_mask_type}"
                )
        if self.model_args.pe_class_name not in ["RoPE", "NoPE", "ALiBi", "SinuA", "SinuB"]:
            mask_mods.append(get_scope_mask_mod(self.scope))
            H = self.model_args.n_heads
        else:
            H = None
        return create_attention_mask(
            and_masks(*mask_mods), B, H, input_batch.shape[1], input_batch.shape[1]
        )

    def forward(
        self,
        tokens: torch.Tensor,
        attention_masks: AttentionMasksType | None = None,
    ):
        """
        Perform a forward pass through the Transformer model.

        Args:
            tokens (torch.Tensor): Input token indices if pipeline parallelism is not enabled.
                If pipeline parallelism is enabled, this will be the input token indices
                for the ranks on the first pipeline stage. This will be the activation of the
                previous pipeline stage if the current rank is not on the first stage.

        Returns:
            torch.Tensor: Output logits after applying the Transformer model.

        """
        # passthrough for nonexistent layers, allows easy configuration of pipeline parallel stages
        h = self.tok_embeddings(tokens) if self.tok_embeddings else tokens

        if self.pe_class_name == "SinuA" and self.tok_embeddings:
            h = apply_sinusoidal_bias(h)

        for layer in self.layers.values():
            h = layer(h, self.rope_cache, attention_masks)

        h = self.norm(h) if self.norm else h
        output = self.output(h) if self.output else h
        return output
