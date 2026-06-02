# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.
#
# Copyright (c) Meta Platforms, Inc. All Rights Reserved.


from dataclasses import dataclass, field

from torch import nn

from torchtitan.config import JobConfig
from torchtitan.models.utils import get_dense_model_nparams_and_flops
from torchtitan.protocols.model import BaseModelArgs
from torchtitan.tools.logging import logger
from typing import Optional


@dataclass
class RoPEScalingArgs:
    scaling_factor: float = 8.0
    low_freq_factor: float = 1.0
    high_freq_factor: float = 4.0
    original_max_position_embeddings: int = 8192


@dataclass
class TransformerModelArgs(BaseModelArgs):
    dim: int = 4096
    n_layers: int = 32
    n_heads: int = 32
    n_kv_heads: int | None = None
    vocab_size: int = 128256
    multiple_of: int = 256  # make SwiGLU hidden layer size multiple of large power of 2
    ffn_dim_multiplier: float | None = None
    norm_eps: float = 1e-5
    rope_theta: float = 10000
    rope_scaling_args: RoPEScalingArgs = field(default_factory=RoPEScalingArgs)

    max_seq_len: int = 131072
    # If `True`, then each transformer block init uses its layer ID, and if
    # `False`, each uses the total number of transformer blocks
    depth_init: bool = True

    use_flex_attn: bool = True
    attn_mask_type: str = "causal"
    eos_id: int = 0
    
    pe_class_name: str = "RoPE"
    rope_dim: int | None = None 
    # === 新增 YaRN 相关参数 ===
    rope_scaling_type: Optional[str] = None  # 例如 "yarn"
    rope_scaling_factor: float = 1.0         # 扩展倍数，例如 8.0
    original_max_seq_len: int = 4096  # 原始训练长度
    beta_fast: int = 32
    beta_slow: int = 1
    mscale: float = 1.0
    mscale_all_dim: float = 0.0 # 0.0 means not used, usually 0.1 * mscale

    scope_scale: float = 1.0  # YaRN scope scale factor

    def update_from_config(self, job_config: JobConfig, **kwargs) -> None:
        seq_len = job_config.training.seq_len
        if seq_len > self.max_seq_len:
            logger.warning(
                f"Sequence length {seq_len} exceeds original maximum {self.max_seq_len}."
            )
        self.max_seq_len = seq_len

        if job_config.parallelism.context_parallel_degree > 1 and self.use_flex_attn:
            # raise NotImplementedError(
            #     "CP support for FlexAttention is still in progress."
            # )
            pass
        
        self.pe_class_name = job_config.model.pe_class_name
        if "tokenizer" in kwargs:
            self.vocab_size = kwargs["tokenizer"].vocab_size
        if job_config.model.n_layers > -1:
            self.n_layers = job_config.model.n_layers
        if job_config.model.scale_factor > -1:
            self.rope_scaling_factor = job_config.model.scale_factor

    def get_nparams_and_flops(
        self, model: nn.Module, seq_len: int
    ) -> tuple[int, float]:
        return get_dense_model_nparams_and_flops(self, model, seq_len)
