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
from torchtitan.models.moe import MoEArgs
from torchtitan.models.utils import get_moe_model_nparams_and_flops
from torchtitan.protocols.train_spec import BaseModelArgs

from torchtitan.tools.logging import logger
from typing import Optional


@dataclass
class Qwen3ModelArgs(BaseModelArgs):

    dim: int = 1024
    n_layers: int = 28
    n_heads: int = 16
    n_kv_heads: int = 8
    vocab_size: int = 151936
    head_dim: int = 128
    hidden_dim: int = 3072

    norm_eps: float = 1e-6
    rope_theta: float = 1000000
    qk_norm: bool = True
    max_seq_len: int = 4096
    depth_init: bool = True

    use_flex_attn: bool = True
    attn_mask_type: str = "block_causal"
    eos_id: int = 151645

    enable_weight_tying: bool = False

    # MoE params
    moe_enabled: bool = False
    moe_inter_dim: int = 768
    moe_args: MoEArgs = field(default_factory=MoEArgs)
    
    pe_class_name: str = "RoPE"
    gate: bool = False
    softmax_scales: str = "none"

    # === 新增 YaRN 相关参数 ===
    rope_scaling_type: Optional[str] = None  # 例如 "yarn"
    rope_scaling_factor: float = 1.0         # 扩展倍数，例如 8.0
    original_max_seq_len: int = 4096  # 原始训练长度
    beta_fast: int = 32
    beta_slow: int = 1
    mscale: float = 1.0
    mscale_all_dim: float = 0.0 # 0.0 means not used, usually 0.1 * mscale

    def update_from_config(self, job_config: JobConfig, **kwargs) -> None:
        seq_len = job_config.training.seq_len
        if seq_len > self.max_seq_len:
            logger.warning(
                f"Sequence length {seq_len} exceeds original maximum {self.max_seq_len}."
            )
        self.max_seq_len = seq_len

        self.moe_args._debug_force_load_balance = (
            job_config.training.debug_moe_force_load_balance
        )
        
        self.pe_class_name = job_config.model.pe_class_name
        if "tokenizer" in kwargs:
            self.vocab_size = kwargs["tokenizer"].vocab_size
        if job_config.model.n_layers > -1:
            self.n_layers = job_config.model.n_layers
        if job_config.model.n_heads > -1:
            self.n_heads = job_config.model.n_heads
        if job_config.model.n_kv_heads > -1:
            self.n_kv_heads = job_config.model.n_kv_heads
        if job_config.model.scale_factor > -1:
            self.rope_scaling_factor = job_config.model.scale_factor
        if job_config.model.softmax_scales != "none":
            self.softmax_scales = job_config.model.softmax_scales

    def get_nparams_and_flops(
        self, model: nn.Module, seq_len: int
    ) -> tuple[int, float]:
        return get_moe_model_nparams_and_flops(self, model, seq_len)
