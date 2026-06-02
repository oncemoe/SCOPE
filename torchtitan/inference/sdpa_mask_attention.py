import functools
from typing import Optional
import torch
import numpy as np
# from torchtitan.inference.flash_attention import prefill_flash_attention
# from torchtitan.inference.flash_decoding import flash_decoding_varying_window as decoding_flash_attention

from torchtitan.inference.flash_mask_attention import decoding_flash_attention_sliding, prefill_flash_attention_sliding
from transformers.models.llama.modeling_llama import repeat_kv
from torchtitan.models.mask import (
    fibonacci_sequence,
    power_of_two_sequence,
    power_within_max_sequence
)
import math

ATTR_WIN = "window_size_per_head"
ATTR_SCALE = "scale_query"
ATTR_DYN_SCOPE = "dynamic_scope"
ATTR_SSM = "use_softmax_scales"

def entropy_approximate(k, base=4096, sigma=1):
    n = base * k
    x = sigma
    y1 = x * np.sqrt(2 * np.log(n)) + np.exp(-x * 0.5 - np.log(1 + np.exp(1 * x - 3))) * np.log(n)
    y2 = x * np.log(np.exp(-x) + np.exp(-np.sqrt(2 * np.log(n))))
    y = y1 + y2
    return y


@functools.lru_cache(1)
def _get_sliding_windows(num_heads: int, seq_length: int, device: torch.device) -> torch.Tensor:
    """
    生成 Per-Head Sliding Window 配置。
    """
    # windows = power_of_two_sequence(num_heads)
    windows = power_within_max_sequence(num_heads, seq_length)
    # windows = torch.full((num_heads,), 1024, device=device, dtype=torch.int32)
    # print(windows)
    return torch.tensor(windows, device=device, dtype=torch.long)


@functools.lru_cache(1)
def _parse_sliding_windows(module, device) -> torch.Tensor:
    ws = module.window_size_per_head
    if isinstance(ws, list) or isinstance(ws, tuple):
        window_sizes = torch.tensor(ws, device=device, dtype=torch.long)
    else:
        window_sizes = ws
    return window_sizes

def triton_sdpa_attention_forward(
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

    if hasattr(module, "window_size_per_head"):
        window_sizes = _parse_sliding_windows(module, query.device)
    else:
        window_sizes = _get_sliding_windows(H_Q, 1e8, query.device) # a default value, in case we forget to set it
    
    # Adjust window sizes based on current sequence length
    if hasattr(module, ATTR_DYN_SCOPE) and module.dynamic_scope:
        cur_window_sizes = _get_sliding_windows(H_Q, KV_Len, query.device)
        window_sizes = torch.maximum(window_sizes, cur_window_sizes)
        #window_sizes[-1] = KV_Len  # Ensure at least one head has full attention
    
    if hasattr(module, ATTR_SCALE) and module.scale_query:
        if KV_Len > 4096:
            cur_window_sizes = _get_sliding_windows(H_Q, KV_Len, query.device)
            nope_temperature = 0.15 * cur_window_sizes.log() - 0.2
            nope_temperature = torch.where(cur_window_sizes > 4096, nope_temperature, 1)
            query *= nope_temperature.view(1, -1, 1, 1)
    
    if not query.is_contiguous(): query = query.contiguous()
    if not key.is_contiguous(): key = key.contiguous()
    if not value.is_contiguous(): value = value.contiguous()

    if Q_Len == 1:
        attn_output = decoding_flash_attention_sliding(
            query, key, value, 
            window_sizes=window_sizes
        )
    else:
        # note: scaling is different in prefill
        attn_output = prefill_flash_attention_sliding(
            query, key, value,
            window_sizes=window_sizes,
            is_causal=True,
        )
    attn_output = attn_output.transpose(1, 2).contiguous()
    return attn_output, None


# =========================================================================
#  TEST & BENCHMARK SUITE (Append to spda_attention.py)
# =========================================================================
import torch.nn.functional as F
import unittest
import time

class FlashAttnTestUtils:
    """辅助工具类：提供 PyTorch 原生实现的参考用于对比"""
    
    @staticmethod
    def manual_sdpa_sliding(q, k, v, window_sizes, is_causal=True, cache_len=0, scale=None):
        """
        PyTorch 原生实现的 Sliding Window Attention (慢速参考实现)
        """
        B, H, Q_Len, D = q.shape
        K_Len = k.shape[2]
        
        if scale is None:
            scale = D ** -0.5
            
        # 1. 计算 Attention Score: [B, H, Q, K]
        # 使用 float32 进行累加保证精度，作为 Gold Standard
        q_f32 = q.float()
        k_f32 = k.float()
        v_f32 = v.float()
        
        sim = torch.einsum("bhqd, bhkd -> bhqk", q_f32, k_f32) * scale
        
        # 2. 构造 Mask
        # Q 的全局索引: [cache_len, cache_len + Q_Len)
        # K 的全局索引: [0, K_Len)
        q_idx_global = torch.arange(Q_Len, device=q.device)[:, None] + cache_len
        k_idx_global = torch.arange(K_Len, device=k.device)[None, :]
        
        # [Q, K] 矩阵
        # Causal: K <= Q
        mask_causal = k_idx_global <= q_idx_global
        
        # 处理每个头的不同 Window Size
        final_out = torch.zeros_like(q_f32)
        
        for h in range(H):
            w = window_sizes[h].item()
            # Sliding: Q - K <= w  =>  K >= Q - w
            mask_window = (q_idx_global - k_idx_global) <= w
            
            if is_causal:
                mask = mask_causal & mask_window
            else:
                mask = mask_window
                
            sim_h = sim[:, h, :, :] # [B, Q, K]
            sim_h = sim_h.masked_fill(~mask.to(sim_h.device), float("-inf"))
            
            attn_h = F.softmax(sim_h, dim=-1)
            
            # [B, Q, K] @ [B, K, D] -> [B, Q, D]
            final_out[:, h, :, :] = torch.matmul(attn_h, v_f32[:, h, :, :])
            
        return final_out.to(q.dtype)


class TestTritonFlashAttention(unittest.TestCase):
    
    def setUp(self):
        torch.manual_seed(42)
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        if self.device == "cpu":
            self.skipTest("Triton requires CUDA")
        
        # 简单的 Mock Module 用于传参
        class MockModule: pass
        self.module = MockModule()

    def assert_close(self, a, b, atol=1e-2, rtol=1e-2, msg=""):
        """自定义断言，打印最大误差"""
        diff = torch.abs(a - b)
        max_diff = diff.max().item()
        mean_diff = diff.mean().item()
        if max_diff > atol:
            print(f"\n[FAIL] {msg}  Failed")
        else:
            print(f"\n[PASS] {msg}")
        print(f"Max Diff: {max_diff:.6f}, Mean Diff: {mean_diff:.6f}")
        print(f"Ref Max: {a.max()}, Tri Max: {b.max()}")
        self.assertTrue(max_diff <= atol, f"{msg} Max diff {max_diff} > {atol}")

    # ==========================================
    # 1. 基础功能测试 (Correctness)
    # ==========================================

    def test_01_standard_prefill(self):
        """测试标准的 Prefill (Q=K)"""
        B, H, L, D = 2, 4, 256, 64
        w_sizes = torch.full((H,), L, device=self.device, dtype=torch.int32) # Infinite window
        setattr(self.module, ATTR_WIN, w_sizes.tolist())
        
        q = torch.randn(B, H, L, D, device=self.device, dtype=torch.float16)
        k = torch.randn(B, H, L, D, device=self.device, dtype=torch.float16)
        v = torch.randn(B, H, L, D, device=self.device, dtype=torch.float16)
        
        ref = FlashAttnTestUtils.manual_sdpa_sliding(q, k, v, w_sizes, is_causal=True)
        tri, _ = triton_sdpa_attention_forward(self.module, q, k, v, window_sizes=w_sizes, is_causal=True)
        tri = tri.transpose(1, 2)
        
        self.assert_close(ref, tri, msg="Standard Prefill")

    def test_02_decoding(self):
        """测试 Decoding (Q=1)"""
        B, H, K_Len, D = 4, 8, 1024, 64
        # 窗口大小小于 K_Len，测试 Sliding 逻辑
        w_sizes = torch.full((H,), 512, device=self.device, dtype=torch.int32)
        setattr(self.module, ATTR_WIN, w_sizes.tolist())
        
        q = torch.randn(B, H, 1, D, device=self.device, dtype=torch.float16)
        k = torch.randn(B, H, K_Len, D, device=self.device, dtype=torch.float16)
        v = torch.randn(B, H, K_Len, D, device=self.device, dtype=torch.float16)
        
        # Decoding 时 Cache Len = K_Len - 1 (因为 Q 是第 K_Len 个 token)
        ref = FlashAttnTestUtils.manual_sdpa_sliding(q, k, v, w_sizes, is_causal=True, cache_len=K_Len-1)
        tri, _ = triton_sdpa_attention_forward(self.module, q, k, v, window_sizes=w_sizes, is_causal=True)
        tri = tri.transpose(1, 2)
        
        self.assert_close(ref, tri, msg="Decoding")

    def test_03_chunked_prefill(self):
        """测试分块 Prefill (1 < Q < K)"""
        B, H, D = 1, 4, 64
        Total_Seq = 1000
        Chunk_Size = 200
        Past_Len = 800
        
        # 模拟：历史有 800，现在新来 200
        # Q 对应 index [800, 999]
        # K 对应 index [0, 999]
        
        w_sizes = torch.full((H,), 256, device=self.device, dtype=torch.int32)
        setattr(self.module, ATTR_WIN, w_sizes.tolist())
        
        q = torch.randn(B, H, Chunk_Size, D, device=self.device, dtype=torch.float16)
        k = torch.randn(B, H, Total_Seq, D, device=self.device, dtype=torch.float16)
        v = torch.randn(B, H, Total_Seq, D, device=self.device, dtype=torch.float16)
        
        ref = FlashAttnTestUtils.manual_sdpa_sliding(q, k, v, w_sizes, is_causal=True, cache_len=Past_Len)
        tri, _ = triton_sdpa_attention_forward(self.module, q, k, v, window_sizes=w_sizes, is_causal=True)
        tri = tri.transpose(1, 2)
        
        self.assert_close(ref, tri, msg="Chunked Prefill")

    # ==========================================
    # 2. 边界条件与特殊情况 (Edge Cases)
    # ==========================================

    def test_04_variable_windows(self):
        """测试不同 Head 使用极端的 Window Size"""
        B, H, L, D = 1, 5, 256, 32
        # Head 0: Window=0 (只看自己/对角线)
        # Head 1: Window=1 (看自己+前1个)
        # Head 2: Window=32 (正常)
        # Head 3: Window=Infinite (全注意力)
        # Head 4: Window > L
        w_sizes = torch.tensor([0, 1, 32, 10000, 512], device=self.device, dtype=torch.int32)
        setattr(self.module, ATTR_WIN, w_sizes.tolist())
        
        q = torch.randn(B, H, L, D, device=self.device, dtype=torch.float16)
        k = torch.randn(B, H, L, D, device=self.device, dtype=torch.float16)
        v = torch.randn(B, H, L, D, device=self.device, dtype=torch.float16)
        
        ref = FlashAttnTestUtils.manual_sdpa_sliding(q, k, v, w_sizes, is_causal=True)
        tri, _ = triton_sdpa_attention_forward(self.module, q, k, v, window_sizes=w_sizes, is_causal=True)
        tri = tri.transpose(1, 2)
        
        self.assert_close(ref, tri, msg="Variable Windows")

    def test_05_odd_dimensions(self):
        """测试非 2 的幂次维度 (测试 Padding/Boundary Check)"""
        # Triton Block 常见是 128/64，这里用素数或奇数打破对齐
        B, H = 2, 2
        L = 129     # Block M=128, 这里多 1 个
        D = 33      # Block D=64, 这里不满
        K_Len = 257 # Block N=64, 这里多 1 个
        
        w_sizes = torch.full((H,), 60, device=self.device, dtype=torch.int32)
        setattr(self.module, ATTR_WIN, w_sizes.tolist())
        
        q = torch.randn(B, H, L, D, device=self.device, dtype=torch.float16)
        k = torch.randn(B, H, K_Len, D, device=self.device, dtype=torch.float16)
        v = torch.randn(B, H, K_Len, D, device=self.device, dtype=torch.float16)
        
        # Chunked scenario: Cache_Len = 257 - 129 = 128
        ref = FlashAttnTestUtils.manual_sdpa_sliding(q, k, v, w_sizes, is_causal=True, cache_len=K_Len-L)
        tri, _ = triton_sdpa_attention_forward(self.module, q, k, v, window_sizes=w_sizes, is_causal=True)
        tri = tri.transpose(1, 2)
        
        self.assert_close(ref, tri, atol=2e-2, msg="Odd Dimensions")

    def test_06_gqa_logic(self):
        """测试 GQA (KV Heads < Q Heads) 的自动重复"""
        B, H_Q, H_KV, L, D = 2, 8, 2, 64, 64
        w_sizes = torch.full((H_Q,), 32, device=self.device, dtype=torch.int32)
        setattr(self.module, ATTR_WIN, w_sizes.tolist())
        
        q = torch.randn(B, H_Q, L, D, device=self.device, dtype=torch.float16)
        k = torch.randn(B, H_KV, L, D, device=self.device, dtype=torch.float16)
        v = torch.randn(B, H_KV, L, D, device=self.device, dtype=torch.float16)
        
        # 验证 Triton 代码内部是否自动 repeat 了
        tri, _ = triton_sdpa_attention_forward(self.module, q, k, v, window_sizes=w_sizes, is_causal=True)
        tri = tri.transpose(1, 2)
        
        # 手动 repeat 计算 reference
        k_rep = k.repeat_interleave(H_Q // H_KV, dim=1)
        v_rep = v.repeat_interleave(H_Q // H_KV, dim=1)
        ref = FlashAttnTestUtils.manual_sdpa_sliding(q, k_rep, v_rep, w_sizes, is_causal=True)
        
        self.assert_close(ref, tri, msg="GQA")

    # ==========================================
    # 3. 数值稳定性与数据类型 (Stability)
    # ==========================================

    def test_07_extreme_values(self):
        """测试极值输入，验证 Softmax 稳定性"""
        B, H, L, D = 1, 1, 64, 32
        w_sizes = torch.tensor([64], device=self.device, dtype=torch.int32)
        setattr(self.module, ATTR_WIN, w_sizes.tolist())
        
        # 制造极大的正负值，测试 exp 是否溢出
        q = torch.randn(B, H, L, D, device=self.device, dtype=torch.float16) * 10
        k = torch.randn(B, H, L, D, device=self.device, dtype=torch.float16) * 10
        v = torch.randn(B, H, L, D, device=self.device, dtype=torch.float16)
        
        ref = FlashAttnTestUtils.manual_sdpa_sliding(q, k, v, w_sizes, is_causal=True)
        tri, _ = triton_sdpa_attention_forward(self.module, q, k, v, window_sizes=w_sizes, is_causal=True)
        tri = tri.transpose(1, 2)
        
        # 极值下误差可能会稍大，因为 fp16 精度问题
        self.assert_close(ref, tri, atol=0.1, msg="Extreme Values Stability")

    def test_08_bf16_support(self):
        """测试 BFloat16 支持 (如果硬件支持)"""
        if not (torch.cuda.is_available() and torch.cuda.is_bf16_supported()):
            print("Skipping BF16 test (Hardware not supported)")
            return
            
        B, H, L, D = 2, 2, 128, 64
        w_sizes = torch.full((H,), L, device=self.device, dtype=torch.int32)
        setattr(self.module, ATTR_WIN, w_sizes.tolist())
        
        q = torch.randn(B, H, L, D, device=self.device, dtype=torch.bfloat16)
        k = torch.randn(B, H, L, D, device=self.device, dtype=torch.bfloat16)
        v = torch.randn(B, H, L, D, device=self.device, dtype=torch.bfloat16)
        
        # Triton BF16 vs Torch BF16
        # Torch reference might need to be promoted to float32 for stable comparison
        ref = FlashAttnTestUtils.manual_sdpa_sliding(q, k, v, w_sizes, is_causal=True)
        tri, _ = triton_sdpa_attention_forward(self.module, q, k, v, window_sizes=w_sizes, is_causal=True)
        tri = tri.transpose(1, 2)
        
        # BF16 has lower mantissa precision, relax tolerance
        self.assert_close(ref, tri, atol=2e-2, msg="BF16 Support")

# ==========================================
# 4. 性能基准测试 (Benchmark)
# ==========================================

def run_benchmark():
    print("\n" + "="*50)
    print("Running Performance Benchmark")
    print("="*50)
    
    device = "cuda"
    dtype = torch.float16
    B = 4
    H = 32
    D = 128
    
    class MockModule: pass
    module = MockModule()
    
    # 定义测试配置
    configs = [
        # (Task, Q_Len, K_Len, Window_Size)
        ("Prefill Small", 1024, 1024, 1024),   # Full Attention
        ("Prefill Long",  8192, 8192, 8192),   # Full Attention
        ("Prefill Sliding", 8192, 8192, 512),  # Sliding Window 优势场景
        ("Decoding Short", 1, 1024, 512),
        ("Decoding Long",  1, 16384, 512),     # Sliding Window 优势场景
    ]
    
    for name, Q_Len, K_Len, Window in configs:
        print(f"\nBenchmark: {name} (Q={Q_Len}, K={K_Len}, W={Window})")
        
        q = torch.randn(B, H, Q_Len, D, device=device, dtype=dtype)
        k = torch.randn(B, H, K_Len, D, device=device, dtype=dtype)
        v = torch.randn(B, H, K_Len, D, device=device, dtype=dtype)
        w_sizes = torch.full((H,), Window, device=device, dtype=torch.int32)
        setattr(module, ATTR_WIN, w_sizes.tolist())
        
        # Warmup
        for _ in range(5):
            triton_sdpa_attention_forward(module, q, k, v, window_sizes=w_sizes, is_causal=True)
            
        torch.cuda.synchronize()
        start = time.time()
        iters = 50
        for _ in range(iters):
            triton_sdpa_attention_forward(module, q, k, v, window_sizes=w_sizes, is_causal=True)
        torch.cuda.synchronize()
        avg_time = (time.time() - start) / iters * 1000 # ms
        
        print(f"  Triton Custom: {avg_time:.3f} ms")
        
        # 对比 Torch SDPA (注意：Torch SDPA 没有原生的 Variable Sliding Window，
        # 这里的对比是针对 'Full Attention' 的 Torch SDPA，
        # 目的是展示如果用户实际上只需要 Sliding Window，使用你的 Kernel 能比跑全量 Torch SDPA 快多少)
        if Window >= K_Len: 
            # 如果是全量注意力，才公平对比
            torch.cuda.synchronize()
            start = time.time()
            for _ in range(iters):
                F.scaled_dot_product_attention(q, k, v, is_causal=True)
            torch.cuda.synchronize()
            torch_time = (time.time() - start) / iters * 1000
            print(f"  Torch SDPA:    {torch_time:.3f} ms")
            print(f"  Speedup:       {torch_time/avg_time:.2f}x")
        else:
            print("  (Torch SDPA skipped comparison for non-standard sliding window)")

if __name__ == "__main__":
    # 1. 运行单元测试
    unittest.main(argv=['first-arg-is-ignored'], exit=False)
    
    # 2. 运行性能测试
    run_benchmark()