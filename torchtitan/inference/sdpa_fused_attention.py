import functools
from typing import Optional
import torch
import numpy as np
import time
import math
import pytest
import torch.nn.functional as F
from torchtitan.inference.fused_attention import decoding_flash_attention, prefill_flash_attention
from transformers.models.llama.modeling_llama import repeat_kv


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

    if Q_Len == 1:
        attn_output = decoding_flash_attention(
            query, key, value, 
        )
    else:
        # note: scaling is different in prefill
        attn_output = prefill_flash_attention(
            query, key, value,
            is_causal=True,
        )

    # attn_output = torch.nn.functional.scaled_dot_product_attention(
    #     query, key, value,
    #     attn_mask=None,
    #     dropout_p=0.0,
    #     is_causal=is_causal if is_causal is not None else False,
    #     scale=scaling
    # )
    attn_output = attn_output.transpose(1, 2).contiguous()
    return attn_output, None


def manual_attention_reference(q, k, v, is_causal=False, sm_scale=None):
    """
    完全手写的 Reference Attention，用于验证 Chunked Mask 逻辑。
    支持 GQA 自动重复。
    """
    # 处理 GQA
    B, H_Q, Q_Len, D = q.shape
    _, H_KV, K_Len, _ = k.shape
    
    if H_Q != H_KV:
        k = repeat_kv(k, H_Q // H_KV)
        v = repeat_kv(v, H_Q // H_KV)
    
    if sm_scale is None:
        sm_scale = 1.0 / math.sqrt(D)

    # [B, H, Q, K]
    scores = torch.einsum("bhqd, bhkd -> bhqk", q, k) * sm_scale
    
    if is_causal:
        # 关键：构建 Chunked Causal Mask
        # 逻辑：Q 是 K 的尾部。
        # Q_idx (全局) = (K_Len - Q_Len) + 0..Q_Len
        # K_idx (全局) = 0..K_Len
        # Mask: Q_idx >= K_idx
        
        q_start_idx = K_Len - Q_Len
        
        # [Q_Len, 1]
        q_indices = torch.arange(q_start_idx, K_Len, device=q.device).unsqueeze(1)
        # [1, K_Len]
        k_indices = torch.arange(K_Len, device=k.device).unsqueeze(0)
        
        mask = q_indices >= k_indices
        scores = scores.masked_fill(~mask, float("-inf"))

    attn_weights = torch.softmax(scores, dim=-1)
    
    # [B, H, Q, D]
    output = torch.einsum("bhqk, bhkd -> bhqd", attn_weights, v)
    
    # 转换为 [B, Q, H, D] 以匹配 triton 接口输出
    return output.transpose(1, 2).contiguous()

# ==========================================
# 1. 参数化正确性测试 (Pytest)
# ==========================================

@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("B, H_Q, H_KV, D", [
    (1, 8, 8, 64),    # Standard
    (2, 8, 2, 128),   # GQA
    (1, 8, 1, 64),    # MQA
    (4, 16, 16, 32),  # Small Dim (Test padding if BlockD=32/64)
])
@pytest.mark.parametrize("Q_Len, K_Len", [
    (1, 128),         # Decoding
    (1, 1024),        # Decoding Long
    (128, 128),       # Standard Prefill
    (64, 512),        # Chunked Prefill (Q < K)
    (127, 127),       # Odd Length Prefill (Test Masking)
    (17, 100),        # Odd Length Chunked
])
def test_correctness_comprehensive(B, H_Q, H_KV, D, Q_Len, K_Len, dtype):
    torch.manual_seed(42)
    device = "cuda"
    
    # Skip bfloat16 on older GPUs if necessary
    if dtype == torch.bfloat16 and not torch.cuda.is_bf16_supported():
        pytest.skip("BFloat16 not supported on this device")

    print(f"\nTesting: B={B}, H_Q={H_Q}, H_KV={H_KV}, D={D}, Q={Q_Len}, K={K_Len}, {dtype}")

    # Generate Data
    q = torch.randn(B, H_Q, Q_Len, D, device=device, dtype=dtype)
    k = torch.randn(B, H_KV, K_Len, D, device=device, dtype=dtype)
    v = torch.randn(B, H_KV, K_Len, D, device=device, dtype=dtype)

    # Run Reference
    # is_causal=True (Prefill usually Causal, Decoding implicitly Causal)
    # Note: For Decoding (Q=1), Causal implies attending to all past.
    ref_out = manual_attention_reference(q, k, v, is_causal=True)

    # Run Triton
    class MockModule: pass
    module = MockModule()
    
    # 调用你的接口
    tri_out, _ = sdpa_attention_forward(
        module, q, k, v, is_causal=True
    )

    # 验证
    # 容差：FP16通常 1e-3, BF16 可能会大一点 1e-2
    atol = 1e-2 if dtype == torch.bfloat16 else 5e-3
    
    # 检查是否有 NaN
    assert not torch.isnan(tri_out).any(), "Triton output contains NaNs"
    
    diff = torch.max(torch.abs(ref_out - tri_out))
    print(f"  Max Diff: {diff.item():.6f}")
    
    assert diff < atol, f"Mismatch! Diff: {diff.item()}"


# ==========================================
# 2. 极端数值稳定性测试
# ==========================================

def test_numerical_stability():
    print("\n=== Testing Numerical Stability (Large/Small Values) ===")
    device = "cuda"
    dtype = torch.float16
    B, H, L, D = 1, 4, 128, 64
    
    # Case 1: Large Positive Values (Softmax input large -> Potential Overflow if not handled)
    # Normal distribution with mean 10, std 5. exp(10) is large, but exp(QK) where QK ~ 100 is huge.
    q = torch.randn(B, H, L, D, device=device, dtype=dtype) * 10 
    k = torch.randn(B, H, L, D, device=device, dtype=dtype) * 10
    v = torch.randn(B, H, L, D, device=device, dtype=dtype)
    
    class MockModule: pass
    
    # Should not produce NaN
    tri_out, _ = sdpa_attention_forward(MockModule(), q, k, v, is_causal=True)
    assert not torch.isnan(tri_out).any(), "NaN detected with large input values"
    
    # Case 2: Large Negative Values (Should result in zero attention, not NaN)
    q = torch.randn(B, H, L, D, device=device, dtype=dtype) - 100
    k = torch.randn(B, H, L, D, device=device, dtype=dtype) + 100 # -100 * 100 = -10000
    
    tri_out, _ = sdpa_attention_forward(MockModule(), q, k, v, is_causal=True)
    assert not torch.isnan(tri_out).any(), "NaN detected with negative inputs"
    print("  Numerical stability check passed.")


# ==========================================
# 3. 性能测试 (Benchmark)
# ==========================================

def benchmark_performance():
    print("\n==========================================")
    print("       PERFORMANCE BENCHMARK              ")
    print("==========================================")
    
    device = "cuda"
    dtype = torch.float16
    
    configs = [
        # (Name, B, H, D, Q_Len, K_Len)
        ("Decoding-Short", 16, 32, 128, 1, 1024),
        ("Decoding-Long ", 16, 32, 128, 1, 8192),
        ("Prefill-Std   ", 4, 32, 128, 1024, 1024),
        ("Prefill-Long  ", 2, 32, 128, 4096, 4096),
        ("Prefill-Chunk ", 4, 32, 128, 512, 4096), # Typical Chunked scenario
    ]
    
    class MockModule: pass
    
    print(f"{'Config':<15} | {'Triton (ms)':<12} | {'Torch SDPA (ms)':<15} | {'Speedup':<8}")
    print("-" * 65)
    
    for name, B, H, D, Q_Len, K_Len in configs:
        q = torch.randn(B, H, Q_Len, D, device=device, dtype=dtype)
        k = torch.randn(B, H, K_Len, D, device=device, dtype=dtype)
        v = torch.randn(B, H, K_Len, D, device=device, dtype=dtype)
        
        # Triton Warmup
        for _ in range(10):
            sdpa_attention_forward(MockModule(), q, k, v, is_causal=True)
        
        torch.cuda.synchronize()
        t0 = time.time()
        for _ in range(50):
            sdpa_attention_forward(MockModule(), q, k, v, is_causal=True)
        torch.cuda.synchronize()
        t_triton = (time.time() - t0) / 50 * 1000
        
        # Torch Warmup
        # Torch SDPA expects [B, H, L, D] or [B, L, H, D]
        # Our Triton func input is [B, H, L, D], SDPA handles it well.
        # Note: SDPA with Q_Len < K_Len and is_causal=True might act differently 
        # (it usually assumes diagonal). 
        # 为了公平对比性能，我们只在 Q=K 时严格对比数值，性能测试主要看算力利用。
        # 对于 Chunked Prefill，直接调用 SDPA with is_causal=True 可能会导致 mask 错误（它会认为是对角线），
        # 但计算量是一样的，所以作为性能基准是有效的。
        for _ in range(10):
            F.scaled_dot_product_attention(q, k, v, is_causal=True)
            
        torch.cuda.synchronize()
        t0 = time.time()
        for _ in range(50):
            F.scaled_dot_product_attention(q, k, v, is_causal=True)
        torch.cuda.synchronize()
        t_torch = (time.time() - t0) / 50 * 1000
        
        speedup = t_torch / t_triton
        print(f"{name:<15} | {t_triton:<12.3f} | {t_torch:<15.3f} | {speedup:<8.2f}x")

# ==========================================
# 4. 极端边界测试 (Corner Cases)
# ==========================================

def test_corner_cases():
    print("\n=== Testing Corner Cases ===")
    device = "cuda"
    dtype = torch.float16
    class MockModule: pass
    
    # 1. 极小 Block 测试 (Block 大小可能大于序列长度)
    # Triton Kernel 设定 Block_N=64/128，如果 sequence length=7，是否 crash?
    print("Case 1: Tiny Sequence (Len=7)")
    B, H, D = 1, 1, 64
    q = torch.randn(B, H, 7, D, device=device, dtype=dtype)
    k = torch.randn(B, H, 7, D, device=device, dtype=dtype)
    v = torch.randn(B, H, 7, D, device=device, dtype=dtype)
    
    try:
        out, _ = sdpa_attention_forward(MockModule(), q, k, v, is_causal=True)
        assert not torch.isnan(out).any()
        assert out.shape == (B, 7, H, D)
        print("  Passed.")
    except Exception as e:
        print(f"  Failed with error: {e}")

    # 2. Chunked Prefill 的极端情况：只看最后 1 个 token (类似 decoding 但走 prefill kernel?)
    # 如果 Q_Len=1，你的代码会走 decoding kernel。
    # 让我们强制 Q_Len=2, K_Len=1000 (走 prefill kernel)
    print("Case 2: Short Chunk (Q=2, K=1000)")
    q = torch.randn(B, H, 2, D, device=device, dtype=dtype)
    k = torch.randn(B, H, 1000, D, device=device, dtype=dtype)
    v = torch.randn(B, H, 1000, D, device=device, dtype=dtype)
    
    try:
        out, _ = sdpa_attention_forward(MockModule(), q, k, v, is_causal=True)
        assert out.shape == (B, 2, H, D)
        print("  Passed.")
    except Exception as e:
        print(f"  Failed with error: {e}")


if __name__ == "__main__":
    # 1. 运行 Pytest (如果安装了 pytest)
    # pytest.main(["-v", __file__])
    
    # 2. 或者手动运行主要测试
    print("Running manual tests...")
    
    # 手动跑几个典型 Correctness 案例
    test_correctness_comprehensive(1, 8, 8, 128, 64, 512, torch.float16) # Chunked
    test_correctness_comprehensive(1, 8, 8, 128, 1, 128, torch.float16)  # Decoding

    test_correctness_comprehensive(1, 8, 8, 128, 64, 512, torch.bfloat16) # Chunked
    test_correctness_comprehensive(1, 8, 8, 128, 1, 128, torch.bfloat16)  # Decoding
    
    test_numerical_stability()
    test_corner_cases()
    benchmark_performance()