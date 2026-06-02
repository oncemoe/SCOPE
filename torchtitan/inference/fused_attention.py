import torch
import triton
import triton.language as tl

# ==========================================
# Part 1: Decoding Attention Kernel (Q_Len=1)
# ==========================================

@triton.jit
def _decoding_kernel(
    Q, K, V, sm_scale, Out,
    stride_qb, stride_qh, stride_qd,
    stride_kb, stride_kh, stride_kn, stride_kd,
    stride_vb, stride_vh, stride_vn, stride_vd,
    stride_ob, stride_oh, stride_od,
    H, KV_CTX,
    BLOCK_DMODEL: tl.constexpr,
    BLOCK_N: tl.constexpr
):
    pid = tl.program_id(0)
    cur_b = pid // H
    cur_h = pid % H
    
    q_ptr = Q + cur_b * stride_qb + cur_h * stride_qh
    
    acc = tl.zeros([BLOCK_DMODEL], dtype=tl.float32)
    m_i = -float('inf') 
    l_i = 0.0           
    
    offs_d = tl.arange(0, BLOCK_DMODEL)
    q = tl.load(q_ptr + offs_d * stride_qd)
    
    # 关键修正：计算 log2(e) 系数，因为下面用了 exp2
    qk_scale = sm_scale * 1.44269504

    for start_n in range(0, KV_CTX, BLOCK_N):
        offs_n = start_n + tl.arange(0, BLOCK_N)
        mask_k = offs_n < KV_CTX
        
        k_ptr = K + cur_b * stride_kb + cur_h * stride_kh + \
                offs_n[:, None] * stride_kn + \
                offs_d[None, :] * stride_kd
        
        k = tl.load(k_ptr, mask=mask_k[:, None], other=0.0)
        
        qk = tl.sum(q[None, :] * k, axis=1)
        
        # 修正点：乘上 qk_scale (包含 scale 和 log2e)
        qk *= qk_scale
        
        qk = tl.where(mask_k, qk, -float('inf'))
        
        m_curr = tl.max(qk, 0)
        
        # 数值稳定更新逻辑
        m_new = tl.maximum(m_i, m_curr)
        
        # alpha = 2^(m_i - m_new)
        alpha = tl.math.exp2(m_i - m_new)
        
        # p = 2^(qk - m_new)
        p = tl.math.exp2(qk - m_new)
        
        l_curr = tl.sum(p, 0)
        l_new = l_i * alpha + l_curr
        
        # Update acc
        v_ptr = V + cur_b * stride_vb + cur_h * stride_vh + \
                offs_n[:, None] * stride_vn + \
                offs_d[None, :] * stride_vd
        v = tl.load(v_ptr, mask=mask_k[:, None], other=0.0)
        
        acc = acc * alpha + tl.sum(p[:, None] * v, axis=0)
        
        m_i = m_new
        l_i = l_new

    # Finalize
    if l_i > 0:
        acc = acc / l_i
    
    out_ptr = Out + cur_b * stride_ob + cur_h * stride_oh + offs_d * stride_od
    tl.store(out_ptr, acc.to(Out.dtype.element_ty))


# ==========================================
# Part 2: Chunked Prefill Attention Kernel
# ==========================================

@triton.jit
def _prefill_kernel(
    Q, K, V, sm_scale, Out,
    stride_qb, stride_qh, stride_qm, stride_qd,
    stride_kb, stride_kh, stride_kn, stride_kd,
    stride_vb, stride_vh, stride_vn, stride_vd,
    stride_ob, stride_oh, stride_om, stride_od,
    H, 
    N_CTX, # Total length of K/V
    Q_LEN, # Length of current Q Chunk
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_DMODEL: tl.constexpr,
    IS_CAUSAL: tl.constexpr
):
    start_m = tl.program_id(0)
    off_bh = tl.program_id(1)
    off_b = off_bh // H
    off_h = off_bh % H

    offs_m = start_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = tl.arange(0, BLOCK_N)
    offs_d = tl.arange(0, BLOCK_DMODEL)

    Q_base = Q + off_b * stride_qb + off_h * stride_qh
    K_base = K + off_b * stride_kb + off_h * stride_kh
    V_base = V + off_b * stride_vb + off_h * stride_vh
    O_base = Out + off_b * stride_ob + off_h * stride_oh

    # Q 也是有边界的，不能超过 Q_LEN
    q_ptrs = Q_base + offs_m[:, None] * stride_qm + offs_d[None, :] * stride_qd
    q = tl.load(q_ptrs, mask=offs_m[:, None] < Q_LEN, other=0.0)

    m_i = tl.zeros([BLOCK_M], dtype=tl.float32) - float("inf")
    l_i = tl.zeros([BLOCK_M], dtype=tl.float32)
    acc = tl.zeros([BLOCK_M, BLOCK_DMODEL], dtype=tl.float32)
    
    qk_scale = sm_scale * 1.44269504

    # --- 关键逻辑修改开始 ---
    # 计算 Q 在全局序列中的起始偏移量
    # 假设 Q 是接在 K 的末尾的 (N_CTX - Q_LEN) 位置开始
    # 如果 Q_LEN == N_CTX (标准情况), q_start_global_idx 为 0
    q_start_global_idx = N_CTX - Q_LEN
    
    # 当前 Block 中每一行 Q 对应的全局 Index
    cur_global_m = q_start_global_idx + offs_m # [BLOCK_M]

    # 确定 K 的循环边界
    end_n = N_CTX
    if IS_CAUSAL:
        # 我们只需要遍历到当前 Q Block 对应的最大全局位置
        # 也就是 q_start_global_idx + (start_m + 1) * BLOCK_M
        # 但必须限制在 N_CTX 范围内
        max_global_m = q_start_global_idx + (start_m + 1) * BLOCK_M
        end_n = min(max_global_m, N_CTX)
    # --- 关键逻辑修改结束 ---

    for start_n in range(0, end_n, BLOCK_N):
        start_n = tl.multiple_of(start_n, BLOCK_N)
        
        k_ptrs = K_base + (start_n + offs_n[None, :]) * stride_kn + offs_d[:, None] * stride_kd
        k = tl.load(k_ptrs, mask=(start_n + offs_n[None, :]) < N_CTX, other=0.0)
        
        qk = tl.dot(q, k)
        
        if IS_CAUSAL:
            # Mask 条件: Global_Q_Idx >= Global_K_Idx
            # cur_global_m[:, None] 对应行 (Q)
            # (start_n + offs_n[None, :]) 对应列 (K)
            mask = cur_global_m[:, None] >= (start_n + offs_n[None, :])
            qk = tl.where(mask, qk, float("-inf"))
        
        qk *= qk_scale
        
        m_curr = tl.max(qk, 1)
        m_new = tl.maximum(m_i, m_curr)
        
        alpha = tl.where(m_i == float("-inf"), 1.0, tl.math.exp2(m_i - m_new))
        acc = acc * alpha[:, None]
        
        p = tl.math.exp2(qk - m_new[:, None])
        p = tl.where(m_new[:, None] == float("-inf"), 0.0, p)
        
        l_curr = tl.sum(p, 1)
        
        v_ptrs = V_base + (start_n + offs_n[:, None]) * stride_vn + offs_d[None, :] * stride_vd
        v = tl.load(v_ptrs, mask=(start_n + offs_n[:, None]) < N_CTX, other=0.0)
        
        p = p.to(v.dtype)
        acc += tl.dot(p, v)
        
        l_i = l_i * alpha + l_curr
        m_i = m_new

    acc = tl.where(l_i[:, None] > 0.0, acc / l_i[:, None], 0.0)
    
    o_ptrs = O_base + offs_m[:, None] * stride_om + offs_d[None, :] * stride_od
    tl.store(o_ptrs, acc.to(Out.dtype.element_ty), mask=offs_m[:, None] < Q_LEN)

# ==========================================
# Part 3: Python Wrappers
# ==========================================

def decoding_flash_attention(query, key, value, sm_scale=None):
    B, H, Q_Len, D = query.shape
    assert Q_Len == 1
    N = key.shape[2]
    if sm_scale is None: sm_scale = 1.0 / (D ** 0.5)
    output = torch.empty_like(query)
    BLOCK_N = 128 if D <= 128 else 64
    BLOCK_DMODEL = triton.next_power_of_2(D)
    
    grid = (B * H, )
    _decoding_kernel[grid](
        query, key, value, sm_scale, output,
        query.stride(0), query.stride(1), query.stride(3),
        key.stride(0), key.stride(1), key.stride(2), key.stride(3),
        value.stride(0), value.stride(1), value.stride(2), value.stride(3),
        output.stride(0), output.stride(1), output.stride(3),
        H=H, KV_CTX=N,
        BLOCK_DMODEL=BLOCK_DMODEL, BLOCK_N=BLOCK_N, num_warps=4,
    )
    return output

def prefill_flash_attention(query, key, value, sm_scale=None, is_causal=False):
    # query: [B, H, M, D]  (M <= N)
    # key:   [B, H, N, D]
    B, H, M, D = query.shape
    N = key.shape[2]
    
    # 简单的断言
    assert M <= N, f"Query length {M} cannot be larger than Key length {N}"

    if sm_scale is None: sm_scale = 1.0 / (D ** 0.5)
    output = torch.empty_like(query)
    
    BLOCK_M = 128
    BLOCK_N = 64
    BLOCK_DMODEL = triton.next_power_of_2(D)
    num_warps = 4 if D <= 64 else 8

    grid = (triton.cdiv(M, BLOCK_M), B * H)
    
    _prefill_kernel[grid](
        query, key, value, sm_scale, output,
        query.stride(0), query.stride(1), query.stride(2), query.stride(3),
        key.stride(0), key.stride(1), key.stride(2), key.stride(3),
        value.stride(0), value.stride(1), value.stride(2), value.stride(3),
        output.stride(0), output.stride(1), output.stride(2), output.stride(3),
        H=H, 
        N_CTX=N, # K 的总长度
        Q_LEN=M, # Q 的当前长度
        BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N, BLOCK_DMODEL=BLOCK_DMODEL,
        IS_CAUSAL=is_causal, num_warps=num_warps, num_stages=2
    )
    return output
