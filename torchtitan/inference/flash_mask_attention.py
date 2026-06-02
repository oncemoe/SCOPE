import torch
import triton
import triton.language as tl

# ==========================================
# Part 1: Decoding Attention Kernel (Sliding Window)
# ==========================================

@triton.jit
def _decoding_kernel_sliding(
    Q, K, V, Window_Size, sm_scale, Out,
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
    
    # 1. 获取当前 Head 的 Window Size
    # Window_Size shape: [H] or [B, H], here assuming [H] shared across batch for simplicity, 
    # or you can pass stride if it varies by batch. Assuming [H] here.
    window_size = tl.load(Window_Size + cur_h)

    q_ptr = Q + cur_b * stride_qb + cur_h * stride_qh
    
    acc = tl.zeros([BLOCK_DMODEL], dtype=tl.float32)
    m_i = -float('inf') 
    l_i = 0.0           
    
    offs_d = tl.arange(0, BLOCK_DMODEL)
    q = tl.load(q_ptr + offs_d * stride_qd)
    
    qk_scale = sm_scale * 1.44269504

    # 2. 优化 Loop Start
    # Decoding 时，Q 永远在 KV_CTX - 1 的位置
    # 有效的 K 范围是 [max(0, KV_CTX - 1 - window_size), KV_CTX]
    # 我们只需要从这个范围开始加载 Block
    curr_pos = KV_CTX - 1
    start_n_min = tl.maximum(0, curr_pos - window_size)
    # 对齐到 BLOCK_N 的边界
    start_n_loop = (start_n_min // BLOCK_N) * BLOCK_N

    for start_n in range(start_n_loop, KV_CTX, BLOCK_N):
        offs_n = start_n + tl.arange(0, BLOCK_N)
        
        # 3. 构造 Mask
        # 既要检查边界 (offs_n < KV_CTX) 
        # 也要检查窗口 (offs_n >= curr_pos - window_size)
        mask_k = (offs_n < KV_CTX) & (offs_n >= (curr_pos - window_size))
        
        k_ptr = K + cur_b * stride_kb + cur_h * stride_kh + \
                offs_n[:, None] * stride_kn + \
                offs_d[None, :] * stride_kd
        
        k = tl.load(k_ptr, mask=mask_k[:, None], other=0.0)
        
        qk = tl.sum(q[None, :] * k, axis=1)
        qk *= qk_scale
        
        # 将 Mask 之外的设为 -inf
        qk = tl.where(mask_k, qk, -float('inf'))
        
        m_curr = tl.max(qk, 0)
        m_new = tl.maximum(m_i, m_curr)
        
        alpha = tl.math.exp2(m_i - m_new)
        p = tl.math.exp2(qk - m_new)
        
        l_curr = tl.sum(p, 0)
        l_new = l_i * alpha + l_curr
        
        v_ptr = V + cur_b * stride_vb + cur_h * stride_vh + \
                offs_n[:, None] * stride_vn + \
                offs_d[None, :] * stride_vd
        v = tl.load(v_ptr, mask=mask_k[:, None], other=0.0)
        
        acc = acc * alpha + tl.sum(p[:, None] * v, axis=0)
        
        m_i = m_new
        l_i = l_new

    if l_i > 0:
        acc = acc / l_i
    
    out_ptr = Out + cur_b * stride_ob + cur_h * stride_oh + offs_d * stride_od
    tl.store(out_ptr, acc.to(Out.dtype.element_ty))


# ==========================================
# Part 2: Chunked Prefill Attention Kernel (Sliding Window)
# ==========================================

@triton.jit
def _prefill_kernel_sliding(
    Q, K, V, Window_Size, sm_scale, Out,
    stride_qb, stride_qh, stride_qm, stride_qd,
    stride_kb, stride_kh, stride_kn, stride_kd,
    stride_vb, stride_vh, stride_vn, stride_vd,
    stride_ob, stride_oh, stride_om, stride_od,
    H, N_CTX, CACHE_LEN, # CACHE_LEN = K_len - Q_len
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_DMODEL: tl.constexpr,
    IS_CAUSAL: tl.constexpr
):
    start_m = tl.program_id(0)
    off_bh = tl.program_id(1)
    off_b = off_bh // H
    off_h = off_bh % H

    # 获取当前头的 window size
    window_size = tl.load(Window_Size + off_h)

    offs_m = start_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = tl.arange(0, BLOCK_N)
    offs_d = tl.arange(0, BLOCK_DMODEL)

    Q_base = Q + off_b * stride_qb + off_h * stride_qh
    K_base = K + off_b * stride_kb + off_h * stride_kh
    V_base = V + off_b * stride_vb + off_h * stride_vh
    O_base = Out + off_b * stride_ob + off_h * stride_oh

    # 1. 计算 Q 的绝对位置 (Global Position)
    # Q 是一个 Chunk，它在全局 Context 中的起始位置是 CACHE_LEN
    global_m_idx = offs_m + CACHE_LEN
    
    # 边界检查：Q 的真实长度是 N_CTX - CACHE_LEN
    # 但在这里我们传入的 grid 是基于 Q_Len 的，所以 mask 判断用 offs_m < Q_Len 即可
    # 为了方便，我们在外部传入了 Q_Len (通过 triton grid 计算的)，这里用 N_CTX - CACHE_LEN 来表示 Q_Len
    Q_Len = N_CTX - CACHE_LEN
    q_ptrs = Q_base + offs_m[:, None] * stride_qm + offs_d[None, :] * stride_qd
    q = tl.load(q_ptrs, mask=offs_m[:, None] < Q_Len, other=0.0)

    m_i = tl.zeros([BLOCK_M], dtype=tl.float32) - float("inf")
    l_i = tl.zeros([BLOCK_M], dtype=tl.float32)
    acc = tl.zeros([BLOCK_M, BLOCK_DMODEL], dtype=tl.float32)
    
    qk_scale = sm_scale * 1.44269504

    # 2. 动态计算 Loop 的范围 (核心优化)
    # 对于当前的 Q Block (start_m * BLOCK_M 到 +BLOCK_M)
    # 最早的一个 token 的绝对位置是: min_global_m = start_m * BLOCK_M + CACHE_LEN
    # 它能看到的最小 K index 是: min_global_m - window_size
    # 因此，K Loop 不需要从 0 开始，而是从 max(0, min_global_m - window_size) 开始
    
    min_global_m = start_m * BLOCK_M + CACHE_LEN
    # 确保不为负
    loop_start_n = tl.maximum(0, min_global_m - window_size)
    # 对齐 Block
    loop_start_n = (loop_start_n // BLOCK_N) * BLOCK_N
    
    loop_end_n = N_CTX
    if IS_CAUSAL:
        # Causal limit: max K index is the last token in this Q block
        max_global_m = (start_m + 1) * BLOCK_M + CACHE_LEN
        loop_end_n = tl.minimum(max_global_m, N_CTX)

    for start_n in range(loop_start_n, loop_end_n, BLOCK_N):
        start_n = tl.multiple_of(start_n, BLOCK_N)
        
        k_ptrs = K_base + (start_n + offs_n[None, :]) * stride_kn + offs_d[:, None] * stride_kd
        k = tl.load(k_ptrs, mask=(start_n + offs_n[None, :]) < N_CTX, other=0.0)
        
        qk = tl.dot(q, k)
        
        # 3. 双重掩码：Causal + Sliding Window
        # K 的绝对位置就是 start_n + offs_n
        global_n_idx = start_n + offs_n[None, :] # [1, BLOCK_N]
        global_m_idx_col = global_m_idx[:, None] # [BLOCK_M, 1]

        if IS_CAUSAL:
            # Causal: K_idx <= Q_idx
            # Sliding: K_idx >= Q_idx - window_size
            mask = (global_n_idx <= global_m_idx_col) & \
                   (global_n_idx >= (global_m_idx_col - window_size))
            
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
    tl.store(o_ptrs, acc.to(Out.dtype.element_ty), mask=offs_m[:, None] < Q_Len)

# ==========================================
# Part 3: Python Wrappers
# ==========================================

def decoding_flash_attention_sliding(query, key, value, window_sizes, sm_scale=None):
    # query: [B, H, 1, D]
    B, H, Q_Len, D = query.shape
    N = key.shape[2]
    
    # 确保 window_sizes 是 Tensor 且在 GPU 上
    if isinstance(window_sizes, list):
        window_sizes = torch.tensor(window_sizes, device=query.device, dtype=torch.int32)
    assert window_sizes.shape[0] == H
    
    if sm_scale is None: sm_scale = 1.0 / (D ** 0.5)
    output = torch.empty_like(query)
    
    BLOCK_N = 128 if D <= 128 else 64
    BLOCK_DMODEL = triton.next_power_of_2(D)
    
    grid = (B * H, )
    _decoding_kernel_sliding[grid](
        query, key, value, window_sizes, sm_scale, output,
        query.stride(0), query.stride(1), query.stride(3),
        key.stride(0), key.stride(1), key.stride(2), key.stride(3),
        value.stride(0), value.stride(1), value.stride(2), value.stride(3),
        output.stride(0), output.stride(1), output.stride(3),
        H=H, KV_CTX=N,
        BLOCK_DMODEL=BLOCK_DMODEL, BLOCK_N=BLOCK_N, num_warps=4,
    )
    return output

def prefill_flash_attention_sliding(query, key, value, window_sizes, sm_scale=None, is_causal=True):
    # query: [B, H, Q_Len, D] (Chunk)
    # key:   [B, H, K_Len, D] (Total)
    B, H, Q_Len, D = query.shape
    K_Len = key.shape[2]
    
    # 计算 Cache Offset
    # 如果 Q 是整个序列的开始，CACHE_LEN = 0
    # 如果 Q 是后续 Chunk，CACHE_LEN = Past_KV_Len
    # 这里的假设是：K 包含了当前 Chunk 的 Key，所以 K_Len = Past + Q_Len
    # 所以 Cache_Len = K_Len - Q_Len
    CACHE_LEN = K_Len - Q_Len
    assert CACHE_LEN >= 0, "Key length must be >= Query length (Chunked Inference)"

    if isinstance(window_sizes, list):
        window_sizes = torch.tensor(window_sizes, device=query.device, dtype=torch.int32)
    assert window_sizes.shape[0] == H

    if sm_scale is None: sm_scale = 1.0 / (D ** 0.5)
    output = torch.empty_like(query)
    
    BLOCK_M = 128
    BLOCK_N = 64
    BLOCK_DMODEL = triton.next_power_of_2(D)
    num_warps = 4 if D <= 64 else 8

    # Grid 只需要覆盖 Q_Len
    grid = (triton.cdiv(Q_Len, BLOCK_M), B * H)
    
    _prefill_kernel_sliding[grid](
        query, key, value, window_sizes, sm_scale, output,
        query.stride(0), query.stride(1), query.stride(2), query.stride(3),
        key.stride(0), key.stride(1), key.stride(2), key.stride(3),
        value.stride(0), value.stride(1), value.stride(2), value.stride(3),
        output.stride(0), output.stride(1), output.stride(2), output.stride(3),
        H=H, N_CTX=K_Len, CACHE_LEN=CACHE_LEN,
        BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N, BLOCK_DMODEL=BLOCK_DMODEL,
        IS_CAUSAL=is_causal, num_warps=num_warps, num_stages=2
    )
    return output
