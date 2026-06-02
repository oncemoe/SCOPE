import torch
import functools
from torch import nn
import time

from transformers import AutoModelForCausalLM, AutoTokenizer
from transformers.utils import TransformersKwargs
from typing import Optional, Tuple, Callable, Unpack
import torch.nn.functional as F

import transformers.models.llama.modeling_llama as modeling_llama
import transformers.models.qwen3.modeling_qwen3 as modeling_qwen

from transformers.models.llama.modeling_llama import repeat_kv
from torchtitan.inference.sdpa_mask_attention import _get_sliding_windows, triton_sdpa_attention_forward
from torchtitan.inference.sdpa_fused_attention import sdpa_attention_forward # for comparison with sliding window version
from torchtitan.models.mask import (
    fibonacci_sequence,
    power_of_two_sequence,
    power_within_max_sequence
)
import argparse
from torchtitan.inference.sdpa_mask_attention import ATTR_WIN, ATTR_SCALE, ATTR_SSM, ATTR_DYN_SCOPE


def llama_apply_nope():
    def nope_apply_rotary_pos_emb(q, k, cos, sin, position_ids=None, unsqueeze_dim=1):
        return q, k
    modeling_llama.apply_rotary_pos_emb = nope_apply_rotary_pos_emb
    

def qwen_apply_nope():
    def nope_apply_rotary_pos_emb(q, k, cos, sin):
        return q, k
    modeling_qwen.apply_rotary_pos_emb = nope_apply_rotary_pos_emb


def llama_apply_sinusoidal():
    from torchtitan.inference.sinusoidal import LlamaModel
    llama_apply_nope()
    modeling_llama.LlamaModel = LlamaModel


def qwen_apply_sinusoidal():
    from torchtitan.inference.sinusoidal import Qwen3Model
    qwen_apply_nope()
    modeling_qwen.Qwen3Model = Qwen3Model

def rope_eager_attention(
    module: nn.Module,
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    attention_mask: Optional[torch.Tensor],
    scaling: float,
    dropout: float = 0.0,
    **kwargs: Unpack[TransformersKwargs],
):
    B, H, Q_Len, D = query.shape
    KV_Len = key.shape[2]
    
    key_states = repeat_kv(key, module.num_key_value_groups)
    value_states = repeat_kv(value, module.num_key_value_groups)

    # https://arxiv.org/pdf/2501.19399
    # scale query is faster in decoding phase (only for causal attention)
    # maybe we can scale both query and key to get better numerical stability
    if hasattr(module, "use_softmax_scales") and module.use_softmax_scales:
        position_ids = torch.arange(KV_Len, device=query.device).view(1, 1, -1, 1) + 1 # [1, 1, KV_Len, 1]
        log_scale = torch.log2(position_ids.float()).sqrt().to(torch.bfloat16)
        if Q_Len == 1:
            log_scale = log_scale[:, :, -1:, :]  # [1, 1, 1, 1]
        query = query * log_scale
    
    attn_weights = torch.einsum("bhqd, bhkd -> bhqk", query.float(), key_states.float()) * scaling
    row_idx = torch.arange(KV_Len - Q_Len, KV_Len, device=query.device)[:, None] # [Q, 1]
    col_idx = torch.arange(KV_Len, device=query.device)[None, :]   
    diff = row_idx - col_idx # [Q, KV]
    attn_weights.masked_fill_(diff < 0, float('-inf'))
    
    attn_weights = nn.functional.softmax(attn_weights, dim=-1, dtype=torch.float32)
    attn_output = torch.matmul(attn_weights, value_states.float()).to(query.dtype)
    attn_output = attn_output.transpose(1, 2).contiguous()

    return attn_output, attn_weights


def scope_eager_attention(
    module: nn.Module,
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    attention_mask: Optional[torch.Tensor],
    scaling: float,
    dropout: float = 0.0,
    **kwargs: Unpack[TransformersKwargs],
):
    B, H, Q_Len, D = query.shape
    KV_Len = key.shape[2]
    
    key_states = repeat_kv(key, module.num_key_value_groups)
    value_states = repeat_kv(value, module.num_key_value_groups)
    
    window_sizes = module.window_size_per_head if hasattr(module, 'window_size_per_head') else power_within_max_sequence(H, 1024)
    window_sizes = torch.tensor(window_sizes, device=query.device, dtype=torch.int32)
    # Adjust window sizes based on current sequence length
    cur_window_sizes = _get_sliding_windows(H, KV_Len, query.device)
    window_sizes = torch.maximum(window_sizes, cur_window_sizes).view(1, H, 1, 1)
    
    # https://arxiv.org/pdf/2501.19399
    # scale query is faster in decoding phase (only for causal attention)
    # maybe we can scale both query and key to get better numerical stability
    if hasattr(module, "use_softmax_scales") and module.use_softmax_scales:
        indices = torch.arange(KV_Len, device=query.device).view(1, 1, -1, 1) + 1 # [1, 1, KV_Len, 1]
        win = window_sizes.view(1, -1, 1, 1) # [1, NumHeads, 1, 1]
        position_ids = torch.minimum(indices, win)  # [1, NumHeads, KV_Len, 1]
        log_scale = torch.log2(position_ids.float()).sqrt().to(torch.bfloat16)
        if Q_Len == 1:
            log_scale = log_scale[:, :, -1:, :]  # [1, NumHeads, 1, 1]
        # print(log_scale.shape, log_scale.flatten())
        query = query * log_scale
    
    attn_weights = torch.einsum("bhqd, bhkd -> bhqk", query.float(), key_states.float()) * scaling
    row_idx = torch.arange(KV_Len - Q_Len, KV_Len, device=query.device)[:, None] # [Q, 1]
    col_idx = torch.arange(KV_Len, device=query.device)[None, :]   
    diff = row_idx - col_idx # [Q, KV]
    attn_weights.masked_fill_(diff < 0, float('-inf'))
    attn_weights.masked_fill_(diff.view(1, 1, Q_Len, KV_Len) > window_sizes, float('-inf'))
    
    attn_weights = nn.functional.softmax(attn_weights, dim=-1, dtype=torch.float32)
    attn_output = torch.matmul(attn_weights, value_states.float()).to(query.dtype)
    attn_output = attn_output.transpose(1, 2).contiguous()

    return attn_output, attn_weights

# flex attention need long compile for varying inference lenth...
# flash attention implementation may refer to flash-bias...
# anyway, eager attention is enough
def alibi_eager_attention(
    module: nn.Module,
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    attention_mask: Optional[torch.Tensor],
    scaling: float,
    dropout: float = 0.0,
    **kwargs: Unpack[TransformersKwargs],
):
    B, H, Q_Len, D = query.shape
    KV_Len = key.shape[2]
    
    key_states = repeat_kv(key, module.num_key_value_groups)
    value_states = repeat_kv(value, module.num_key_value_groups)
    
    attn_weights = torch.einsum("bhqd, bhkd -> bhqk", query.float(), key_states.float()) * scaling
    row_idx = torch.arange(KV_Len - Q_Len, KV_Len, device=query.device)[:, None] # [Q, 1]
    col_idx = torch.arange(KV_Len, device=query.device)[None, :]   

    exponents = torch.arange(1, H + 1, device=query.device, dtype=torch.float32) * (-8.0 / H)
    slope = torch.pow(2.0, exponents).unsqueeze(-1).unsqueeze(-1)
    bias = (col_idx - row_idx) * slope
    attn_weights = attn_weights + bias.unsqueeze(0).to(attn_weights)

    diff = row_idx - col_idx # [Q, KV]
    attn_weights.masked_fill_(diff < 0, float('-inf'))
    
    attn_weights = nn.functional.softmax(attn_weights, dim=-1, dtype=torch.float32)
    attn_output = torch.matmul(attn_weights, value_states.float()).to(query.dtype)
    attn_output = attn_output.transpose(1, 2).contiguous()

    return attn_output, attn_weights





def llama_apply_scope_eager():
    llama_apply_nope()
    modeling_llama.eager_attention_forward = scope_eager_attention


def qwen_apply_scope_eager():
    qwen_apply_nope()
    modeling_qwen.eager_attention_forward = scope_eager_attention


def llama_apply_alibi_eager():
    llama_apply_nope()
    modeling_llama.eager_attention_forward = alibi_eager_attention


def qwen_apply_alibi_eager():
    qwen_apply_nope()
    modeling_qwen.eager_attention_forward = alibi_eager_attention


def llama_apply_rope_eager():
    modeling_llama.eager_attention_forward = rope_eager_attention

    
def qwen_apply_rope_eager():
    modeling_qwen.eager_attention_forward = rope_eager_attention


def llama_apply_scope_sdpa():
    llama_apply_nope()
    modeling_llama.ALL_ATTENTION_FUNCTIONS["sdpa"] = triton_sdpa_attention_forward

def llama_apply_mistral_sdpa():
    modeling_llama.ALL_ATTENTION_FUNCTIONS["sdpa"] = triton_sdpa_attention_forward

def qwen_apply_scope_sdpa():
    qwen_apply_nope()
    modeling_qwen.ALL_ATTENTION_FUNCTIONS["sdpa"] = triton_sdpa_attention_forward


def llama_apply_rope_sdpa():
    modeling_llama.ALL_ATTENTION_FUNCTIONS["sdpa"] = triton_sdpa_attention_forward


def qwen_apply_rope_sdpa():
    modeling_qwen.ALL_ATTENTION_FUNCTIONS["sdpa"] = triton_sdpa_attention_forward
    
    
def llama_apply_custom_var(model: nn.Module, key: str, value):
    print(f"Applying LlamaAttention.{key} to {value}")
    for name, module in model.named_modules():
        if isinstance(module, (modeling_llama.LlamaAttention)):
            setattr(module, key, value)

def qwen_apply_custom_var(model: nn.Module, key: str, value):
    print(f"Applying Qwen3Attention.{key} to {value}")
    for name, module in model.named_modules():
        if isinstance(module, (modeling_qwen.Qwen3Attention)):
            setattr(module, key, value)
            
            
__all__ = [
    "ATTR_WIN",
    "ATTR_SCALE",
    "ATTR_SSM",
    "ATTR_DYN_SCOPE",
    "llama_apply_nope",
    "qwen_apply_nope",
    "llama_apply_sinusoidal",
    "qwen_apply_sinusoidal",
    "llama_apply_rope_eager",
    "qwen_apply_rope_eager",
    "llama_apply_scope_eager",
    "qwen_apply_scope_eager",
    "llama_apply_alibi_eager",
    "qwen_apply_alibi_eager",
    "llama_apply_rope_sdpa",
    "qwen_apply_rope_sdpa",
    "llama_apply_scope_sdpa",
    "llama_apply_mistral_sdpa",
    "qwen_apply_scope_sdpa",
    "llama_apply_custom_var",
    "qwen_apply_custom_var",
]

if __name__ == "__main__":
    """Test and demo for modified modeling with NoPE and Scope

    Example:
        python modeling.py /path/to/your/hf_model/step-XXXXXX sdpa scope
        python modeling.py /path/to/your/hf_model/step-XXXXXX sdpa scope
        python modeling.py /path/to/your/hf_model/step-XXXXXX sdpa rope
        python modeling.py /path/to/your/hf_model/step-XXXXXX eager fape
        python modeling.py /path/to/your/hf_model/step-XXXXXX sdpa scope
    """
    parser = argparse.ArgumentParser(description='Modeling LLama3')
    parser.add_argument('model_path', help='模型路径')
    parser.add_argument('attn_impl', help='注意力实现方式', choices=['eager', 'sdpa'])
    parser.add_argument('pe_method', help='位置编码方法', choices=['nope', 'rope', 'scope', 'mape', 'fape', 'alibi'])
    parser.add_argument('--max_seq_len', type=int, default=1024, help='最大序列长度')
    args = parser.parse_args()
    
    if args.pe_method in ["scope"]:
        if "llama" in args.model_path.lower():
            if args.attn_impl == "eager":
                llama_apply_scope_eager()
            elif  args.attn_impl == "sdpa":
                llama_apply_scope_sdpa()
            else:
                raise Exception("Not Implemented!")
        elif "qwen" in args.model_path.lower():
            if args.attn_impl == "eager":
                qwen_apply_scope_eager()
            elif  args.attn_impl == "sdpa":
                qwen_apply_scope_sdpa()
            else:
                raise Exception("Not Implemented!")
        else:
            raise Exception("Not Implemented!")
    if args.pe_method in ["alibi"]:
        if "llama" in args.model_path.lower():
            llama_apply_alibi_eager()
        elif "qwen" in args.model_path.lower():
            qwen_apply_alibi_eager()
        else:
            raise Exception("Not Implemented!")

    if args.pe_method == "nope":
        if "llama" in args.model_path.lower():
            llama_apply_nope()
        elif "qwen" in args.model_path.lower():
            qwen_apply_nope()
        else:
            raise Exception("Not Implemented!")
        
    if args.pe_method in ["rope"] and "ssm" in args.model_path.lower():
        if "llama" in args.model_path.lower():
            llama_apply_rope_sdpa()
        elif "qwen" in args.model_path.lower():
            qwen_apply_rope_sdpa()
        else:
            raise Exception("Not Implemented!")

    hf_token = ""

    print(f"\nLoading model: {args.model_path}")
    model = AutoModelForCausalLM.from_pretrained(
        args.model_path,
        token=hf_token,
        torch_dtype=torch.bfloat16,
        device_map="auto",
        attn_implementation=args.attn_impl,
    )
    model.eval()
    
    if args.pe_method in ["scope", "mape", "fape"]:
        n_heads = model.config.num_attention_heads
        max_pos = model.config.max_position_embeddings
        if args.pe_method == "scope":
            window_size = power_within_max_sequence(n_heads, max_pos)
        elif args.pe_method == "mape":
            window_size = power_of_two_sequence(n_heads)
        elif args.pe_method == "fape":
            window_size = fibonacci_sequence(n_heads)

        print(f"Setting window_size_per_head: {window_size}")
        for name, module in model.named_modules():
            if isinstance(module, (modeling_llama.LlamaAttention)):
                module.window_size_per_head = window_size
            if isinstance(module, (modeling_qwen.Qwen3Attention)):
                module.window_size_per_head = window_size
                
    if "ssm" in args.model_path.lower():
        llama_apply_custom_var(model, ATTR_SSM, True)
        llama_apply_custom_var(model, ATTR_DYN_SCOPE, True)
        qwen_apply_custom_var(model, ATTR_SSM, True)
        qwen_apply_custom_var(model, ATTR_DYN_SCOPE, True)

    tokenizer = AutoTokenizer.from_pretrained(args.model_path, token=hf_token)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    prompt = "The best thing about AI is"
    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)

    print("\nGenerating text with NoPE (via monkey patch)...")
    with torch.no_grad():
        output = model.generate(**inputs, max_new_tokens=100, pad_token_id=tokenizer.eos_token_id)

    print("\n--- Generation Result ---")
    print(tokenizer.decode(output[0], skip_special_tokens=True))
    print("------------------------")
    
    from transformers import pipeline
    chatbot = pipeline(
        "text-generation",
        model=model,
        tokenizer=tokenizer,
        torch_dtype=torch.bfloat16,  # 使用半精度减少内存
        device_map="auto"           # 自动选择设备（CPU/GPU）
    )
    
    def format_llama3_chat(msg):
        return msg[0]["content"]
    
    print("开始对话！输入 'quit' 退出")

    while True:
        user_input = input("\n你: ")
        
        if user_input.lower() == 'quit':
            break
        
        # 生成回复
        messages = [{"role": "user", "content": user_input}]
        final_prompt = format_llama3_chat(messages)
        
        t1 = time.perf_counter()
        response = chatbot(
            final_prompt,
            max_new_tokens=256,
            temperature=0.7,
            do_sample=False,
            #eos_token_id=2,  # Llama3的 <|eot_id|> token
            #pad_token_id=0   # 同上
        )
        t2 = time.perf_counter()
        print(f"[{t2-t1:.2f}s] 助手: {response[0]['generated_text'][len(final_prompt):]}")
